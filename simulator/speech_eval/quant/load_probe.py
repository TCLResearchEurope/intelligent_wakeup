#!/usr/bin/env python3
"""Cold/warm load probe for speech models (mlq, phase 2): load time, peak RSS during load vs steady state,
first-result latency after load, file-backed vs anonymous RSS, disk bytes actually read.

Each repetition runs the model in a *fresh child process* (a reload after a kill, as the BU will do).
  cold  every model file is evicted from the page cache first (posix_fadvise DONTNEED, no root; residency
        before/after is checked with mincore and reported) — pages mapped by another live process stay.
  warm  files left in the page cache (the previous repetition read them).

Components (repeat --comp to host several models in ONE process, e.g. ASR + TTS):
  sherpa-asr:DIR[,lang=xx][,kind=K]       sherpa-onnx OfflineRecognizer (asr_bench.build_sherpa), decodes a wav
  sherpa-tts:DIR[,voice=..][,lang=..]     sherpa-onnx OfflineTts (tts_bench.SherpaTtsEngine), synthesises a sentence
  kokoro:FILE.onnx[,voices=..]            kokoro-onnx on an ORT session built with the ORT options below
  ort:FILE.onnx[,dim=N]                   bare ORT session, one run on dummy inputs (symbolic dims = N)
  none                                    imports only (interpreter + numpy + sherpa_onnx + onnxruntime)
ORT options (kokoro/ort only), as ,key=value in the component spec:
  arena=0  opt=disable|basic|extended|all  optfile=PATH (save optimised model)  mempattern=0
  prepack=0 (session.disable_prepacking)  devinit=1 (session.use_device_allocator_for_initializers)
  envalloc=1 (session.use_env_allocators + a registered shared CPU arena)  threads=N
Common: --threads N (default 4), --trim (glibc malloc_trim(0) after load and after the first inference),
--env K=V for the child (e.g. GLIBC_TUNABLES=glibc.malloc.mmap_threshold=65536).

  cd ~/projects/aibox-speech-bench
  uv run python ../intelligent_wakeup-sim/speech_eval/quant/load_probe.py --mode cold --reps 3 \
      --comp sherpa-asr:/srv/llm/models/asr/sherpa/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8 --out x.json
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import mmap
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = os.environ.get("IWSIM_BENCH", str(HERE.parents[2] / "aibox-speech-bench"))
WAV_EN = "/srv/llm/benchmarks/speech/audio/ls-test-clean/1089-134686-0000.wav"
TTS_TEXT = {"en": "Turning on the living room lights now.", "zh": "好的，已经为您打开客厅的灯。",
            "de": "Ich schalte jetzt das Licht im Wohnzimmer ein.", "fr": "J'allume maintenant la lumière du salon."}


# ------------------------------------------------------------------------------------------ page cache
_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]


def resident(path: str) -> tuple[int, int]:
    """(resident pages, total pages) of a file in the page cache (mincore)."""
    size = os.path.getsize(path)
    if size == 0:
        return 0, 0
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = _libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            return -1, 0
        n = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
        vec = ctypes.create_string_buffer(n)
        _libc.mincore(addr, size, vec)
        _libc.munmap(addr, size)
        return sum(b & 1 for b in vec.raw), n
    finally:
        os.close(fd)


def evict(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def model_files(spec: str) -> list[str]:
    kind, _, rest = spec.partition(":")
    if kind == "none":
        return []
    p = rest.split(",")[0]
    out = []
    if os.path.isdir(p):
        for root, _, fs in os.walk(p):
            out += [os.path.join(root, f) for f in fs if not f.endswith((".wav", ".md"))]
    else:
        out.append(p)
        for kv in rest.split(",")[1:]:
            k, _, v = kv.partition("=")
            if k == "voices" and v:
                out.append(v)
        d = os.path.dirname(p)   # ONNX external data next to the model
        out += [os.path.join(d, f) for f in os.listdir(d) if f.startswith(os.path.basename(p)) and f != os.path.basename(p)]
        if kind == "kokoro" and not any("voices" in kv for kv in rest.split(",")[1:]):
            out.append(os.path.join(d, "voices-v1.0.bin"))
    return [f for f in out if os.path.isfile(f)]


def residency(files: list[str]) -> float | None:
    r = t = 0
    for f in files:
        a, b = resident(f)
        r += max(a, 0)
        t += b
    return round(100.0 * r / t, 1) if t else None


# ------------------------------------------------------------------------------------------ child side
def status() -> dict:
    d = {}
    for line in open("/proc/self/status"):
        k, _, v = line.partition(":")
        if k in ("VmRSS", "VmHWM", "RssAnon", "RssFile", "RssShmem"):
            d[k] = round(int(v.split()[0]) / 1024, 1)   # MiB
    io = dict(line.split(": ") for line in open("/proc/self/io").read().splitlines())
    d["read_MiB"] = round(int(io["read_bytes"]) / 2**20, 1)
    return d


def parse_comp(spec: str) -> tuple[str, str, dict]:
    kind, _, rest = spec.partition(":")
    parts = rest.split(",") if rest else [""]
    opts = dict(kv.split("=", 1) for kv in parts[1:] if kv)
    return kind, parts[0], opts


_ENV_ALLOC = False


def ort_session(path: str, o: dict, threads: int):
    import onnxruntime as ort
    global _ENV_ALLOC
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(o.get("threads", threads))
    so.inter_op_num_threads = 1
    if o.get("arena") == "0":
        so.enable_cpu_mem_arena = False
    if o.get("mempattern") == "0":
        so.enable_mem_pattern = False
    lvl = {"disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL, "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
           "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED, "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL}
    if "opt" in o:
        so.graph_optimization_level = lvl[o["opt"]]
    if "optfile" in o:
        so.optimized_model_filepath = o["optfile"]
    if o.get("prepack") == "0":
        so.add_session_config_entry("session.disable_prepacking", "1")
    if o.get("devinit") == "1":
        so.add_session_config_entry("session.use_device_allocator_for_initializers", "1")
    if o.get("envalloc") == "1":
        if not _ENV_ALLOC:
            mi = ort.OrtMemoryInfo("Cpu", ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR, 0, ort.OrtMemType.DEFAULT)
            ort.create_and_register_allocator(mi, ort.OrtArenaCfg(0, -1, -1, -1))
            _ENV_ALLOC = True
        so.add_session_config_entry("session.use_env_allocators", "1")
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def dummy_feed(sess, dim: int) -> dict:
    import numpy as np
    feed = {}
    for i in sess.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else (1 if j == 0 else dim) for j, d in enumerate(i.shape)]
        if "int" in i.type:
            feed[i.name] = np.full(shape, dim if shape == [1] else 1, dtype=np.int64 if "int64" in i.type else np.int32)
        else:
            feed[i.name] = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    return feed


def load_comp(kind: str, path: str, o: dict, threads: int):
    """-> callable doing one inference (returns a short result string)."""
    import numpy as np
    if kind == "sherpa-asr":
        sys.path.insert(0, BENCH)
        from asr_bench.engines import build_sherpa, detect_kind
        rec, _ = build_sherpa(path, o.get("kind") or detect_kind(path), threads, "cpu", o.get("lang", ""))
        import soundfile as sf
        pcm, sr = sf.read(o.get("wav", WAV_EN), dtype="float32")

        def run():
            s = rec.create_stream()
            s.accept_waveform(sr, pcm)
            rec.decode_stream(s)
            return s.result.text[:60]
        return run
    if kind == "sherpa-tts":
        sys.path.insert(0, BENCH)
        from tts_bench.engines import SherpaTtsEngine
        e = SherpaTtsEngine(model=path, voice=o.get("voice", ""), threads=threads, lang=o.get("lang", "en"))
        e.load()
        text = TTS_TEXT[o.get("lang", "en")]
        return lambda: f"{len(e.synth(text))} samples"
    if kind == "kokoro":
        from kokoro_onnx import Kokoro
        k = Kokoro.from_session(ort_session(path, o, threads), o.get("voices") or os.path.join(os.path.dirname(path), "voices-v1.0.bin"))
        lang = o.get("lang", "en")
        voice = o.get("voice", "af_heart")
        return lambda: f"{len(k.create(TTS_TEXT[lang], voice=voice, speed=1.0, lang={'en': 'en-us'}.get(lang, lang))[0])} samples"
    if kind == "ort":
        sess = ort_session(path, o, threads)
        feed = dummy_feed(sess, int(o.get("dim", 200)))
        return lambda: str([x.shape for x in sess.run(None, feed)][:2])
    raise SystemExit(f"unknown component kind {kind}")


def child(args) -> None:
    t_spawn = float(os.environ["LP_SPAWN"])
    out = {"t_start_s": round(time.time() - t_spawn, 3)}
    import numpy  # noqa: F401
    import onnxruntime  # noqa: F401
    import sherpa_onnx  # noqa: F401
    out["imports"] = {**status(), "t_s": round(time.time() - t_spawn, 3)}
    comps = []
    keep = []   # keep every component's runner (and so its model) alive until the end: one process hosts them all
    for spec in args.comp:
        kind, path, o = parse_comp(spec)
        if kind == "none":
            continue
        t0 = time.time()
        run = load_comp(kind, path, o, args.threads)
        keep.append(run)
        if args.trim:
            _libc.malloc_trim(0)
        t1 = time.time()
        st_loaded = status()
        r1 = run()
        if args.trim:
            _libc.malloc_trim(0)
        t2 = time.time()
        st_first = status()
        r2 = run()
        t3 = time.time()
        comps.append({"spec": spec, "load_s": round(t1 - t0, 3), "first_s": round(t2 - t1, 3), "second_s": round(t3 - t2, 3),
                      "loaded": st_loaded, "after_first": st_first, "result": r1[:60], "result2_same": r1 == r2})
    out["comps"] = comps
    out["final"] = status()
    out["ready_s"] = round(time.time() - t_spawn, 3)   # spawn -> every component loaded + 2 inferences
    print("LP_JSON " + json.dumps(out), flush=True)


# ------------------------------------------------------------------------------------------ parent side
def parent(args) -> None:
    files = sorted({f for spec in args.comp for f in model_files(spec)})
    size = sum(os.path.getsize(f) for f in files)
    reps = []
    for i in range(args.reps):
        before = residency(files)
        if args.mode == "cold":
            for f in files:
                evict(f)
        res = residency(files)
        env = dict(os.environ, LP_SPAWN=repr(time.time()), **dict(e.split("=", 1) for e in args.env))
        cmd = [sys.executable, __file__, "--child", "--threads", str(args.threads)] + (["--trim"] if args.trim else []) + sum((["--comp", c] for c in args.comp), [])
        if args.taskset:
            cmd = ["taskset", "-c", args.taskset] + cmd
        t0 = time.time()
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        wall = time.time() - t0
        line = next((x for x in p.stdout.splitlines() if x.startswith("LP_JSON ")), None)
        if not line:
            print(p.stdout[-2000:], p.stderr[-3000:], file=sys.stderr)
            raise SystemExit(f"child failed rc={p.returncode}")
        r = json.loads(line[8:])
        r.update(rep=i, mode=args.mode, residency_before_pct=before, residency_at_start_pct=res, wall_s=round(wall, 3))
        reps.append(r)
        c0 = r["comps"][0] if r["comps"] else {}
        print(f"rep{i} {args.mode} res={res}% ready={r['ready_s']}s load={c0.get('load_s')} first={c0.get('first_s')} "
              f"HWM={r['final']['VmHWM']}MiB RSS={r['final']['VmRSS']} anon={r['final']['RssAnon']} file={r['final']['RssFile']} "
              f"read={r['final']['read_MiB']}MiB", file=sys.stderr)

    def med(get):
        v = [get(r) for r in reps]
        return round(statistics.median(v), 3) if v else None
    summ = {"tag": args.tag, "mode": args.mode, "threads": args.threads, "comps": args.comp, "files": files,
            "disk_MiB": round(size / 2**20, 1), "reps": len(reps), "taskset": args.taskset, "trim": args.trim, "env": args.env,
            "ready_s_med": med(lambda r: r["ready_s"]),
            "load_s_med": [med(lambda r, j=j: r["comps"][j]["load_s"]) for j in range(len(reps[0]["comps"]))],
            "first_s_med": [med(lambda r, j=j: r["comps"][j]["first_s"]) for j in range(len(reps[0]["comps"]))],
            "second_s_med": [med(lambda r, j=j: r["comps"][j]["second_s"]) for j in range(len(reps[0]["comps"]))],
            "imports_rss_MiB_med": med(lambda r: r["imports"]["VmRSS"]),
            "peak_rss_MiB_med": med(lambda r: r["final"]["VmHWM"]),
            "steady_rss_MiB_med": med(lambda r: r["final"]["VmRSS"]),
            "steady_anon_MiB_med": med(lambda r: r["final"]["RssAnon"]),
            "steady_file_MiB_med": med(lambda r: r["final"]["RssFile"]),
            "loaded_rss_MiB_med": med(lambda r: r["comps"][-1]["loaded"]["VmRSS"]) if reps[0]["comps"] else None,
            "read_MiB_med": med(lambda r: r["final"]["read_MiB"]),
            "residency_at_start_pct": [r["residency_at_start_pct"] for r in reps],
            "host": {"loadavg": open("/proc/loadavg").read().split()[:3],
                     "memavail_GiB": round(int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / 2**20, 1)},
            "date": time.strftime("%Y-%m-%dT%H:%M:%S"), "raw": reps}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k not in ("raw", "files")}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comp", action="append", required=True)
    ap.add_argument("--mode", choices=["cold", "warm"], default="warm")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--taskset", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--trim", action="store_true", help="malloc_trim(0) after each load and first inference")
    ap.add_argument("--env", action="append", default=[], help="K=V for the child (e.g. glibc MALLOC_* tunables)")
    a = ap.parse_args()
    child(a) if a.child else parent(a)


if __name__ == "__main__":
    main()
