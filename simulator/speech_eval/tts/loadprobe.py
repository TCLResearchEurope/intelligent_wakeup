"""Cold / warm (re)load probe for TTS candidates: process spawn -> engine ready -> first audio of a short reply.

    cd /home/tcl/projects/aibox-speech-bench && PYTHONPATH=.:/home/tcl/projects/intelligent_wakeup-sim/speech_eval/tts \
      .venv/bin/python -m loadprobe CAND LANG [--threads 4] [--reps 3] [--out reports/speech/data/tts/loadprobe.jsonl]

Per rep, a fresh child process (same venv) is spawned:
  warm      model files in page cache (one untimed priming run first), process restarted
  cold      model files evicted with posix_fadvise(DONTNEED) before the spawn (speech_eval/tts/evict.py)
  cold_all  model files + the native runtime libs/data (onnxruntime, sherpa-onnx, espeak-ng data, kokoro voices)
Child reports: import_s (python + engine libs), load_s (tts_bench engine.load(): session creation + one
"warm up." synth), first_s (synthesis of REPLY, non-streaming = TTFA of a first short reply) and ru_maxrss.
spawn_ready_s = parent-measured wall from Popen to the child's READY line (includes interpreter start).
Must run under the bench lock (measurement).
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time

REPLY = {"en": "Sure, I've set a timer for ten minutes.", "de": "Gut, ich habe einen Timer auf zehn Minuten gestellt.",
         "fr": "D'accord, j'ai réglé un minuteur de dix minutes.", "zh": "好的，我已经设置了十分钟的计时器。"}
HERE = os.path.dirname(os.path.abspath(__file__))


def child(cand: str, lang: str, threads: int) -> None:
    t0 = time.perf_counter()
    import engines2  # noqa: F401  (registers extra engines)
    import onnxruntime  # noqa: F401
    import sherpa_onnx  # noqa: F401
    from cands import CANDS
    from tts_bench import engines as E
    t1 = time.perf_counter()
    c = CANDS[cand]
    model, voice = c["model"], c["voices"][lang]
    if isinstance(voice, dict):
        model, voice = voice["model"], voice.get("voice", "")
    eng = E.ENGINES[c["engine"]](model=model, voice=voice, threads=threads, lang=lang, provider="cpu", kind=c.get("kind", ""))
    eng.load()
    t2 = time.perf_counter()
    print("READY", flush=True)
    a = eng.synth(REPLY[lang])
    t3 = time.perf_counter()
    print(json.dumps({"import_s": round(t1 - t0, 3), "load_s": round(t2 - t1, 3), "first_s": round(t3 - t2, 3),
                      "first_audio_s": round(len(a) / eng.sr, 2),
                      "maxrss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}), flush=True)


def runtime_lib_paths() -> list[str]:
    import importlib.util
    out = []
    for m in ("onnxruntime", "sherpa_onnx", "espeakng_loader", "kokoro_onnx", "phonemizer", "misaki"):
        s = importlib.util.find_spec(m)
        if s and s.submodule_search_locations:
            out += list(s.submodule_search_locations)
    return out


def size_on_disk(paths: list[str]) -> int:
    import evict
    return sum(os.path.getsize(f) for f in evict.files(paths))


def spawn(cand: str, lang: str, threads: int) -> dict:
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t = time.perf_counter()
    p = subprocess.Popen([sys.executable, "-m", "loadprobe", "--child", cand, lang, "--threads", str(threads)],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
    ready = None
    res = {}
    for line in p.stdout:
        if line.startswith("READY"):
            ready = time.perf_counter() - t
        elif line.startswith("{"):
            res = json.loads(line)
    p.wait()
    total = time.perf_counter() - t
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {**res, "rc": p.returncode, "spawn_ready_s": round(ready, 3) if ready else None,
            "spawn_first_audio_s": round(ready + res["first_s"], 3) if ready and res else None,
            "proc_total_s": round(total, 3),
            "cpu_s": round((r1.ru_utime + r1.ru_stime) - (r0.ru_utime + r0.ru_stime), 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("cand")
    ap.add_argument("lang")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--modes", default="warm,cold,cold_all")
    ap.add_argument("--condition", default="idle")
    ap.add_argument("--out", default="/home/tcl/projects/intelligent_wakeup-sim/reports/speech/data/tts/loadprobe.jsonl")
    a = ap.parse_args()
    if a.child:
        return child(a.cand, a.lang, a.threads)
    import evict
    from cands import model_paths
    mp = model_paths(a.cand, a.lang)
    libs = runtime_lib_paths()
    disk = size_on_disk(mp)
    spawn(a.cand, a.lang, a.threads)                      # priming (untimed): page cache warm
    stamp = time.strftime("%Y%m%d-%H%M%S")
    with open(a.out, "a") as f:
        for mode in a.modes.split(","):
            for rep in range(a.reps):
                ev = None
                if mode == "cold":
                    ev = evict.main(mp)
                elif mode == "cold_all":
                    ev = evict.main(mp + libs)
                r = spawn(a.cand, a.lang, a.threads)
                row = {"stamp": stamp, "cand": a.cand, "lang": a.lang, "threads": a.threads, "mode": mode, "rep": rep,
                       "condition": a.condition, "disk_mib": round(disk / 2**20, 1), **r,
                       "evicted_mib": round((ev["resident_before"] - ev["resident_after"]) / 2**20, 1) if ev else None}
                print(json.dumps(row), flush=True)
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
