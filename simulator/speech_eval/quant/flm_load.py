#!/usr/bin/env python3
"""Cold/warm (re)load of FastFlowLM NPU ASR (mlq, phase 2). Stdlib only. Needs devops' npu_prep.sh hold.

Per repetition: (cold: evict the FLM model dir [+ the FLM install] from the page cache) -> start
`flm serve -a <tag>` -> poll /v1/models (server_ready_s) -> POST one wav (first_s: includes loading the
model onto the NPU) -> POST it again (second_s) -> stop. The process tree's RSS is sampled every 50 ms
(peak + after first result), NPU buffer memory from the amdxdna DRM fdinfo of the tree.

  python3 speech_eval/quant/flm_load.py --mode cold --reps 3 --model whisper-v3:turbo --lang de --out x.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_probe import evict, residency  # noqa: E402

FLM_DIR = Path(os.environ.get("FLM_DIR", "/srv/llm/envs/flm/1.0.14"))
FLM_MODELS = os.environ.get("FLM_MODEL_PATH", "/srv/llm/models/flm")
MODEL_DIRS = {"whisper-v3:turbo": "Whisper-V3-Turbo-NPU2", "r2t2:1.7b": "Confucius4-R2T2-NPU2"}
WAV = "/srv/llm/benchmarks/speech/audio/ls-test-clean/1089-134686-0000.wav"


def tree(pid: int) -> list[int]:
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        for f in glob.glob(f"/proc/{p}/task/*/children"):
            try:
                todo += [int(x) for x in open(f).read().split()]
            except OSError:
                pass
    return out


def rss_mib(pids) -> float:
    s = 0
    for p in pids:
        try:
            for line in open(f"/proc/{p}/status"):
                if line.startswith("VmRSS:"):
                    s += int(line.split()[1])
        except OSError:
            pass
    return s / 1024


def npu_mem_mib(pids) -> dict:
    """amdxdna DRM fdinfo: sum of drm-total-*/drm-resident-* memory keys (KiB) over the tree's fds (deduped by client id)."""
    seen, tot = set(), {}
    for p in pids:
        for f in glob.glob(f"/proc/{p}/fdinfo/*"):
            try:
                txt = open(f).read()
            except OSError:
                continue
            if "amdxdna" not in txt:
                continue
            kv = dict(line.split(":", 1) for line in txt.splitlines() if ":" in line)
            cid = kv.get("drm-client-id", f).strip()
            if cid in seen:
                continue
            seen.add(cid)
            for k, v in kv.items():
                if k.startswith(("drm-total-", "drm-resident-", "drm-memory-")):
                    num, *unit = v.split()
                    mult = {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024}.get(unit[0] if unit else "", 1 / 2**20)
                    tot[k] = tot.get(k, 0) + float(num) * mult
    return {k: round(v, 1) for k, v in tot.items()} | {"clients": len(seen)}


def post(port: int, model: str, lang: str, wav: bytes) -> str:
    bnd = "mlqb7"
    fields = [("model", model)] + ([("language", lang)] if lang else [])
    body = b"".join(f'--{bnd}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields)
    body += (f'--{bnd}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'
             ).encode() + wav + f"\r\n--{bnd}--\r\n".encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/transcriptions", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={bnd}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return (json.loads(r.read()).get("text") or "").strip()


def memavail_mib() -> float:
    return int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / 1024


def one(a, files) -> dict:
    if a.mode == "cold":
        for f in files:
            evict(f)
    res = residency(files)
    env = dict(os.environ, FLM_MODEL_PATH=FLM_MODELS)
    ma0 = memavail_mib()
    t0 = time.time()
    proc = subprocess.Popen([str(FLM_DIR / "flm"), "serve", "-a", a.model, "-p", str(a.port), "--quiet"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, env=env)
    peak = [0.0]
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            peak[0] = max(peak[0], rss_mib(tree(proc.pid)))
            time.sleep(0.05)
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    r = {"residency_at_start_pct": res}
    try:
        while True:
            if proc.poll() is not None:
                raise RuntimeError("flm serve exited")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models", timeout=2).read()
                break
            except OSError:
                time.sleep(0.05)
            if time.time() - t0 > 300:
                raise RuntimeError("timeout")
        r["server_ready_s"] = round(time.time() - t0, 3)
        r["rss_server_ready_MiB"] = round(rss_mib(tree(proc.pid)), 1)
        wav = open(a.wav, "rb").read()
        t1 = time.time()
        r["text"] = post(a.port, a.model, a.lang, wav)[:80]
        r["first_s"] = round(time.time() - t1, 3)
        r["ready_s"] = round(time.time() - t0, 3)       # spawn -> first transcript
        pids = tree(proc.pid)
        r["rss_after_first_MiB"] = round(rss_mib(pids), 1)
        r["npu_fdinfo"] = npu_mem_mib(pids)
        r["memavail_drop_MiB"] = round(ma0 - memavail_mib(), 1)   # system-wide cross-check (noisy)
        t2 = time.time()
        post(a.port, a.model, a.lang, wav)
        r["second_s"] = round(time.time() - t2, 3)
        time.sleep(0.2)
        r["peak_rss_MiB"] = round(max(peak[0], rss_mib(tree(proc.pid))), 1)
    finally:
        stop.set()
        proc.terminate()
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["cold", "fullcold", "warm"], default="cold")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--model", default="whisper-v3:turbo")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--wav", default=WAV)
    ap.add_argument("--port", type=int, default=52711)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    files = [str(p) for p in Path(FLM_MODELS, "models", MODEL_DIRS[a.model]).rglob("*") if p.is_file()]
    if a.mode == "fullcold":
        files += [str(p) for p in FLM_DIR.rglob("*") if p.is_file() and not p.is_symlink()]
        a.mode = "cold"
        full = True
    else:
        full = False
    reps = []
    for i in range(a.reps):
        r = one(a, files)
        r["rep"] = i
        reps.append(r)
        print(json.dumps(r), file=sys.stderr)
        time.sleep(1)
    med = lambda k: round(statistics.median(r[k] for r in reps), 3)
    s = {"model": a.model, "lang": a.lang, "mode": "fullcold" if full else a.mode, "reps": len(reps),
         "disk_MiB": round(sum(os.path.getsize(f) for f in files) / 2**20, 1),
         "server_ready_s_med": med("server_ready_s"), "first_s_med": med("first_s"), "ready_s_med": med("ready_s"),
         "second_s_med": med("second_s"), "peak_rss_MiB_med": med("peak_rss_MiB"),
         "rss_after_first_MiB_med": med("rss_after_first_MiB"), "rss_server_ready_MiB_med": med("rss_server_ready_MiB"),
         "date": time.strftime("%Y-%m-%dT%H:%M:%S"), "raw": reps}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k != "raw"}))


if __name__ == "__main__":
    main()
