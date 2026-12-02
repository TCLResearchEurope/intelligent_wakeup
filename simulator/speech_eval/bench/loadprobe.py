#!/usr/bin/env python3
"""Cold-load / warm-reload probe for sherpa-onnx ASR models (owner: asr, phase 2).

Each repetition starts a FRESH Python process (like the BU restarting a killed ASR service) that
imports sherpa-onnx, builds the recognizer and decodes one short clip. Measured:
  spawn_to_ready_s   Popen -> recognizer built (interpreter + imports + model load)
  spawn_to_text_s    Popen -> first transcript of the clip ("first result after load")
  import_s / build_s / first_decode_s / second_decode_s (inside the child)
  rss_peak_mib       child's ru_maxrss
  resident_before    page-cache residency of the model files right before spawning (0 = cold)
cold = model files evicted with posix_fadvise(DONTNEED) (speech_eval/bench/evict.py) before the run;
warm = files fully cached (read once), process restarted.

Run from the bench repo (needs sherpa_onnx and asr_bench.engines.build_sherpa), under bench.lock:
  cd ../aibox-speech-bench && flock ../intelligent_wakeup-sim/logs/speech-team/bench.lock \
    uv run python ../intelligent_wakeup-sim/speech_eval/bench/loadprobe.py --model DIR [--kind K] [--lang de] \
      --threads 4 --clip WAV --reps 3 --tag NAME [--out reports/speech/data/asr/phase2/load.jsonl]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.getcwd())
import evict  # noqa: E402

CHILD = r"""
import json, resource, sys, time, wave
t0 = time.perf_counter()
import numpy as np
import sherpa_onnx
t_imp = time.perf_counter()
from asr_bench.engines import build_sherpa
model, kind, threads, lang, clip = sys.argv[1:6]
t_b0 = time.perf_counter()
rec, online = build_sherpa(model, kind, int(threads), "cpu", lang)
t_b1 = time.perf_counter()
print("READY", flush=True)
w = wave.open(clip)
pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
def dec():
    s = rec.create_stream()
    s.accept_waveform(16000, pcm)
    if online:
        s.accept_waveform(16000, np.zeros(12800, np.float32)); s.input_finished()
        while rec.is_ready(s): rec.decode_stream(s)
        return rec.get_result(s)
    rec.decode_stream(s)
    return s.result.text
t_d0 = time.perf_counter(); txt = dec(); t_d1 = time.perf_counter()
print("TEXT", flush=True)
dec(); t_d2 = time.perf_counter()
print(json.dumps({"import_s": round(t_imp - t0, 3), "build_s": round(t_b1 - t_b0, 3),
                  "first_decode_s": round(t_d1 - t_d0, 3), "second_decode_s": round(t_d2 - t_d1, 3),
                  "rss_peak_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                  "clip_s": round(len(pcm) / 16000, 2), "text": txt}, ensure_ascii=False), flush=True)
"""


def one(a, kind: str, cold: bool) -> dict:
    fs = evict.files([a.model])
    if cold:
        for f in fs:
            evict.evict(f)
    else:
        for f in fs:
            with open(f, "rb") as fh:
                while fh.read(1 << 24):
                    pass
    res_before = evict.frac(fs)
    t0 = time.perf_counter()
    p = subprocess.Popen([sys.executable, "-c", CHILD, a.model, kind, str(a.threads), a.lang or "", a.clip],
                         stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
    marks = {}
    out = None
    for line in p.stdout:
        now = time.perf_counter() - t0
        if line.startswith("READY"):
            marks["spawn_to_ready_s"] = round(now, 3)
        elif line.startswith("TEXT"):
            marks["spawn_to_text_s"] = round(now, 3)
        elif line.startswith("{"):
            out = json.loads(line)
    p.wait()
    if p.returncode or out is None:
        raise SystemExit(f"child failed rc={p.returncode}")
    return {"cold": cold, "resident_before": res_before, **marks, **out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind")
    ap.add_argument("--lang", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--condition", default="idle")
    ap.add_argument("--out", default="/home/tcl/projects/intelligent_wakeup-sim/reports/speech/data/asr/phase2/load.jsonl")
    a = ap.parse_args()
    from asr_bench.engines import detect_kind
    kind = a.kind or detect_kind(a.model)
    fs = evict.files([a.model])
    size = sum(os.path.getsize(f) for f in fs if "/test_wavs/" not in f and not f.endswith((".md", ".py", ".wav", "LICENSE")))
    runs = []
    one(a, kind, False)                      # prime libs / python bytecode once (not recorded)
    for _ in range(a.reps):
        runs.append(one(a, kind, True))
        runs.append(one(a, kind, False))
    def med(cold: bool, k: str):
        v = [r[k] for r in runs if r["cold"] == cold and k in r]
        return round(statistics.median(v), 3) if v else None
    summ = {"tag": a.tag, "model": os.path.basename(a.model.rstrip("/")), "kind": kind, "threads": a.threads,
            "lang": a.lang, "condition": a.condition, "model_mib": round(size / 2**20, 1), "reps": a.reps,
            "started": time.strftime("%Y%m%d-%H%M%S"),
            **{f"cold_{k}": med(True, k) for k in ("spawn_to_ready_s", "spawn_to_text_s", "build_s", "first_decode_s")},
            **{f"warm_{k}": med(False, k) for k in ("spawn_to_ready_s", "spawn_to_text_s", "build_s", "first_decode_s")},
            "second_decode_s": med(False, "second_decode_s"), "rss_peak_mib": med(False, "rss_peak_mib"),
            "cold_resident_before": med(True, "resident_before"), "text": runs[-1]["text"], "runs": runs}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(summ, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in summ.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
