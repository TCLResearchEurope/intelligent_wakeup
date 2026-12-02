#!/usr/bin/env python3
"""Collect phase-2 ASR runs (tag p2-*) into reports/speech/data/asr/phase2 (owner: asr).

Rescores every run from its hyp.jsonl with the current asr_bench scoring (WER/CER, and written-form
PC-WER/PC-CER with casing + punctuation), copies summary.json + hyp.jsonl, and writes
p2_asr_runs.csv (one row per run). Run from the bench repo:
  cd ../aibox-speech-bench && uv run python ../intelligent_wakeup-sim/speech_eval/bench/p2_collect.py [--md]
"""
from __future__ import annotations

import csv
import glob
import json
import os
import shutil
import sys

sys.path.insert(0, os.getcwd())
from asr_bench.scoring import Score, pc_tokens, tokens  # noqa: E402

RUNS = os.environ.get("ASR_DATA", "/srv/llm/benchmarks/speech") + "/runs"
OUT = "/home/tcl/projects/intelligent_wakeup-sim/reports/speech/data/asr/phase2"
COLS = ["set", "lang", "model", "tag", "condition", "threads", "metric", "err", "pc_err", "err_fleurs", "err_cv",
        "segments", "rtf", "lat_p50_ms", "lat_p90_ms", "rss_peak_mib", "cpu_pct", "load_s", "started", "run"]


def main() -> None:
    rows = []
    for sj in sorted(glob.glob(f"{RUNS}/*/*/summary.json")):
        d = os.path.dirname(sj)
        s = json.load(open(sj))
        if not (s.get("tag") or "").startswith("p2-") or s.get("mode") != "segment":
            continue
        lang = s["lang"]
        sc, pc, src = Score(lang=lang), Score(lang=lang), {}
        hyps = [json.loads(x) for x in open(os.path.join(d, "hyp.jsonl"))]
        for h in hyps:
            sc.add_pair(tokens(h["ref"], lang), tokens(h["hyp"], lang))
            pc.add_pair(pc_tokens(h["ref"], lang), pc_tokens(h["hyp"], lang))
            k = "fleurs" if "fleurs" in h.get("rec", "") else "cv"
            src.setdefault(k, Score(lang=lang)).add_pair(tokens(h["ref"], lang), tokens(h["hyp"], lang))
        r = s.get("resources", {})
        tag = s["tag"]
        thr = tag.rsplit("-t", 1)[-1] if "-t" in tag else ""
        rows.append({"set": s["set"], "lang": lang, "model": tag[3:].rsplit("-t", 1)[0], "tag": tag,
                     "condition": s.get("condition", ""), "threads": thr, "metric": s["metric"],
                     "err": round(sc.all.wer, 2), "pc_err": round(pc.all.wer, 2),
                     "err_fleurs": round(src["fleurs"].all.wer, 2) if "fleurs" in src else "",
                     "err_cv": round(src["cv"].all.wer, 2) if "cv" in src else "",
                     "segments": len(hyps), "rtf": s["rtf"], "lat_p50_ms": round(s["seg_latency_ms"]["p50"]),
                     "lat_p90_ms": round(s["seg_latency_ms"]["p90"]), "rss_peak_mib": r.get("rss_peak_mib"),
                     "cpu_pct": r.get("cpu_pct_mean"), "load_s": s.get("load_s"), "started": s["started"],
                     "run": os.path.relpath(d, RUNS)})
        dst = os.path.join(OUT, "runs", os.path.relpath(d, RUNS))
        os.makedirs(dst, exist_ok=True)
        for f in ("summary.json", "hyp.jsonl"):
            shutil.copy2(os.path.join(d, f), dst)
    with open(os.path.join(OUT, "p2_asr_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)
    if "--md" in sys.argv:
        print("| set | model | cond | thr | err | PC-err | FLEURS | CV | lat p50/p90 ms | RTF | RSS MiB |")
        print("|---|---|---|---|---:|---:|---:|---:|---|---:|---:|")
        for x in sorted(rows, key=lambda x: (x["set"], x["condition"], x["err"])):
            print(f"| {x['set']} | {x['model']} | {x['condition']} | {x['threads']} | {x['err']} | {x['pc_err']} | "
                  f"{x['err_fleurs']} | {x['err_cv']} | {x['lat_p50_ms']}/{x['lat_p90_ms']} | {x['rtf']} | {x['rss_peak_mib']} |")
    print(f"{len(rows)} runs -> {OUT}/p2_asr_runs.csv", file=sys.stderr)


if __name__ == "__main__":
    main()
