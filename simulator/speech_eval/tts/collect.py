"""Collect phase-2 TTS runs (summary.json with a "cand" key) -> reports/speech/data/tts/{tts_runs.csv, runs/...}
and the load probe (loadprobe.jsonl) -> load_summary.csv (median per cand/lang/threads/mode/condition).

    python3 speech_eval/tts/collect.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import shutil
import statistics

RUNS = "/srv/llm/benchmarks/speech/tts_runs"
OUT = "/home/tcl/projects/intelligent_wakeup-sim/reports/speech/data/tts"


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def main() -> None:
    rows = []
    for sp in sorted(glob.glob(f"{RUNS}/*/*/summary.json")):
        s = json.load(open(sp))
        if "cand" not in s:
            continue
        run = os.path.dirname(sp)
        rel = os.path.relpath(run, RUNS)
        dst = os.path.join(OUT, "runs", rel)
        os.makedirs(dst, exist_ok=True)
        for f in ("summary.json", "mos.json", "rt_ml.json", "items.jsonl"):
            if os.path.exists(os.path.join(run, f)):
                shutil.copy(os.path.join(run, f), dst)
        rt, ml = s.get("roundtrip") or {}, s.get("roundtrip_ml") or {}
        rows.append({
            "run": rel, "cand": s["cand"], "lang": s["lang"], "texts": s["texts"], "condition": s.get("condition"),
            "threads": s.get("threads"), "n": s["n"], "load_s": s.get("load_s"),
            "ttfa_chunked_p50": g(s, "ttfa_chunked_s", "p50"), "ttfa_chunked_p90": g(s, "ttfa_chunked_s", "p90"),
            "ttfa_full_p50": g(s, "ttfa_full_s", "p50"), "ttfa_full_p90": g(s, "ttfa_full_s", "p90"),
            "rtf_p50": g(s, "rtf", "p50"), "rtf_p90": g(s, "rtf", "p90"),
            "rss_peak_mib": g(s, "resources", "rss_peak_mib"), "cpu_pct": g(s, "resources", "cpu_pct_mean"),
            "rt_asr": rt.get("asr"), "rt_metric": rt.get("metric"), "rt_err": rt.get("error_pct"),
            "rt_ml_wer": ml.get("error_pct"), "rt_ml_cer": ml.get("cer_pct"),
            "utmos": g(s, "mos", "utmos"), "dnsmos_ovrl": g(s, "mos", "dnsmos_ovrl"),
            "engine": s.get("engine"),
        })
    if rows:
        with open(f"{OUT}/tts_runs.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    lp = f"{OUT}/loadprobe.jsonl"
    if os.path.exists(lp):
        groups: dict[tuple, list] = {}
        for line in open(lp):
            r = json.loads(line)
            if r.get("rc") != 0:
                continue
            groups.setdefault((r["cand"], r["lang"], r["threads"], r["mode"], r.get("condition", "idle")), []).append(r)
        out = []
        for (c, l, t, m, cond), rs in sorted(groups.items()):
            med = lambda k: round(statistics.median(x[k] for x in rs if x.get(k) is not None), 3)  # noqa: E731
            out.append({"cand": c, "lang": l, "threads": t, "mode": m, "condition": cond, "n": len(rs),
                        "disk_mib": rs[0]["disk_mib"], "spawn_ready_s": med("spawn_ready_s"),
                        "spawn_first_audio_s": med("spawn_first_audio_s"), "import_s": med("import_s"),
                        "load_s": med("load_s"), "first_s": med("first_s"), "maxrss_mib": med("maxrss_mib")})
        with open(f"{OUT}/load_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
    print(len(rows), "runs")


if __name__ == "__main__":
    main()
