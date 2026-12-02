#!/usr/bin/env python3
"""Collect ASR + TTS bench summaries into reports/speech/data/asr/ (owner: asr). Stdlib only.

    python3 speech_eval/bench/collect.py            # -> asr_runs.csv, tts_runs.csv, runs.json
    python3 speech_eval/bench/collect.py --md       # also print markdown tables (newest run per key)

Sources: aibox-speech-bench runs (/srv/llm/benchmarks/asr/runs/<set>/<run>/summary.json) and TTS runs
(/srv/llm/benchmarks/speech/tts_runs/<texts>/<run>/summary.json). Runs tagged "dev" are skipped.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

OUT = "/home/tcl/projects/intelligent_wakeup-sim/reports/speech/data/asr"
SETS = None


def g(d, *ks):
    for k in ks:
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else None
    return d


def asr_rows(sets=None) -> list[dict]:
    rows = []
    for sp in sorted(glob.glob("/srv/llm/benchmarks/asr/runs/*/*/summary.json")):
        s = json.load(open(sp))
        if s.get("tag", "").startswith("dev") or (sets and s["set"] not in sets):
            continue
        ei = s.get("engine_info", {})
        rows.append({
            "set": s["set"], "lang": s.get("lang", "en"), "engine": s["engine"], "mode": s["mode"], "tag": s.get("tag", ""),
            "condition": s.get("condition", "") or "idle?", "threads": ei.get("threads"), "provider": ei.get("provider", "cpu"),
            "metric": s.get("metric", "WER"), "err": s["wer"], "segments": s["segments"], "audio_h": s["audio_h"],
            "rtf": s["rtf"], "seg_rtf_p50": g(s, "seg_rtf", "p50"), "seg_rtf_p90": g(s, "seg_rtf", "p90"),
            "seg_ms_p50": g(s, "seg_latency_ms", "p50"), "seg_ms_p90": g(s, "seg_latency_ms", "p90"),
            "final_s_p50": g(s, "final_latency_s", "p50"), "final_s_p90": g(s, "final_latency_s", "p90"),
            "first_partial_s_p50": g(s, "first_partial_s", "p50"), "first_partial_s_p90": g(s, "first_partial_s", "p90"),
            "rss_peak_mib": g(s, "resources", "rss_peak_mib"), "gtt_delta_mib": g(s, "resources", "gtt_delta_mib"),
            "cpu_pct": g(s, "resources", "cpu_pct_mean"), "power_w": g(s, "resources", "power_w_mean"),
            "load_s": s.get("load_s"), "run": os.path.basename(os.path.dirname(sp)), "started": s["started"]})
    return rows


def tts_rows() -> list[dict]:
    rows = []
    for sp in sorted(glob.glob("/srv/llm/benchmarks/speech/tts_runs/*/*/summary.json")):
        s = json.load(open(sp))
        if s.get("tag", "").startswith("dev"):
            continue
        ei = s["engine_info"]
        rows.append({
            "texts": s["texts"], "lang": s["lang"], "engine": s["engine"], "tag": s.get("tag", ""),
            "condition": s.get("condition", ""), "threads": ei.get("threads"), "provider": ei.get("provider"),
            "n": s["n"], "audio_s": s["audio_s"],
            "ttfa_full_p50": g(s, "ttfa_full_s", "p50"), "ttfa_full_p90": g(s, "ttfa_full_s", "p90"),
            "ttfa_chunked_p50": g(s, "ttfa_chunked_s", "p50"), "ttfa_chunked_p90": g(s, "ttfa_chunked_s", "p90"),
            "ttfa_native_p50": g(s, "ttfa_native_s", "p50"),
            "rtf_p50": g(s, "rtf", "p50"), "rtf_p90": g(s, "rtf", "p90"), "stall_p90": g(s, "stall_chunked_s", "p90"),
            "rss_peak_mib": g(s, "resources", "rss_peak_mib"), "gtt_delta_mib": g(s, "resources", "gtt_delta_mib"),
            "cpu_pct": g(s, "resources", "cpu_pct_mean"),
            "rt_metric": g(s, "roundtrip", "metric"), "rt_err": g(s, "roundtrip", "error_pct"),
            "rt_asr": g(s, "roundtrip", "asr"), "rt_by_cat": json.dumps(g(s, "roundtrip", "by_category"), ensure_ascii=False),
            "utmos": g(s, "mos", "utmos"), "dnsmos": g(s, "mos", "dnsmos_ovrl"), "load_s": s["load_s"],
            "run": os.path.basename(os.path.dirname(sp)), "started": s["started"]})
    return rows


def newest(rows, key):
    d = {}
    for r in sorted(rows, key=lambda r: r["started"]):
        d[tuple(r[k] for k in key)] = r
    return list(d.values())


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fmt(x, p=2):
    if x is None:
        return "–"
    return f"{x:.{p}f}" if isinstance(x, float) else str(x)


def md_asr(rows):
    out = []
    for st in sorted({r["set"] for r in rows}):
        out += [f"\n#### {st}\n", "| engine | mode | cond | thr | err % | RTF | seg ms p50/p90 | final s p50/p90 | 1st partial s p50 | RSS MiB | GTT Δ MiB | CPU % |",
                "|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|"]
        for r in sorted((r for r in rows if r["set"] == st), key=lambda r: (r["mode"], r["condition"], r["err"])):
            out.append(f"| {r['engine']}{' ' + r['tag'] if r['tag'] else ''} | {r['mode']} | {r['condition']} | {r['threads']} | "
                       f"{r['metric']} {fmt(r['err'])} | {fmt(r['rtf'], 4)} | {fmt(r['seg_ms_p50'], 0)}/{fmt(r['seg_ms_p90'], 0)} | "
                       f"{fmt(r['final_s_p50'])}/{fmt(r['final_s_p90'])} | {fmt(r['first_partial_s_p50'])} | {fmt(r['rss_peak_mib'], 0)} | "
                       f"{fmt(r['gtt_delta_mib'], 0)} | {fmt(r['cpu_pct'], 0)} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", action="store_true")
    a = ap.parse_args()
    ar, tr = asr_rows(), tts_rows()
    os.makedirs(OUT, exist_ok=True)
    import shutil
    for kind, rows, root in (("asr", ar, "/srv/llm/benchmarks/asr/runs"), ("tts", tr, "/srv/llm/benchmarks/speech/tts_runs")):
        for r in rows:       # raw per-run summaries (small JSON) next to the CSVs
            key = r.get("set") or r.get("texts")
            src = f"{root}/{key}/{r['run']}"
            dst = f"{OUT}/runs/{kind}/{key}/{r['run']}"
            os.makedirs(dst, exist_ok=True)
            for fn in ("summary.json", "mos.json"):
                if os.path.exists(f"{src}/{fn}"):
                    shutil.copy2(f"{src}/{fn}", f"{dst}/{fn}")
    write_csv(f"{OUT}/asr_runs.csv", ar)
    write_csv(f"{OUT}/tts_runs.csv", tr)
    print(f"{len(ar)} ASR runs, {len(tr)} TTS runs -> {OUT}")
    if a.md:
        print(md_asr(newest(ar, ["set", "engine", "mode", "tag", "condition", "threads"])))


if __name__ == "__main__":
    main()
