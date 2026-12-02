"""Collect mlq's asr_bench runs (tags listed in speech_eval/quant/variants/*.txt) into reports/speech/data/mlq/.

  python3 speech_eval/quant/collect.py            -> asr_runs.csv + copies of each summary.json
Only the newest run per (set, tag, condition, mode) goes into the CSV.
"""
import csv
import glob
import json
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "reports/speech/data/mlq"
RUNS = Path(os.environ.get("ASR_DATA", "/srv/llm/benchmarks/asr")) / "runs"
TTS_RUNS = Path(os.environ.get("TTS_RUNS", "/srv/llm/benchmarks/speech/tts_runs"))


def tags() -> set[str]:
    t = set()
    for f in glob.glob(str(HERE / "variants/*.txt")):
        for line in open(f):
            if line.strip() and not line.startswith("#"):
                t.add(line.split()[0])
    return t


def main() -> None:
    want = tags()
    rows = {}
    for p in sorted(RUNS.glob("*/*/summary.json")):
        s = json.load(open(p))
        tag = s.get("tag", "")
        if not any(tag == w or tag.startswith(w + "-") for w in want):
            continue
        dst = OUT / "asr" / p.parent.parent.name / p.parent.name
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, dst / "summary.json")
        r = s.get("resources", {})
        ei = s.get("engine_info", {})
        rows[(s["set"], tag, s.get("condition", ""), s["mode"])] = {
            "set": s["set"], "tag": tag, "condition": s.get("condition", ""), "mode": s["mode"],
            "engine": s["engine"], "model": ei.get("model"), "provider": ei.get("provider", ""),
            "threads": ei.get("threads", ""), "metric": s.get("metric"), "err": s.get("wer", s.get("cer")),
            "n": s.get("segments"), "audio_h": s.get("audio_h"), "rtf": s.get("rtf"),
            "seg_p50_ms": (s.get("seg_latency_ms") or {}).get("p50"),
            "seg_p90_ms": (s.get("seg_latency_ms") or {}).get("p90"),
            "seg_rtf_p50": (s.get("seg_rtf") or {}).get("p50"), "seg_rtf_p90": (s.get("seg_rtf") or {}).get("p90"),
            "rss_peak_mib": r.get("rss_peak_mib"), "gtt_delta_mib": r.get("gtt_delta_mib"),
            "gtt_sys_delta_mib": r.get("gtt_sys_delta_mib"), "npu_peak_mib": r.get("npu_peak_mib"),
            "cpu_pct_mean": r.get("cpu_pct_mean"), "power_w_mean": r.get("power_w_mean"),
            "load_s": s.get("load_s"), "run": f"{p.parent.parent.name}/{p.parent.name}",
        }
    out = sorted(rows.values(), key=lambda x: (x["set"], x["condition"], x["tag"]))
    if out:
        with open(OUT / "asr_runs.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
    for r in out:
        print(f'{r["set"]:14s} {r["condition"]:10s} {r["tag"]:28s} {r["metric"]} {r["err"]:6}  rtf {r["rtf"]}  '
              f'p50 {r["seg_p50_ms"]} p90 {r["seg_p90_ms"]}  rss {r["rss_peak_mib"]}  gtt {r["gtt_delta_mib"]}  npu {r["npu_peak_mib"]}')


def tts() -> None:
    want = tags()
    rows = {}
    for p in sorted(TTS_RUNS.glob("*/*/summary.json")):
        s = json.load(open(p))
        tag = s.get("tag", "")
        if tag not in want:
            continue
        dst = OUT / "tts" / p.parent.parent.name / p.parent.name
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, dst / "summary.json")
        if (p.parent / "mos.json").exists():
            shutil.copy(p.parent / "mos.json", dst / "mos.json")
        r, rt, m = s.get("resources", {}), s.get("roundtrip") or {}, s.get("mos") or {}
        rows[(s["texts"], tag, s.get("condition", ""))] = {
            "texts": s["texts"], "tag": tag, "condition": s.get("condition", ""),
            "model": s["engine_info"].get("model"), "threads": s["engine_info"].get("threads"),
            "ttfa_full_p50": (s.get("ttfa_full_s") or {}).get("p50"), "ttfa_full_p90": (s.get("ttfa_full_s") or {}).get("p90"),
            "ttfa_chunked_p50": (s.get("ttfa_chunked_s") or {}).get("p50"),
            "rtf_p50": (s.get("rtf") or {}).get("p50"), "rtf_p90": (s.get("rtf") or {}).get("p90"),
            "rt_metric": rt.get("metric"), "rt_err": rt.get("error_pct"), "utmos": m.get("utmos"),
            "dnsmos_ovrl": m.get("dnsmos_ovrl"), "rss_peak_mib": r.get("rss_peak_mib"),
            "cpu_pct_mean": r.get("cpu_pct_mean"), "run": f"{p.parent.parent.name}/{p.parent.name}"}
    out = sorted(rows.values(), key=lambda x: (x["texts"], x["condition"], x["tag"]))
    if out:
        with open(OUT / "tts_runs.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
    for r in out:
        print(f'{r["texts"]:9s} {r["condition"]:10s} {r["tag"]:22s} ttfa {r["ttfa_full_p50"]}/{r["ttfa_full_p90"]} '
              f'chunk {r["ttfa_chunked_p50"]} rtf {r["rtf_p50"]} {r["rt_metric"]} {r["rt_err"]} utmos {r["utmos"]} '
              f'rss {r["rss_peak_mib"]} cpu {r["cpu_pct_mean"]}')


if __name__ == "__main__":
    main()
    tts()
