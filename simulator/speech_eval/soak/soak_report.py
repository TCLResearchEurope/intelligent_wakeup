#!/usr/bin/env python3
"""Summarise a soak run (speech_eval/soak/soak.sh). Owner: devops. Stdlib only.

    python3 speech_eval/soak/soak_report.py reports/speech/data/devops/soak/<name> [--bucket-min 10]

Per time bucket: utterances, ASR latency p50/p90, ASR RTF p50, TTS TTFA p50/p90, TTS RTF p50, LLM decode tok/s
median, speech-process RSS, service RSS/GPU memory, GTT, socket power, Tctl. Plus drift (last bucket vs first, and
a least-squares slope per hour) for latency, RSS (leak check) and LLM tok/s; error/crash counts; health failures;
dmesg lines. Writes <dir>/summary.json and prints markdown.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def q(vals, p):
    vals = sorted(v for v in vals if isinstance(v, (int, float)))
    if not vals:
        return None
    k = (len(vals) - 1) * p
    lo = int(k); hi = min(lo + 1, len(vals) - 1)
    return round(vals[lo] + (vals[hi] - vals[lo]) * (k - lo), 4)


def slope_per_h(xs, ys):
    pts = [(x, y) for x, y in zip(xs, ys) if isinstance(y, (int, float))]
    if len(pts) < 3:
        return None
    n = len(pts); mx = sum(p[0] for p in pts) / n; my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    return round(sum((p[0] - mx) * (p[1] - my) for p in pts) / den * 3600, 5) if den else None


def jl(p: Path):
    out = []
    if p.exists():
        for l in p.read_text().splitlines():
            try:
                out.append(json.loads(l))
            except ValueError:
                pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--bucket-min", type=float, default=10)
    a = ap.parse_args()
    d = Path(a.dir)
    sp = jl(d / "speech.jsonl")
    llm = jl(d / "llm.jsonl")
    res = list(csv.DictReader(open(d / "res.csv"))) if (d / "res.csv").exists() else []
    start = next((r["t"] for r in sp if r.get("type") == "start"), None)
    end_rec = next((r for r in sp if r.get("type") == "end"), None)
    if start is None:
        print("no start record"); return 1
    B = a.bucket_min * 60
    bk = lambda t: int((t - start) // B)
    buckets: dict[int, dict] = {}
    for r in sp:
        if r.get("type") in ("utt", "tts"):
            buckets.setdefault(bk(r["t"]), {"utt": [], "tts": [], "llm": [], "res": []})[r["type"]].append(r)
    for r in llm:
        if r.get("server_decode_tps") and r.get("complete") and r.get("cache", True):
            buckets.setdefault(bk(r["t_end"]), {"utt": [], "tts": [], "llm": [], "res": []})["llm"].append(r)
    for r in res:
        t = float(r["t"])
        if t >= start:
            buckets.setdefault(bk(t), {"utt": [], "tts": [], "llm": [], "res": []})["res"].append(r)
    f = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else None
    rows = []
    for b in sorted(buckets):
        x = buckets[b]
        u, t, l, rs = x["utt"], x["tts"], x["llm"], x["res"]
        rows.append({
            "bucket": b, "t_min": round(b * a.bucket_min, 1), "utts": len(u),
            "asr_err": sum(1 for r in u if "asr_error" in r), "tts_err": sum(1 for r in t if "tts_error" in r),
            "asr_lat_p50": q([r.get("asr_lat_s") for r in u], .5), "asr_lat_p90": q([r.get("asr_lat_s") for r in u], .9),
            "asr_rtf_p50": q([r.get("asr_rtf") for r in u], .5),
            "tts_ttfa_p50": q([r.get("tts_ttfa_s") for r in t], .5), "tts_ttfa_p90": q([r.get("tts_ttfa_s") for r in t], .9),
            "tts_rtf_p50": q([r.get("tts_rtf") for r in t], .5),
            "llm_tps_med": q([r["server_decode_tps"] for r in l], .5), "llm_req": len(l),
            "speech_rss_gib": q([r.get("rss_gib") for r in u + t], 1.0),
            "target_rss_gib": q([f(r, "target_rss_gib") for r in rs], 1.0),
            "gufo_rss_gib": q([f(r, "gufo_rss_gib") for r in rs], 1.0), "omni_rss_gib": q([f(r, "omni_rss_gib") for r in rs], 1.0),
            "voice_rss_gib": q([f(r, "voice_rss_gib") for r in rs], 1.0),
            "gtt_gib": q([f(r, "gtt_used_gib") for r in rs], 1.0), "mem_avail_gib_min": q([f(r, "mem_avail_gib") for r in rs], 0.0),
            "socket_w": q([f(r, "socket_w") for r in rs], .5), "tctl_max": q([f(r, "tctl_c") for r in rs], 1.0),
            "t_gfx_max": q([f(r, "t_gfx_c") for r in rs], 1.0),
        })
    mid = lambda r: r["t_min"] * 60 + B / 2
    xs = [mid(r) for r in rows]
    drift = {k: {"first": rows[0][k] if rows else None, "last": rows[-1][k] if rows else None,
                 "slope_per_h": slope_per_h(xs, [r[k] for r in rows])}
             for k in ("asr_lat_p50", "asr_lat_p90", "asr_rtf_p50", "tts_ttfa_p50", "tts_rtf_p50", "llm_tps_med",
                       "speech_rss_gib", "target_rss_gib", "gufo_rss_gib", "omni_rss_gib", "voice_rss_gib", "gtt_gib",
                       "tctl_max")}
    # RSS leak check on the raw 5 s samples (more points than buckets)
    rt = [float(r["t"]) for r in res if r.get("target_rss_gib")]
    drift["target_rss_gib_raw_slope_per_h"] = slope_per_h(rt, [float(r["target_rss_gib"]) for r in res if r.get("target_rss_gib")])
    health = (d / "health.log").read_text().splitlines() if (d / "health.log").exists() else []
    dmesg = (d / "dmesg.log").read_text().splitlines() if (d / "dmesg.log").exists() else []
    utt = [r for r in sp if r.get("type") == "utt"]
    tts = [r for r in sp if r.get("type") == "tts"]
    summ = {"dir": str(d), "end": end_rec, "duration_h": round(((end_rec or {}).get("t", start) - start) / 3600, 3),
            "utts": len(utt), "tts": len(tts),
            "asr_errors": sum(1 for r in utt if "asr_error" in r) + sum(1 for r in sp if r.get("type") == "error"),
            "tts_errors": sum(1 for r in tts if "tts_error" in r),
            "asr_lat_p50": q([r.get("asr_lat_s") for r in utt], .5), "asr_lat_p90": q([r.get("asr_lat_s") for r in utt], .9),
            "asr_lat_p99": q([r.get("asr_lat_s") for r in utt], .99), "asr_lat_max": q([r.get("asr_lat_s") for r in utt], 1.0),
            "tts_ttfa_p50": q([r.get("tts_ttfa_s") for r in tts], .5), "tts_ttfa_p90": q([r.get("tts_ttfa_s") for r in tts], .9),
            "tts_ttfa_p99": q([r.get("tts_ttfa_s") for r in tts], .99),
            "llm_requests": len(llm), "llm_errors": sum(1 for r in llm if "error" in r),
            "llm_tps_median": q([r.get("server_decode_tps") for r in llm if r.get("cache", True)], .5),
            "health_checks": len(health), "health_failures": sum(1 for h in health if "FAIL" in h),
            "dmesg_lines": len(dmesg), "drift": drift, "buckets": rows}
    (d / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    cols = ["t_min", "utts", "asr_lat_p50", "asr_lat_p90", "asr_rtf_p50", "tts_ttfa_p50", "tts_rtf_p50", "llm_tps_med",
            "speech_rss_gib", "gufo_rss_gib", "voice_rss_gib", "gtt_gib", "mem_avail_gib_min", "socket_w", "tctl_max"]
    print("| " + " | ".join(cols) + " |"); print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join("–" if r[c] is None else str(r[c]) for c in cols) + " |")
    print(json.dumps({k: v for k, v in summ.items() if k not in ("buckets",)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
