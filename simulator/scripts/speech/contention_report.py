#!/usr/bin/env python3
"""Summarise contention runs (scripts/speech/contention.sh). Owner: devops. Stdlib only.

    scripts/speech/contention_report.py [DIR]   (default reports/speech/data/devops/contention)

Writes DIR/summary.json and prints a markdown table. LLM tok/s = gufo server-side decode rate of requests that lie
entirely inside a window (pre = LLM alone before, during = speech running [speech_loop start..end records],
post = LLM alone after). Slowdown = 1 - during / mean(pre, post).
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def q(vals, p):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    k = (len(vals) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(vals) - 1)
    return round(vals[lo] + (vals[hi] - vals[lo]) * (k - lo), 4)


def jl(p: Path):
    if not p.exists():
        return []
    out = []
    for l in p.read_text().splitlines():
        try:
            out.append(json.loads(l))
        except ValueError:
            pass
    return out


def speech_stats(rows):
    utt = [r for r in rows if r.get("type") == "utt"]
    tts = [r for r in rows if r.get("type") == "tts"]
    end = next((r for r in rows if r.get("type") == "end"), {})
    s = {"utts": len(utt), "asr_err": sum(1 for r in utt if "asr_error" in r) + sum(1 for r in rows if r.get("type") == "error"),
         "tts": len(tts), "tts_err": sum(1 for r in tts if "tts_error" in r), "audio_fed_s": end.get("audio_fed_s"),
         "elapsed_s": end.get("elapsed_s")}
    for k in ("asr_lat_s", "asr_rtf", "asr_dec_s"):
        s[f"{k}_p50"] = q([r.get(k) for r in utt], .5)
        s[f"{k}_p90"] = q([r.get(k) for r in utt], .9)
    for k in ("tts_ttfa_s", "tts_rtf"):
        s[f"{k}_p50"] = q([r.get(k) for r in tts], .5)
        s[f"{k}_p90"] = q([r.get(k) for r in tts], .9)
    return s


def window(rows, a, b):
    v = [r["server_decode_tps"] for r in rows if r.get("server_decode_tps") and r.get("complete")
         and r.get("cache", True) and r["t_start"] >= a and r["t_end"] <= b]
    return {"n": len(v), "median": round(statistics.median(v), 2) if v else None,
            "p10": q(v, .1), "p90": q(v, .9)}


def main() -> int:
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/tcl/projects/intelligent_wakeup-sim/reports/speech/data/devops/contention")
    res = {}
    for marks in sorted(d.glob("*.marks")):
        c = marks.name[:-6]
        m = {}
        for l in marks.read_text().splitlines():
            k, t = l.split()
            m[k] = float(t)
        llm = jl(d / f"{c}.llm.jsonl")
        sl = jl(d / f"{c}.speech_llm.jsonl")
        st = next((r["t"] for r in sl if r.get("type") == "start"), m.get("during_start"))
        en = next((r["t"] for r in sl if r.get("type") == "end"), m.get("during_end"))
        r = {"pre": window(llm, m.get("pre_start", 0), m.get("pre_end", 0)),
             "during": window(llm, st, en),
             "post": window(llm, m.get("post_start", 0), m.get("post_end", 0))}
        ref = [x["median"] for x in (r["pre"], r["post"]) if x["median"]]
        if ref and r["during"]["median"]:
            base = sum(ref) / len(ref)
            r["llm_slowdown_pct"] = round(100 * (1 - r["during"]["median"] / base), 1)
        r["speech_alone"] = speech_stats(jl(d / f"{c}.speech_alone.jsonl"))
        r["speech_llm"] = speech_stats(sl)
        rj = d / f"{c}.res.json"
        if rj.exists():
            x = json.loads(rj.read_text())
            r["res"] = {k: x.get(k) for k in ("target_cpu_pct_mean", "target_rss_gib_peak", "target_gpu_gib_peak",
                                                "gufo_cpu_pct_mean", "socket_w_mean", "cpu_w_mean", "gfx_w_mean",
                                                "npu_w_mean", "tctl_c_peak", "stt_cpu_pct_mean")}
        res[c] = r
    (d / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    print("| condition | LLM tok/s pre / during / post (n) | LLM slowdown | ASR lat p50/p90 alone → +LLM (s) | ASR RTF p50 alone → +LLM | TTS TTFA p50 alone → +LLM (s) | TTS RTF p50 alone → +LLM | speech CPU% | Tctl peak |")
    print("|---|---|---|---|---|---|---|---|---|")
    f = lambda v: "–" if v is None else (f"{v:.3g}" if isinstance(v, float) else str(v))
    for c, r in res.items():
        a, b = r["speech_alone"], r["speech_llm"]
        rs = r.get("res", {})
        print(f"| {c} | {f(r['pre']['median'])} / {f(r['during']['median'])} / {f(r['post']['median'])} "
              f"({r['pre']['n']}/{r['during']['n']}/{r['post']['n']}) | {f(r.get('llm_slowdown_pct'))}% | "
              f"{f(a['asr_lat_s_p50'])}/{f(a['asr_lat_s_p90'])} → {f(b['asr_lat_s_p50'])}/{f(b['asr_lat_s_p90'])} | "
              f"{f(a['asr_rtf_p50'])} → {f(b['asr_rtf_p50'])} | {f(a['tts_ttfa_s_p50'])} → {f(b['tts_ttfa_s_p50'])} | "
              f"{f(a['tts_rtf_p50'])} → {f(b['tts_rtf_p50'])} | {f(rs.get('target_cpu_pct_mean'))} | {f(rs.get('tctl_c_peak'))} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
