"""Per-language markdown tables for 07-tts-shortlist.md from reports/speech/data/tts/{tts_runs.csv,load_summary.csv}.

    python3 speech_eval/tts/table.py [LANG...]
Quality set per language: en tts-smoke-en, zh tts-smoke-zh, de/fr tts2-{de,fr}; TN: tts-tn-{en,zh}, tts2-tn-{de,fr}
(+ hold-out tts2-tnho-{de,fr}). Latest idle run per (cand, set, threads=4) is used. DE/FR error = rescore.py WER (CER).
"""
from __future__ import annotations

import csv
import sys

D = "/home/tcl/projects/intelligent_wakeup-sim/reports/speech/data/tts"
LIC = {
    "kokoro-onnx": "Apache-2.0 (ff_siwis data CC-BY)", "kokoro-onnx-int8": "Apache-2.0 (ff_siwis data CC-BY)",
    "kokoro11": "Apache-2.0", "kokoro11-int8": "Apache-2.0", "melo-zh": "MIT (data undisclosed)", "melo-en": "MIT (data undisclosed)",
    "matcha-zh-en": "FLAG: Apache card, data undisclosed (Baker recipe)", "matcha-en-ljs": "Apache (LJSpeech PD)",
    "kitten-nano": "Apache-2.0", "kitten-micro": "Apache-2.0", "kitten-mini": "Apache-2.0",
    "kitten2-nano": "Apache-2.0", "kitten2-nano-int4": "Apache-2.0", "kitten2-mini": "Apache-2.0",
    "supertonic3": "FLAG: OpenRAIL-M (use restrictions)", "chatterbox-mtl": "MIT (+Perth watermark)",
    "piper-en-joe": "FLAG: lessac base (sherpa tarball)", "piper-en-joe-int8": "FLAG: lessac base (sherpa tarball)", "piper-en-kristin": "PD (LibriVox)",
    "piper-en-cori": "PD (LibriVox), from scratch", "piper-en-ljspeech": "PD (LJSpeech); base unverified",
    "piper-en-lessac": "EXCLUDED: Blizzard research licence", "piper-en-amy": "FLAG: unclear",
    "piper-de-thorsten": "FLAG: lessac base (sherpa tarball)", "piper-de-thorsten-int8": "FLAG: lessac base (sherpa tarball)",
    "piper-de-thorsten-high": "FLAG: lessac base", "piper-de-kerstin": "FLAG: Ryan base (NC-SA)",
    "piper-de-eva_k": "FLAG: M-AILABS licence unverified", "piper-de-ramona": "FLAG: M-AILABS licence unverified",
    "piper-de-dii": "FLAG: unverified", "piper-de-miro": "FLAG: unverified", "coqui-de-css10": "BSD-3 / CSS10 (LibriVox PD)",
    "coqui-fr-css10": "BSD-3 / CSS10 (LibriVox PD)", "piper-fr-siwis": "FLAG: lessac base (sherpa tarball)",
    "piper-fr-siwis-int8": "FLAG: lessac base (sherpa tarball)", "piper-fr-siwis-low": "FLAG: Ryan base",
    "piper-fr-upmc": "FLAG: lessac base + CC-BY-SA", "piper-fr-gilles": "FLAG: Ryan base", "piper-fr-miro": "FLAG: unverified",
    "piper-fr-tjiho": "FLAG: unverified", "piper-zh-chaowen": "EXCLUDE: Xiao Ya (Baker NC) base (sherpa tarball)", "piper-zh-chaowen-int8": "EXCLUDE: Xiao Ya (Baker NC) base",
    "piper15-de-thorsten": "CC0 (rdh base CC0), Piper 1.5", "piper15-de-kerstin": "CC0 (hifi_tts_92 CC-BY base)",
    "piper15-fr-siwis": "CC-BY 4.0 (hifi_tts_92 CC-BY base)", "piper15-en-joe": "CC0 (rdh base CC0)",
    "piper-zh-huayan": "FLAG: licence 'Unknown' + lessac base",
}
QSET = {"en": "tts-smoke-en", "zh": "tts-smoke-zh", "de": "tts-smoke-de", "fr": "tts-smoke-fr"}
TSET = {"en": "tts-tn-en", "zh": "tts-tn-zh", "de": "tts-tn-de", "fr": "tts-tn-fr"}
HSET = {"de": "tts2-tnho-de", "fr": "tts2-tnho-fr"}


def f(x, nd=2):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "–"


def err(r, lang):
    if not r:
        return "–"
    if lang in ("de", "fr") and r.get("rt_ml_wer"):
        return f"{f(r['rt_ml_wer'], 1)} ({f(r['rt_ml_cer'], 1)})"
    return f(r.get("rt_err"), 1)


def main(langs):
    runs = list(csv.DictReader(open(f"{D}/tts_runs.csv")))
    load = list(csv.DictReader(open(f"{D}/load_summary.csv")))
    for lang in langs:
        latest = {}
        for r in runs:
            if r["lang"] == lang and r["condition"] == "idle" and str(r["threads"]) == "4":
                latest[(r["cand"], r["texts"])] = r            # csv is sorted by path -> later run wins
        cands = sorted({c for c, _ in latest})
        print(f"\n### {lang.upper()}\n")
        print("| cand | licence | disk MiB | RSS MiB (reply / set) | cold spawn→1st audio s | warm s | TTFA chunked p50/p90 ms | RTF p50 | RT err % | TN err % | hold-out TN % | UTMOS | DNSMOS |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        rows = []
        for c in cands:
            q, t, h = latest.get((c, QSET[lang])), latest.get((c, TSET[lang])), latest.get((c, HSET.get(lang, "")))
            L = {(x["mode"]): x for x in load if x["cand"] == c and x["lang"] == lang and x["threads"] == "4" and x["condition"] == "idle"}
            cold, warm = L.get("cold", {}), L.get("warm", {})
            rows.append((float(q["rt_ml_wer"] or q["rt_err"] or 999) if q else 999, c, q, t, h, cold, warm))
        for _, c, q, t, h, cold, warm in sorted(rows):
            print(f"| {c} | {LIC.get(c, '?')} | {f(cold.get('disk_mib') or warm.get('disk_mib'), 0)} | "
                  f"{f(warm.get('maxrss_mib'), 0)} / {f(q and q['rss_peak_mib'], 0)} | {f(cold.get('spawn_first_audio_s'))} | "
                  f"{f(warm.get('spawn_first_audio_s'))} | {f(q and float(q['ttfa_chunked_p50']) * 1000, 0)}/{f(q and float(q['ttfa_chunked_p90']) * 1000, 0)} | "
                  f"{f(q and q['rtf_p50'], 3)} | {err(q, lang)} | {err(t, lang)} | {err(h, lang)} | {f(q and q['utmos'])} | {f(q and q['dnsmos_ovrl'])} |")


if __name__ == "__main__":
    main(sys.argv[1:] or ["en", "de", "fr", "zh"])
