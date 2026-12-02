#!/usr/bin/env python3
"""Fill manifest `metrics` of every bundle from raw data in the repo and print the bundle table (owner: devops).

Sources (every number is read from a file, never typed in):
  * load: reports/speech/data/devops/bundles/<name>/loadtime-idle-{cold,fullcold,warm}.json (bundle_load.sh)
  * quality / speed: rows of teammates' CSVs selected in QUALITY below (asr p2_asr_runs.csv, asr/mlq phase-1 CSVs)
    scripts/speech/bundle_metrics.py [--write]      # --write updates manifests + regenerates READMEs
"""
from __future__ import annotations

import csv
import glob
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DELIV = os.path.join(REPO, "deliverables", "speech-models")
D = "reports/speech/data"
P2 = f"{D}/asr/phase2/p2_asr_runs.csv"
MLQ_TTS = f"{D}/mlq/tts_runs.csv"
MLQ_ASR = f"{D}/mlq/asr_runs.csv"
TTS2 = f"{D}/tts/tts_runs.csv"
ASR1 = f"{D}/asr/asr_runs.csv"

# bundle -> list of (metric name, csv, {col: value} row filter, value column, unit, condition text)
QUALITY = {
    "asr-multi-parakeet-tdt-0.6b-v3-int8": [   # i8pw-optext encoder (mlq 04 v2)
        ("WER smoke-en", MLQ_ASR, {"set": "smoke-en", "tag": "p2-pk3-i8pwopt-t4"}, "err", "%", "idle, 4 thr, optext file"),
        ("WER short-de", MLQ_ASR, {"set": "short-de", "tag": "p2-pk3-i8pw-t4"}, "err", "%", "idle, 4 thr (i8pw, same graph)"),
        ("WER short-fr", MLQ_ASR, {"set": "short-fr", "tag": "p2-pk3-i8pw-t4"}, "err", "%", "idle, 4 thr (i8pw, same graph)"),
        ("segment decode p50 short-de", MLQ_ASR, {"set": "short-de", "tag": "p2-pk3-i8pw-t4"}, "seg_p50_ms", "ms", "idle, 4 thr"),
    ],
    "asr-multi-parakeet-tdt-0.6b-v3-i8mm-dictation": [
        ("WER smoke-en", MLQ_ASR, {"set": "smoke-en", "tag": "p2-pk3-i8mm-t4"}, "err", "%", "idle, 4 thr (i8mm, same graph)"),
        ("WER short-de", MLQ_ASR, {"set": "short-de", "tag": "p2-pk3-i8mm-t4"}, "err", "%", "idle, 4 thr"),
        ("WER short-fr", MLQ_ASR, {"set": "short-fr", "tag": "p2-pk3-i8mm-t4"}, "err", "%", "idle, 4 thr"),
        ("segment decode p50 short-de", MLQ_ASR, {"set": "short-de", "tag": "p2-pk3-i8mm-t4"}, "seg_p50_ms", "ms", "idle, 4 thr"),
    ],
    "asr-multi-canary-180m-flash-int8": [
        ("WER short-de", P2, {"set": "short-de", "model": "canary180"}, "err", "%", "idle, 4 thr"),
        ("WER cmd-de", P2, {"set": "cmd-de", "model": "canary180"}, "err", "%", "idle, 4 thr"),
        ("WER short-fr", P2, {"set": "short-fr", "model": "canary180"}, "err", "%", "idle, 4 thr"),
        ("WER cmd-fr", P2, {"set": "cmd-fr", "model": "canary180"}, "err", "%", "idle, 4 thr"),
        ("PTT latency p50 short-de", P2, {"set": "short-de", "model": "canary180"}, "lat_p50_ms", "ms", "idle, 4 thr"),
    ],
    "asr-de-fastconformer-hybrid-large-pc-int8": [
        ("WER short-de", P2, {"set": "short-de", "model": "fc-de-pc"}, "err", "%", "idle, 4 thr"),
        ("WER cmd-de", P2, {"set": "cmd-de", "model": "fc-de-pc"}, "err", "%", "idle, 4 thr"),
        ("PTT latency p50 short-de", P2, {"set": "short-de", "model": "fc-de-pc"}, "lat_p50_ms", "ms", "idle, 4 thr"),
    ],
    "tts-de-kittentts2-nano": [
        ("TTFA p50 (whole reply) tts-smoke-de", TTS2, {'cand': 'kitten2-nano', 'lang': 'de', 'texts': 'tts-smoke-de', 'threads': '4', 'condition': 'idle'}, "ttfa_full_p50", "s", "idle, 4 thr (tts 07)"),
        ("TTFA p50 (whole reply) tts-smoke-de", TTS2, {'cand': 'kitten2-nano', 'lang': 'de', 'texts': 'tts-smoke-de', 'threads': '4', 'condition': 'llm-decode'}, "ttfa_full_p50", "s", "llm-decode, 4 thr (tts 07)"),
        ("RTF p50 tts-smoke-de", TTS2, {'cand': 'kitten2-nano', 'lang': 'de', 'texts': 'tts-smoke-de', 'threads': '4', 'condition': 'idle'}, "rtf_p50", "", "idle, 4 thr (tts 07)"),
        ("round-trip WER tts-smoke-de", TTS2, {'cand': 'kitten2-nano', 'lang': 'de', 'texts': 'tts-smoke-de', 'threads': '4', 'condition': 'idle'}, "rt_err", "%", "idle, 4 thr (tts 07)"),
        ("UTMOS tts-smoke-de", TTS2, {'cand': 'kitten2-nano', 'lang': 'de', 'texts': 'tts-smoke-de', 'threads': '4', 'condition': 'idle'}, "utmos", "", "idle, 4 thr (tts 07)"),
    ],
    "tts-fr-kittentts2-mini": [
        ("TTFA p50 (whole reply) tts-smoke-fr", TTS2, {'cand': 'kitten2-mini', 'lang': 'fr', 'texts': 'tts-smoke-fr', 'threads': '4', 'condition': 'idle'}, "ttfa_full_p50", "s", "idle, 4 thr (tts 07)"),
        ("TTFA p50 (whole reply) tts-smoke-fr", TTS2, {'cand': 'kitten2-mini', 'lang': 'fr', 'texts': 'tts-smoke-fr', 'threads': '4', 'condition': 'llm-decode'}, "ttfa_full_p50", "s", "llm-decode, 4 thr (tts 07)"),
        ("RTF p50 tts-smoke-fr", TTS2, {'cand': 'kitten2-mini', 'lang': 'fr', 'texts': 'tts-smoke-fr', 'threads': '4', 'condition': 'idle'}, "rtf_p50", "", "idle, 4 thr (tts 07)"),
        ("round-trip WER tts-smoke-fr", TTS2, {'cand': 'kitten2-mini', 'lang': 'fr', 'texts': 'tts-smoke-fr', 'threads': '4', 'condition': 'idle'}, "rt_err", "%", "idle, 4 thr (tts 07)"),
        ("UTMOS tts-smoke-fr", TTS2, {'cand': 'kitten2-mini', 'lang': 'fr', 'texts': 'tts-smoke-fr', 'threads': '4', 'condition': 'idle'}, "utmos", "", "idle, 4 thr (tts 07)"),
    ],
    "tts-de-piper15-thorsten-medium": [
        ("TTFA p50 (whole reply) tts-smoke-de", TTS2, {'cand': 'piper15-de-thorsten', 'lang': 'de', 'texts': 'tts-smoke-de', 'threads': '4', 'condition': 'idle'}, "ttfa_full_p50", "s", "idle, 4 thr (tts 07)"),
        ("TTFA p50 (whole reply) tts-smoke-de", TTS2, {'cand': 'piper15-de-thorsten', 'lang': 'de', 'texts': 'tts-smoke-de', 'threads': '4', 'condition': 'llm-decode'}, "ttfa_full_p50", "s", "llm-decode, 4 thr (tts 07)"),
        ("RTF p50 tts-smoke-de", TTS2, {'cand': 'piper15-de-thorsten', 'lang': 'de', 'texts': 'tts-smoke-de', 'threads': '4', 'condition': 'idle'}, "rtf_p50", "", "idle, 4 thr (tts 07)"),
        ("round-trip WER tts-smoke-de", TTS2, {'cand': 'piper15-de-thorsten', 'lang': 'de', 'texts': 'tts-smoke-de', 'threads': '4', 'condition': 'idle'}, "rt_err", "%", "idle, 4 thr (tts 07)"),
        ("UTMOS tts-smoke-de", TTS2, {'cand': 'piper15-de-thorsten', 'lang': 'de', 'texts': 'tts-smoke-de', 'threads': '4', 'condition': 'idle'}, "utmos", "", "idle, 4 thr (tts 07)"),
    ],
    "tts-fr-piper15-siwis-medium": [
        ("TTFA p50 (whole reply) tts-smoke-fr", TTS2, {'cand': 'piper15-fr-siwis', 'lang': 'fr', 'texts': 'tts-smoke-fr', 'threads': '4', 'condition': 'idle'}, "ttfa_full_p50", "s", "idle, 4 thr (tts 07)"),
        ("TTFA p50 (whole reply) tts-smoke-fr", TTS2, {'cand': 'piper15-fr-siwis', 'lang': 'fr', 'texts': 'tts-smoke-fr', 'threads': '4', 'condition': 'llm-decode'}, "ttfa_full_p50", "s", "llm-decode, 4 thr (tts 07)"),
        ("RTF p50 tts-smoke-fr", TTS2, {'cand': 'piper15-fr-siwis', 'lang': 'fr', 'texts': 'tts-smoke-fr', 'threads': '4', 'condition': 'idle'}, "rtf_p50", "", "idle, 4 thr (tts 07)"),
        ("round-trip WER tts-smoke-fr", TTS2, {'cand': 'piper15-fr-siwis', 'lang': 'fr', 'texts': 'tts-smoke-fr', 'threads': '4', 'condition': 'idle'}, "rt_err", "%", "idle, 4 thr (tts 07)"),
        ("UTMOS tts-smoke-fr", TTS2, {'cand': 'piper15-fr-siwis', 'lang': 'fr', 'texts': 'tts-smoke-fr', 'threads': '4', 'condition': 'idle'}, "utmos", "", "idle, 4 thr (tts 07)"),
    ],
    "tts-en-piper15-joe": [
        ("TTFA p50 (whole reply) tts-smoke-en", TTS2, {'cand': 'piper15-en-joe', 'lang': 'en', 'texts': 'tts-smoke-en', 'threads': '4', 'condition': 'idle'}, "ttfa_full_p50", "s", "idle, 4 thr (tts 07)"),
        ("TTFA p50 (whole reply) tts-smoke-en", TTS2, {'cand': 'piper15-en-joe', 'lang': 'en', 'texts': 'tts-smoke-en', 'threads': '4', 'condition': 'llm-decode'}, "ttfa_full_p50", "s", "llm-decode, 4 thr (tts 07)"),
        ("RTF p50 tts-smoke-en", TTS2, {'cand': 'piper15-en-joe', 'lang': 'en', 'texts': 'tts-smoke-en', 'threads': '4', 'condition': 'idle'}, "rtf_p50", "", "idle, 4 thr (tts 07)"),
        ("round-trip WER tts-smoke-en", TTS2, {'cand': 'piper15-en-joe', 'lang': 'en', 'texts': 'tts-smoke-en', 'threads': '4', 'condition': 'idle'}, "rt_err", "%", "idle, 4 thr (tts 07)"),
        ("UTMOS tts-smoke-en", TTS2, {'cand': 'piper15-en-joe', 'lang': 'en', 'texts': 'tts-smoke-en', 'threads': '4', 'condition': 'idle'}, "utmos", "", "idle, 4 thr (tts 07)"),
    ],
    "tts-en-kokoro-82m-v1.0-int8": [
        ("TTFA p50 smoke_en", MLQ_TTS, {"tag": "kk-int8dyn-t4", "condition": "idle"}, "ttfa_full_p50", "s", "idle, 4 thr"),
        ("TTFA p50 smoke_en", MLQ_TTS, {"tag": "kk-int8dyn-t4", "condition": "llm-decode"}, "ttfa_full_p50", "s", "LLM decoding, 4 thr"),
        ("round-trip WER smoke_en", MLQ_TTS, {"tag": "kk-int8dyn-t4", "condition": "idle"}, "rt_err", "%", "Parakeet v2 ASR"),
        ("UTMOS smoke_en", MLQ_TTS, {"tag": "kk-int8dyn-t4", "condition": "idle"}, "utmos", "", "UTMOS22 strong"),
    ],
}


def rows(path):
    p = os.path.join(REPO, path)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def pick(path, flt, col):
    rr = [r for r in rows(path) if all(r.get(k) == v for k, v in flt.items()) and r.get(col) not in (None, "")]
    return rr[-1][col] if rr else None      # last row = latest run


def load_metrics(name):
    out = []
    for cond in ("warm", "cold", "fullcold"):
        rel = f"{D}/devops/bundles/{name}/loadtime-idle-{cond}.json"
        p = os.path.join(REPO, rel)
        if not os.path.exists(p):
            continue
        s = next(iter(json.load(open(p))["summary"].values()))
        out.append({"name": f"{cond} load: ready (model loaded)", "value": s["ready_s_median"], "unit": "s",
                    "condition": f"median of {s['n']}, LLM idle, recommended threads", "source": rel})
        out.append({"name": f"{cond} load: first result", "value": s["first_result_s_median"], "unit": "s",
                    "condition": "selftest input", "source": rel})
        if cond == "warm":
            out.append({"name": "peak RSS (whole process, selftest)", "value": s["peak_rss_mib_median"], "unit": "MiB",
                        "condition": "loadtime sampler", "source": rel})
    return out


def main() -> int:
    write = "--write" in sys.argv
    table = []
    for mp in sorted(glob.glob(os.path.join(DELIV, "*", "manifest.json"))):
        m = json.load(open(mp))
        n = m["name"]
        met = load_metrics(n)
        for name, path, flt, col, unit, cond in QUALITY.get(n, []):
            v = pick(path, flt, col)
            if v is not None:
                met.append({"name": name, "value": float(v), "unit": unit, "condition": cond,
                            "source": f"{path} ({', '.join(f'{k}={x}' for k, x in flt.items())})"})
        if write:
            m["metrics"] = met
            with open(mp, "w") as f:
                json.dump(m, f, indent=1, ensure_ascii=False)
                f.write("\n")
        g = {x["name"]: x["value"] for x in met}
        table.append((n, m["task"], m.get("languages") or [m["language"]], m["licence"]["spdx"],
                      "DEPRECATED" if m.get("deprecated") else "FLAGGED" if "FLAGGED" in m["licence"].get("runtime_note", "") or "confirm" in m["licence"].get("runtime_note", "") else "",
                      m.get("size_mib"), g.get("cold load: ready (model loaded)"), g.get("warm load: ready (model loaded)"),
                      g.get("cold load: first result"), g.get("peak RSS (whole process, selftest)")))
    if write:
        subprocess.run([sys.executable, os.path.join(REPO, "scripts/speech/make_bundle.py"), "--readme"] +
                       [os.path.dirname(p) for p in sorted(glob.glob(os.path.join(DELIV, "*", "manifest.json")))], check=True)
    print("| bundle | task | lang | licence | size MiB | cold ready s | warm ready s | cold first result s | peak RSS MiB |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n, t, langs, lic, flag, size, cr, wr, cf, rss in table:
        f = lambda x: "–" if x is None else x  # noqa: E731
        print(f"| `{n}` | {t} | {','.join(langs) if isinstance(langs, list) else langs} | {lic}{' **deprecated**' if flag == 'DEPRECATED' else ' ⚑' if flag else ''} | "
              f"{f(size)} | {f(cr)} | {f(wr)} | {f(cf)} | {f(rss)} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
