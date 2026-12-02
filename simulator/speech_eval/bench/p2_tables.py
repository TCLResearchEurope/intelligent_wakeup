#!/usr/bin/env python3
"""Phase-2 ASR tables for 03-latency-quality.md (owner: asr). Pure formatting of raw data:
  reports/speech/data/asr/phase2/p2_asr_runs.csv   (p2_collect.py: short-/cmd- sets, segment = PTT)
  reports/speech/data/asr/phase2/load.jsonl        (loadprobe.py: cold/warm reload)
  reports/speech/data/asr/phase2/longform.jsonl    (longform.py: dictation)
  python3 speech_eval/bench/p2_tables.py [lang ...]
"""
from __future__ import annotations

import csv
import json
import os
import sys

D = "/home/tcl/projects/intelligent_wakeup-sim/reports/speech/data/asr/phase2"
LIC = {"pk2": "CC-BY-4.0", "pk3": "CC-BY-4.0", "pk3-i8mm": "CC-BY-4.0", "pk3-i8pw": "CC-BY-4.0", "canary180": "CC-BY-4.0", "fc-de-pc": "CC-BY-4.0",
       "fc-multi": "NGC ToU (flag)", "kroko-de": "CC-BY-SA (flag)", "kroko-fr": "CC-BY-SA (flag)",
       "kroko-en": "CC-BY-SA (flag)", "zf-fr": "Apache-2.0", "whisper-base": "MIT", "whisper-small": "MIT",
       "whisper-turbo": "MIT", "moonshine-en": "MIT", "qwen3asr": "Apache-2.0", "sensevoice": "FunASR licence (flag)",
       "paraformer": "FunASR licence (flag)", "zf-zh-en": "Apache-2.0", "firered2": "Apache-2.0",
       "funasr-nano": "Apache-2.0 (HF tag)", "omni300": "Apache-2.0", "cohere": "Apache-2.0"}
MODEL_OF = {"nemo-parakeet-tdt-0.6b-v2-int8": "pk2", "parakeet-v3-i8mm": "pk3-i8mm", "parakeet-v3-i8pw-optext": "pk3-i8pw", "nemo-parakeet-tdt-0.6b-v3-int8": "pk3",
            "nemo-canary-180m-flash-en-es-de-fr-int8": "canary180",
            "nemo-transducer-stt_de_fastconformer_hybrid_large_pc-int8": "fc-de-pc",
            "nemo-fast-conformer-transducer-en-de-es-fr-14288-int8": "fc-multi",
            "streaming-zipformer-fr-2023-04-14": "zf-fr", "moonshine-base-en-quantized-2026-02-27": "moonshine-en",
            "whisper-base": "whisper-base", "whisper-small": "whisper-small", "whisper-turbo": "whisper-turbo",
            "qwen3-asr-0.6B-int8-2026-03-25": "qwen3asr", "sense-voice-zh-en-ja-ko-yue-int8-2024-07-17": "sensevoice",
            "paraformer-zh-int8-2025-10-07": "paraformer", "fire-red-asr2-zh_en-int8-2026-02-26": "firered2",
            "funasr-nano-int8-2025-12-30": "funasr-nano", "streaming-zipformer-bilingual-zh-en-2023-02-20": "zf-zh-en"}
for k in ("de", "fr", "en"):
    MODEL_OF[f"streaming-zipformer-{k}-kroko-2025-08-06"] = f"kroko-{k}"


def key(model: str) -> str:
    m = model.replace("sherpa-onnx-", "")
    return MODEL_OF.get(m, m)


def main() -> None:
    langs = sys.argv[1:] or ["en", "de", "fr", "zh"]
    runs = list(csv.DictReader(open(f"{D}/p2_asr_runs.csv")))
    load = {}
    if os.path.exists(f"{D}/load.jsonl"):
        for line in open(f"{D}/load.jsonl"):
            x = json.loads(line)
            if x.get("tag") and x["tag"] != "test":
                load[x["tag"]] = x
    lf = [json.loads(x) for x in open(f"{D}/longform.jsonl")] if os.path.exists(f"{D}/longform.jsonl") else []
    for lang in langs:
        rows = {}
        for r in runs:
            if r["lang"] != lang or r["condition"] != "idle":
                continue
            d = rows.setdefault(r["model"], {})
            k = r["set"].split("-")[0]
            if k not in d or d[k]["threads"] != "4":       # prefer the 4-thread run when several exist
                d[k] = r
        print(f"\n#### {lang.upper()} — push-to-talk (idle, CPU, segment = whole utterance at PTT release)\n")
        print("| # | model | licence | thr | cmd WER | short WER (FLEURS / CV) | short PC-WER | PTT latency p50/p90 ms (cmd · short) | RTF | peak RSS MiB | disk MiB | cold → first text s | warm → first text s |")
        print("|---|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|")
        order = sorted(rows, key=lambda m: (0, float(rows[m]["short"]["err"])) if "short" in rows[m]
                       else (1, float(rows[m]["cmd"]["err"])))           # cmd-only models (Cohere) last
        for i, m in enumerate(order, 1):
            c, s = rows[m].get("cmd"), rows[m].get("short")
            L = load.get(m, {})
            f = lambda v: "–" if v in (None, "") else v
            print(f"| {i} | {m} | {LIC.get(m, '?')} | {(s or c)['threads']} | {f(c and c['err'])} | "
                  f"{f(s and s['err'])} ({f(s and s['err_fleurs'])} / {f(s and s['err_cv'])}) | {f(s and s['pc_err'])} | "
                  f"{f(c and c['lat_p50_ms'])}/{f(c and c['lat_p90_ms'])} · {f(s and s['lat_p50_ms'])}/{f(s and s['lat_p90_ms'])} | "
                  f"{f(s and s['rtf'])} | {f(s and s['rss_peak_mib'])} | {f(L.get('model_mib'))} | "
                  f"{f(L.get('cold_spawn_to_text_s'))} | {f(L.get('warm_spawn_to_text_s'))} |")
        lrows = [x for x in lf if x["lang"] == lang and x.get("tag") not in ("test",)]
        if lrows:
            print(f"\n#### {lang.upper()} — dictation (long-{lang}, idle, CPU)\n")
            print("| model | strategy | recs / min | WER/CER | PC-WER/CER | latency after release p50/p90 s | partial lag p50 s | RTF | peak RSS MiB | run tag · cond |")
            print("|---|---|---|---:|---:|---|---:|---:|---:|---|")
            for x in sorted(lrows, key=lambda x: (x.get("tag", ""), x["pc_err"])):
                st = x["strategy"] + (f" sil{x['vad']['min_sil']}/max{x['vad']['max_seg']:.0f}" if x.get("vad") else "")
                print(f"| {key(x['model'])} | {st} | {x['recordings']} / {x['audio_min']} | {x['err']} | {x['pc_err']} | "
                      f"{x['lat_release_p50_s']}/{x['lat_release_p90_s']} | {x['partial_lag_p50_s']} | {x['rtf']} | "
                      f"{x['rss_peak_mib']} | {x.get('tag', '')}{'' if x.get('condition', 'idle') == 'idle' else ' · ' + x['condition']} |")




def extra() -> None:
    """Thread sweep + LLM-load table (cmd sets) and cold/warm load table."""
    runs = list(csv.DictReader(open(f"{D}/p2_asr_runs.csv")))
    cmd = [r for r in runs if r["set"].startswith("cmd-")]
    multi = {(r["set"], r["model"]) for r in cmd if r["threads"] != "4" or r["condition"] != "idle"}
    print("\n| set | model | thr | cond | WER/CER | PTT p50/p90 ms | RTF | CPU % | peak RSS MiB |")
    print("|---|---|---:|---|---:|---|---:|---:|---:|")
    for r in sorted((r for r in cmd if (r["set"], r["model"]) in multi),
                    key=lambda r: (r["set"], r["model"], r["condition"], int(r["threads"]))):
        print(f"| {r['set']} | {r['model']} | {r['threads']} | {r['condition']} | {r['err']} | "
              f"{r['lat_p50_ms']}/{r['lat_p90_ms']} | {r['rtf']} | {float(r['cpu_pct']):.0f} | {r['rss_peak_mib']} |")
    print("\n| model | files MiB | cold: spawn→ready / →first text s | warm: spawn→ready / →first text s | build s (cold/warm) | 2nd decode s (4.5 s clip) | peak RSS MiB | licence |")
    print("|---|---:|---|---|---|---:|---:|---|")
    seen = {}
    for line in open(f"{D}/load.jsonl"):
        x = json.loads(line)
        if x.get("tag") not in (None, "", "test"):
            seen[x["tag"]] = x
    for t, x in sorted(seen.items(), key=lambda kv: kv[1]["cold_spawn_to_text_s"]):
        print(f"| {t} | {x['model_mib']} | {x['cold_spawn_to_ready_s']} / {x['cold_spawn_to_text_s']} | "
              f"{x['warm_spawn_to_ready_s']} / {x['warm_spawn_to_text_s']} | {x['cold_build_s']}/{x['warm_build_s']} | "
              f"{x['second_decode_s']} | {x['rss_peak_mib']} | {LIC.get(t, '?')} |")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--extra"]:
        extra()
    else:
        main()
