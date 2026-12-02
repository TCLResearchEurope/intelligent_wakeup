# 07 — TTS shortlist per language (EN, DE, FR, ZH), CPU

Owner: `tts` (phase 2). Status: **v1, 2026-12-01 01:40**. Every number below comes from a run whose summary is under
`reports/speech/data/tts/` (`tts_runs.csv`, `load_summary.csv`, `loadprobe.jsonl`, `runs/<set>/<run>/{summary.json,
items.jsonl,rt_ml.json,mos.json}`, LLM-load logs in `load/`). Commands are in §9. No GPU was used. The NPU was not
tried for TTS: FastFlowLM has no TTS (see 04), and the ORT Vitis EP is blocked on Linux.

**Nobody listened to the audio.** An agent cannot listen, so the quality columns are only automatic proxies:
- **UTMOS22-strong** (English-trained, so read the ZH, DE and FR values as rankings only);
- **DNSMOS P.835 OVRL** (signal quality);
- **ASR round trip** (intelligibility).

A human listening pass on the picks is open issue #1.

## 1. Picks

| lang | pick (one neutral voice) | low-memory / fastest alternative | why |
|---|---|---|---|
| **EN** | **Kokoro-82M v1.0 int8-dynamic**, `af_heart` (kokoro-onnx, 4 thr) | **Piper 1.5 `en_US-joe-medium`** (CC0 retrain) | Kokoro: best round trip (WER 7.1 %) and best UTMOS (4.47). 115 MiB on disk, 259 MiB RSS for a short reply. Joe: WER 8.9 %, UTMOS 4.13, 60 MiB, 204 MiB RSS, TTFA 35 ms, cold start → first audio 0.31 s. |
| **DE** | **KittenTTS 2 nano DE** (int8 ONNX, voice Anna) | **Piper 1.5 `de_DE-thorsten-medium`** (CC0 retrain) | Kitten nano: best clean DE, WER 13.6 % (CER 9.4), UTMOS 3.94, 17 MB model, 342 MiB RSS. Thorsten: WER 17.7 % (CER 11.4), UTMOS 3.45, but TTFA 28 ms, RTF 0.012, cold 0.32 s. |
| **FR** | **KittenTTS 2 mini FR** (int8 ONNX, voice Camille) | **Piper 1.5 `fr_FR-siwis-medium`** (CC-BY 4.0 retrain) | Kitten mini: best FR on both proxies, WER 9.2 % (CER 7.0), UTMOS 4.17, but 600 MiB RSS and TTFA 0.40 s. Siwis: WER 10.9 %, UTMOS 3.43, 206 MiB, TTFA 28 ms. KittenTTS 2 nano FR (9.4 %, UTMOS 3.15, 342 MiB) and Kokoro ff_siwis int8 (11.4 %, 3.49) are close behind. |
| **ZH** | **Kokoro-82M v1.1-zh**, `zf_001` (sherpa-onnx fp32, 4 thr) **+ WeTextProcessing TN** | **MeloTTS zh_en** (sherpa VITS; MIT, data undisclosed) | Kokoro v1.1 is the only ZH candidate with a clean licence (Apache) and well-documented data. CER 14.8 %, which drops to **15.6 % on the TN set with WeText (from 26.4 %)**. 697 MiB RSS, TTFA 372 ms. Melo: CER 12.8 %, 392 MiB, TTFA 222 ms. Matcha zh-en is better and smaller (CER 11.4 %, 236 MiB, 37 ms) but its licence is unclear, see §5. |

Bundling: devops' bundle engines today cover kokoro-onnx and sherpa-offline-tts. The DE/FR picks need two **new engine
types**:
1. **`kittenml`**: the pip package `kittenml`, ONNX backend. DE/FR G2P = espeak-ng.
2. **`piper15`**: plain onnxruntime + espeak-ng phonemes + Piper 1.5 vowel-cluster merge. Reference implementation:
   `speech_eval/tts/engines2.py:Piper15Engine`, about 60 lines.

sherpa-onnx 2.0.2 cannot run the Piper 1.5 retrains (no vowel-cluster merge). The sherpa-converted Piper voices are the
old lessac-based checkpoints, see §5.

## 2. Method

- **Sets**:
  - EN/ZH: data's `tts-smoke-{en,zh}` (62 items: Seed-TTS sentences, assistant replies, TN cases, lists) and
    `tts-tn-{en,zh}` (45 / 44 TN-only).
  - DE/FR: data's `tts-smoke-{de,fr}` (50: 24 assistant replies + questions, lists, TN items) and `tts-tn-{de,fr}`
    (42 TN-only); all were written by the team and are licence-clean.
  - TN hold-out: my `speech_eval/tts/texts/tts2-tnho-{de,fr}.jsonl` (15 each), written after my rule-based TN
    (`tn.py rules`) was frozen.
  - Short-reply focus: the median item is one sentence.
- **Latency**:
  - TTFA *chunked* = synthesis time of the first sentence piece (`voice_runtime.tts.SentenceChunker`), i.e. text
    available → first audio, as in the cascade.
  - RTF = synth time / audio duration (full utterance).
  - p50 / p90 over items. CPU, 4 intra-op threads unless stated.
- **Memory**: "reply" RSS = `ru_maxrss` of a fresh process that loads the model and speaks one short reply
  (`loadprobe.py`); "set" RSS = peak RSS during the whole quality set (longer items grow ORT arenas).
- **Cold / warm load** (`loadprobe.py`, fresh process each time, median of 3, under `bench.lock`):
  - cold = model files evicted from the page cache with `posix_fadvise(DONTNEED)` (`speech_eval/tts/evict.py`,
    residency checked with `mincore`);
  - cold_all = also onnxruntime / sherpa-onnx / espeak-ng data / phonemizer evicted;
  - warm = files cached, process restarted;
  - "spawn → 1st audio" = Popen → engine ready (incl. one "warm up." synthesis) + synthesis of the first reply
    ("Sure, I've set a timer for ten minutes." and translations).
  - KittenTTS 2 and Chatterbox run in their own venvs (`extrun.py`), and their load is in-process (model load +
    warm-up, excluding interpreter start). The two numbers are comparable to about ±0.1 s.
- **Round trip**: the TTS audio is re-recognised by an ASR, using the asr team's phase-2 picks:
  - EN: Parakeet-TDT 0.6B v2 int8 (WER);
  - ZH: Paraformer-zh int8 (CER, scoring rule v3);
  - DE/FR: Parakeet-TDT 0.6B v3 int8.

  DE/FR are scored with `rescore.py`: num2words on both sides, punctuation/apostrophe/hyphen split, WER and CER
  without spaces. The CER is robust to German compounds ("vierundsiebzigtausend…" vs "74.500").

  ASR context, from human speech on different text (asr's `short-*`): Parakeet v3 WER 7.0 % DE, 7.1 % FR. EN floor on
  Seed-TTS human references: WER 1.35 %; ZH floor: CER 2.63 % (`data/asr/rt_floor.json`).
- **LLM-decoding condition**: devops' standard Flash-Next decode load (`scripts/speech/llm_load.py`, gufo CUs 0-23),
  started 10 s before the run (`speech_eval/tts/run_cond.sh llm-decode`).
- **MOS**: UTMOS22-strong + DNSMOS P.835 (`/srv/llm/envs/mos`), 2 threads pinned to 2 cores, inside the bench-lock
  hold (memory-safety rule).

## 3. Ranked tables (idle, 4 threads)

"RT err" = round-trip error on the quality set (EN WER, ZH CER, DE/FR WER (CER)). "TN err" = same on `tts-tn-<lang>`,
no TN front-end. Licence column: see §5 (FLAG = not shippable without legal OK).

### EN (tts-smoke-en / tts-tn-en)

| # | candidate | licence | disk MiB | RSS MiB reply / set | cold → 1st audio s | warm s | TTFA p50/p90 ms | RTF p50 | RT WER % | TN WER % | UTMOS | DNSMOS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Kokoro v1.0 int8-dyn** (kokoro-onnx) | Apache-2.0 | 115 | 259 / 894 | 0.71 | 0.66 | 296/483 | 0.109 | **7.1** | 32.3 | **4.47** | 3.38 |
| – | Kokoro v1.0 fp32 (same, phase-1 default) | Apache-2.0 | 337 | 500 / 923 | 1.41 | 1.33 | 338/530 | 0.120 | 7.0 | 31.5 | 4.49 | 3.39 |
| 2 | **Piper 1.5 joe-medium** | CC0 (rdh base CC0) | 60 | 204 / 444 | **0.31** | 0.30 | **35/53** | **0.012** | 8.9 | 33.5 | 4.13 | 3.39 |
| 3 | Piper cori-medium (en_GB, sherpa) | PD (LibriVox), from scratch | 78 | 206 / 543 | 0.83 | 0.79 | 47/74 | 0.017 | 11.3 | 42.2 | 4.00 | 3.38 |
| 4 | Piper kristin-medium (sherpa) | PD (LibriVox), from scratch | 78 | 211 / 590 | 0.80 | 0.79 | 48/79 | 0.016 | 18.4 | 44.9 | 4.33 | 3.27 |
| ref | Supertonic-3 int8 (sherpa) | **FLAG OpenRAIL-M** | 139 | 289 / 539 | 0.78 | 0.75 | 234/316 | 0.063 | 8.4 | 37.7 | 4.29 | 3.39 |
| ref | Piper joe-medium, sherpa tarball | **FLAG lessac base** | 77 | 203 / 641 | 0.56 | 0.55 | 41/70 | 0.017 | 8.9 | 36.5 | 4.11 | 3.30 |

### DE (tts-smoke-de / tts-tn-de / hold-out tts2-tnho-de)

| # | candidate | licence | disk MiB | RSS MiB reply / set | cold → 1st audio s | warm s | TTFA p50/p90 ms | RTF p50 | RT WER (CER) % | TN WER (CER) % | hold-out TN % | UTMOS | DNSMOS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **KittenTTS 2 nano DE** int8 (kittenml) | Apache-2.0 | 19 (model 17.4 + voices 2.1) | 328 / 342 | 0.47 (in-proc) | 0.39 | 146/169 | 0.043 | **13.6 (9.4)** | 31.5 (20.0) | – | **3.94** | 3.19 |
| 2 | **Piper 1.5 thorsten-medium** | CC0 (rdh base CC0) | 60 | 223 / 381 | **0.32** | 0.32 | **28/44** | **0.012** | 17.7 (11.4) | 37.2 (20.7) | 32.0 (21.0) | 3.45 | 3.25 |
| 3 | KittenTTS 2 mini DE (voice Lena) | Apache-2.0 | 89 (82.7 + 6.8) | 407 / 575 | 0.72 (in-proc) | 0.61 | 419/527 | 0.117 | 17.0 (11.1) | 36.3 (22.2) | – | 3.64 | 3.35 |
| 4 | Piper 1.5 kerstin-medium | CC0 data, hifi_tts_92 base (CC-BY 4.0) | 60 | 228 / 376 | 0.33 | 0.32 | 32/43 | 0.012 | 19.3 (14.3) | 40.2 (25.4) | 32.0 (20.7) | 3.60 | 3.38 |
| 5 | Coqui VITS css10 (sherpa; **no espeak**, characters) | BSD-3 / CSS10 LibriVox PD | 68 | 246 / 312 | 0.62 | 0.60 | 48/63 | 0.020 | 25.7 (23.4) | 54.0 (52.7) | 44.7 (53.7) | 3.57 | 3.05 |
| ref | Supertonic-3 int8 (no espeak) | **FLAG OpenRAIL-M** | 139 | 293 / 348 | 0.83 | 0.80 | 207/298 | 0.067 | 14.9 (10.1) | 31.8 (22.5) | 39.8 (28.1) | 3.76 | 3.32 |
| ref | Piper thorsten-medium, sherpa tarball | **FLAG lessac base** | 77 | 229 / 379 | 0.59 | 0.67 | 36/54 | 0.016 | 22.4 (14.3) | 36.0 (22.0) | 31.1 (22.8) | 3.33 | 3.15 |
| ref | same, int8 | **FLAG lessac base** | 35 | 191 / 405 | 1.26 | 1.24 | 195/288 | 0.086 | 22.6 (13.8) | 36.9 (24.8) | 35.0 (21.2) | 3.17 | 3.04 |
| ceiling | Chatterbox Multilingual 0.5B (torch CPU, 10 items) | MIT (+Perth watermark) | ~3 GB | – / **6688** | 22.9 (in-proc) | 15.3 | 14956/– | **3.68** | 34.3 (23.1) | – | – | 3.86 | 3.13 |

### FR (tts-smoke-fr / tts-tn-fr / hold-out tts2-tnho-fr)

| # | candidate | licence | disk MiB | RSS MiB reply / set | cold → 1st audio s | warm s | TTFA p50/p90 ms | RTF p50 | RT WER (CER) % | TN WER (CER) % | hold-out TN % | UTMOS | DNSMOS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **KittenTTS 2 mini FR** (voice Camille) | Apache-2.0 | 87 (82.7 + 4.2) | 403 / 600 | 0.62 (in-proc) | 0.63 | 402/511 | 0.134 | **9.2 (7.0)** | **18.0 (14.4)** | – | **4.17** | 3.33 |
| 2 | KittenTTS 2 nano FR (voice Juliette) | Apache-2.0 | 18 (17.4 + 1.6) | 328 / 342 | 0.51 (in-proc) | 0.41 | 143/169 | 0.041 | 9.4 (6.9) | 20.1 (14.6) | – | 3.15 | 3.33 |
| 3 | **Piper 1.5 siwis-medium** | CC-BY 4.0 (data + hifi_tts_92 base) | 60 | 206 / 355 | **0.33** | 0.32 | **28/44** | **0.012** | 10.9 (8.2) | 21.3 (16.3) | 23.1 (15.6) | 3.43 | 3.29 |
| 4 | Kokoro v1.0 int8 `ff_siwis` (kokoro-onnx, espeak fr-fr) | Apache-2.0 (SIWIS CC-BY) | 115 | 265 / 437 | 0.77 | 0.74 | 232/367 | 0.104 | 11.4 (7.7) | 21.1 (15.4) | 17.7 (14.7) | 3.49 | 3.29 |
| 5 | Coqui VITS css10 (no espeak) | BSD-3 / CSS10 PD | 68 | 210 / 374 | 0.60 | 0.58 | 32/50 | 0.017 | 32.4 (28.4) | 59.4 (54.9) | 60.8 (55.3) | 3.43 | 3.35 |
| ref | Supertonic-3 int8 | **FLAG OpenRAIL-M** | 139 | 288 / 376 | 0.81 | 0.76 | 208/298 | 0.065 | 14.4 (11.0) | 30.6 (24.6) | 27.7 (22.9) | 3.42 | 3.35 |
| ref | Piper siwis-medium, sherpa tarball | **FLAG lessac base** | 77 | 211 / 378 | 0.61 | 0.56 | 37/61 | 0.016 | 9.7 (7.6) | 20.8 (16.4) | 21.5 (16.1) | 3.42 | 3.24 |
| ref | Piper upmc-medium, sherpa tarball | **FLAG lessac base + CC-BY-SA** | 90 | 224 / 397 | 0.61 | 0.58 | 38/60 | 0.017 | 15.2 (10.0) | 23.1 (18.4) | 14.6 (12.5) | 3.20 | 3.15 |
| ceiling | Chatterbox Multilingual (10 items) | MIT (+watermark) | ~3 GB | – / 6697 | 19.6 (in-proc) | 14.0 | 15558/– | 3.57 | 36.3 (28.6) | – | – | 3.70 | 3.18 |

### ZH (tts-smoke-zh / tts-tn-zh)

| # | candidate | licence | disk MiB | RSS MiB reply / set | cold → 1st audio s | warm s | TTFA p50/p90 ms | RTF p50 | RT CER % | TN CER % | UTMOS* | DNSMOS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Kokoro v1.1-zh `zf_001`** (sherpa fp32, lexicon/jieba frontend) | Apache-2.0 | 407 | 697 / 880 | 1.81 | 1.67 | 372/534 | 0.132 | 14.8 | 26.4 → **15.6 with WeText** | 2.92 | 3.20 |
| 2 | **MeloTTS zh_en** (sherpa VITS) | MIT code+weights; training data undisclosed | 182 | 392 / 543 | 1.88 | 1.83 | 222/324 | 0.096 | 12.8 | 33.5 → 20.6 with WeText | 2.69 | 3.16 |
| ref | Matcha-icefall zh-en + vocos-16k | **FLAG**: Apache on ModelScope, data undisclosed, Baker-recipe lineage | 142 | 236 / 262 | 0.98 | 0.93 | 37/54 | 0.014 | **11.4** | 23.6 | 2.69 | 3.08 |
| excl | Piper chaowen-medium, sherpa tarball | **EXCLUDED**: fine-tuned from Xiao Ya (Baker, NC) | 62 | 232 / 404 | 0.69 | 0.65 | 52/70 | 0.018 | 13.7 | 28.4 | 3.31 | 3.32 |
| ceiling | Chatterbox Multilingual (tts-assistant-zh, 10 items) | MIT (+watermark) | ~3 GB | – / 6697 | 28.9 (in-proc) | 20.8 | 20801/– | 3.26 | 46.7 | – | 3.14 | – |

\*UTMOS is English-trained, so use it only to rank within ZH. The upstream Piper 1.5 chaowen retrain (hifi_tts_92 base,
CC0 data) needs g2pW pinyin and was **not** measured.

## 4. Threads (2 vs 4) and LLM decoding in the background

Top two clean candidates per language, quality set. TTFA chunked p50/p90 ms, RTF p50; "LLM tok/s" = Flash-Next median
during the TTS run (quiet reference ≈ 28.3–28.8 tok/s in devops' logs). Round-trip error moved by ≤ 1.4 pt between conditions, except Melo ZH (12.8 → 14.3 at 2 thr / 16.2 under load; VITS sampling is stochastic, n = 62).

| lang | candidate | idle 4 thr | idle 2 thr | LLM-decode 4 thr | LLM tok/s during run |
|---|---|---|---|---|---|
| EN | Kokoro int8 | 296/483, 0.109 | 405/662, 0.147 | **587/963, 0.217** | 28.14 (n=19 req) |
| EN | Piper 1.5 joe | 35/53, 0.012 | 55/83, 0.019 | 77/120, 0.027 | 28.27 (n=4) |
| DE | KittenTTS 2 nano | 146/169, 0.043 | 174/205, 0.052 | 311/362, 0.089 | 26.27 (n=62)† |
| DE | Piper 1.5 thorsten | 28/44, 0.012 | 45/69, 0.019 | 65/99, 0.027 | 28.60 (n=3) |
| FR | Kokoro int8 ff_siwis | 232/367, 0.104 | 337/528, 0.151 | 508/803, 0.229 | 28.49 (n=9) |
| FR | Piper 1.5 siwis | 28/44, 0.012 | 45/70, 0.019 | 63/103, 0.027 | 28.73 (n=2) |
| FR | KittenTTS 2 nano | 143/169, 0.041 | – | 340/386, 0.096 | 27.75 (n=13)† |
| ZH | Kokoro v1.1 | 372/534, 0.132 | 590/818, 0.207 | **843/1117, 0.295** | 28.53 (n=26) |
| ZH | Melo | 222/324, 0.096 | 375/548, 0.161 | 473/685, 0.209 | 28.58 (n=16) |

†The KittenTTS hold also ran the 8-thread round-trip ASR while the LLM decoded, so its tok/s dip is an upper bound on
the TTS cost. The Piper runs are so short (2–4 LLM requests) that their tok/s is only indicative.

Findings:
- Under LLM decode, TTFA roughly doubles for the neural-vocoder-heavy models: Kokoro EN 0.30 → 0.59 s, ZH 0.37 → 0.84 s.
  The cause is DRAM bandwidth, as in phase 1. All candidates stay far below real time (RTF ≤ 0.30).
- **4 threads stays the knee.** Going to 2 threads costs +30–60 % TTFA but halves the CPU occupancy.
  - For VITS/Piper the absolute cost is tiny: thorsten 28 → 45 ms.
  - With Piper, **2 threads is a free memory/CPU saver**.
- KittenTTS 2 at 2 threads: 146 → 174 ms.

## 5. Licences (read before shipping)

**Correction (2026-11-30 21:15, raised by devops): the sherpa-onnx Piper tarballs are the OLD checkpoints.**

| voice | MODEL_CARD of the files we ran | verdict |
|---|---|---|
| sherpa `de_DE-thorsten-medium`, `fr_FR-siwis-medium`, `fr_FR-upmc-medium`, `en_US-joe-medium` | "Finetuned from U.S. English lessac voice (medium)" | FLAG: lessac = Blizzard-2013 research licence |
| sherpa `zh_CN-chaowen-medium` | "Finetuned from Xiao Ya" | EXCLUDE: Baker, non-commercial |

My first licence note quoted the upstream HF cards (`rhasspy/piper-voices`). Those cards describe **Piper 1.5 retrains,
which are different files**:
- thorsten-medium, joe: rdh base (CC0);
- siwis-medium, kerstin-medium, chaowen: hifi_tts_92 base (CC-BY 4.0).

The picks use those retrains (`/srv/llm/models/tts/p2/piper15-*`, downloaded from HF), run by the `piper15` engine.
Legal should still confirm the base-model chain from the cards: rdh = CC0 Flemish speaker; hifi_tts_92 = Hi-Fi TTS
reader 92, CC-BY 4.0.

| model | weights | training data | status |
|---|---|---|---|
| Kokoro-82M v1.0 / v1.1-zh | Apache-2.0 | permissive per card; ff_siwis = SIWIS CC-BY 4.0; ZH from LongMaoData "permissively granted" | clean (attribution for SIWIS) |
| KittenTTS 2 nano / mini | Apache-2.0 | not disclosed | clean licence; data provenance not stated. The 1.7B "kitten-tts-2" is revenue-capped: **excluded** |
| Piper 1.5 thorsten / joe | CC0 data, rdh base CC0 | Thorsten-Voice CC0 / OHF CC0 | clean (confirm chain) |
| Piper 1.5 siwis / kerstin | CC-BY 4.0 / CC0 data, hifi_tts_92 CC-BY base | — | clean with attribution |
| Piper kristin, cori-medium (sherpa) | trained from scratch on LibriVox PD | — | clean (weaker quality) |
| Coqui css10 de/fr | BSD-3 / LibriVox PD | — | clean |
| MeloTTS zh_en | MIT | undisclosed | flag data provenance |
| Matcha zh-en (dengcunqin) | Apache on ModelScope | undisclosed mixed data on a Baker recipe | **FLAG** |
| Supertonic-3 | **OpenRAIL-M** (use restrictions must flow down) | — | **FLAG** |
| Chatterbox mtl | MIT, output watermarked (Perth) | — | clean licence; impractical on CPU |
| Excluded | Piper lessac*/ryan/hfc_female/pavoque (NC-SA), xiao_ya (Baker NC), fr tom (AGPL), vits-mms (CC-BY-NC), matcha zh-baker (NC), ZipVoice (Emilia NC), F5/XTTS (NC) | | |

**espeak-ng is GPL-3.0 → legal review.**

It is a runtime dependency (phonemizer → libespeak-ng, via `espeakng_loader`) of:
- every Piper voice;
- Kokoro EN/FR as run by kokoro-onnx;
- KittenTTS v0.8 (EN) and KittenTTS 2 DE/FR;
- piper1-gpl itself (upstream moved to GPL).

Process separation (TTS as its own service) is the usual mitigation; legal must decide.

G2P without espeak, per language:

| lang | espeak-free options measured | notes |
|---|---|---|
| ZH | **all ZH candidates** (Kokoro v1.1 lexicon + jieba, Melo, Matcha: lexicon + FST) | — |
| EN | sherpa-onnx Kokoro with `lexicon-us-en.txt` (phase-1 WER 13.1 vs 7.0 with misaki/espeak); KittenTTS 2 EN (CMUdict + BART G2P, but pulls torch); Supertonic (characters, FLAG) | `misaki` (MIT) can run Kokoro EN with espeak only as OOV fallback (not measured here) |
| DE / FR | only character-input models: Coqui css10 (much worse: DE 25.7 %, FR 32.4 % WER), Supertonic-3 (FLAG), Chatterbox (6.7 GiB, RTF 3.6) | gruut (MIT) phonemizes de/fr, but Piper/Kokoro/Kitten were trained on espeak IPA (mismatch risk, not tested) |

**There is no clean, small, good DE/FR TTS without espeak today.**

## 6. Text normalisation (TN) tricks

Same model and audio settings; only the input text is pre-normalised (`speech_eval/tts/tn.py`). Round-trip error on
the TN set:
- `nemo` = NVIDIA nemo_text_processing TN (Apache-2.0, pynini);
- `wetext` = WeTextProcessing 1.3.0 (Apache-2.0; PyPI ships zh/en/ja only);
- `rules` = my regex + num2words (LGPL-2.1) normaliser, about 150 lines. It was written while looking at my own
  `tts2-tn` set, **before data's `tts-tn-de/fr` existed**, so data's set and `tts2-tnho` are both unseen by it.

| lang | model | raw | nemo | wetext | rules | per-item cost (p50 / max) | init (grammars cached) |
|---|---|---:|---:|---:|---:|---|---|
| EN | Kokoro int8 | 32.3 | **25.1** | 28.3 | 29.0 | nemo 21 / 131 ms, wetext 8 / 44 ms* | nemo first build 22 s, wetext 42 s*; cached 0.5–1.3 s |
| EN | Piper 1.5 joe | 33.5 | **27.1** | 29.0 | 29.5 | | |
| ZH | Kokoro v1.1 | 26.4 | 20.3 | **15.6** | – | wetext 3.9 / 11 ms, nemo 4.5 / 20 ms* | wetext 4.6 s first, 0.25 s cached* |
| ZH | Melo | 33.5 | 27.2 | **20.6** | – | | |
| DE WER (CER) | KittenTTS 2 nano | 31.5 (20.0) | 28.8 (18.1) | – | **25.5 (17.1)** | **nemo 222 / 394 ms** (locked); rules 0.06 / 1.5 ms | nemo 1.7 s cached |
| DE | Piper 1.5 thorsten | 37.2 (20.7) | 36.6 (19.4) | – | **27.3 (13.9)** | | |
| DE hold-out | thorsten | 32.0 (21.0) | 29.1 (15.0) | – | **22.3 (10.3)** | | |
| DE hold-out | Kitten nano | – | 28.2 (23.1) | – | 29.1 (21.2) | | |
| FR | KittenTTS 2 nano | 20.1 (14.6) | 19.0 (13.7) | – | **14.1 (10.3)** | nemo 1.7 / 3.3 ms; rules 0.05 / 1 ms | nemo 0.3 s cached |
| FR | Piper 1.5 siwis | 21.3 (16.3) | 20.3 (14.8) | – | **16.2 (11.9)** | | |
| FR | Kokoro int8 | 21.1 (15.4) | 20.6 (15.2) | – | **17.2 (12.5)** | | |
| FR hold-out | Piper 1.5 siwis | 23.1 (15.6) | 10.8 (9.3) | – | **4.6 (5.7)** | | |
| FR hold-out | Kokoro int8 | 17.7 (14.7) | 10.8 (9.6) | – | 10.8 (9.3) | | |

\*EN/ZH TN timings came from the first (grammar-building) runs, niced and not under the lock: indicative only. The DE/FR
`tts-tn` timings were taken under the lock with cached grammars.

Recommendations:
- **ZH: WeTextProcessing**: −10.8 pt CER for Kokoro (26.4 → 15.6), about 4 ms/item.
- **EN: NeMo TN**: −7.2 pt (32.3 → 25.1), about 20 ms/item.
- **DE/FR: rule-based num2words front-end** (or a cleaned-up version of it):
  - −6 to −10 pt WER on unseen sets, < 2 ms;
  - NeMo DE is both weak (e.g. "3.250" → "drei punkt zwei fünf null", "€" left unread) and slow (0.22–0.39 s per
    item, which would add straight to TTFA);
  - NeMo FR helps a little, the rules more.
- Grammar caches (`.far`) must ship with the bundle: a cold NeMo build is 17–40 s.

Remaining TN failures seen in the hold-out:
- weekday abbreviations ("Mo.", "lun.");
- "Fr." → "Frau" vs "Freitag" ambiguity;
- "12a" house numbers;
- leading-zero decimals in FR ("1,08");
- phone numbers read as quantities in ZH (13812345678 → 一百三十八亿…) unless WeText is used;
- code-switched EN words inside ZH replies (Kokoro spells "Taylor Swift", "Low Power Mode" letter by letter; CER 63–122 %
  on those items).

## 7. Listening notes (automatic only)

I could not listen to the audio, so these notes come from UTMOS/DNSMOS and the per-item round-trip transcripts
(`runs/*/rt_ml.json`, `items.jsonl`):
- **EN Kokoro int8** is natural-sounding by proxy (UTMOS 4.47, the highest of all). Its errors are TN items only:
  - "$4.99" → "dollar 4.99";
  - "07/04/1990" → "07 slash 04 slash 1990";
  - phone numbers.
- **DE KittenTTS 2 nano / Piper 1.5 thorsten**: the round-trip errors concentrate in:
  - number strings (phone "0151 23456789" read as a quantity);
  - abbreviations ("z. B." → "z b", "usw." garbled);
  - acronyms ("ICE" → "ic").

  Plain replies are mostly error-free. Piper thorsten mispronounces some words ("Adresse" heard as "alte Esse").
- **FR**: shared errors are "42,195 km" (read digit by digit), "1 299,99 €" (read as "virgule neuf neuf") and "PSG" → "pc".
  Kitten mini has the best UTMOS of any non-EN candidate (4.17).
- **ZH Kokoro v1.1**: as above, numbers/phone strings and EN words. Melo/Matcha have lower UTMOS (2.69), which is only
  meaningful as a ranking.
- **Chatterbox** (quality ceiling): UTMOS DE 3.86 / FR 3.70 is not better than KittenTTS, and the round trip is much
  worse (34–47 %). Per item it is 15–20 s to first audio with RTF > 3 on 4 threads, 6.7 GiB RSS and 15–29 s to load. It
  is not a CPU option. EN crashed in `generate` on one item (IndexError), so no EN numbers.

## 8. Dropped / failed

- **KittenTTS v0.8** (nano fp32, mini): sherpa-onnx 2.0.2 crashes ("/bert/Expand invalid expand shape"), the same as phase 1.
- **Matcha icefall en_US-ljspeech**: produced empty audio. sherpa 2.x has no espeak and tts_bench does not feed it
  external phonemes. Not pursued, because its licence is fine but better clean EN options exist.
- **Not measured**:
  - KittenTTS 2 nano int4 (8.8 MB/lang; needs ORT ≥ 1.20). Next memory trick to try.
  - Pocket TTS DE/FR (Kyutai CC-BY; only the EN sherpa export exists, needs a reference voice; gated HF repo).
  - MeloTTS FR (torch only, no ONNX export).
  - Piper 1.5 chaowen (g2pW).
  - Piper DE/FR `mls` (multi-speaker, from scratch, CC-BY; HF only).
- The **kokoro11-int8** variant was not re-measured (phase 1: slower and worse).

## 9. Reproduce

All measurements were taken under `logs/speech-team/bench.lock` (`speech_eval/tts/run_cond.sh`). Raw wavs are in
`/srv/llm/benchmarks/speech/tts_runs/<set>/<run>/`.

```sh
# idle sweep: run + round trip (+DE/FR rescore) + MOS in the same lock hold + cold/warm load probe
LOADTHR=4 speech_eval/tts/sweep.sh idle de "tts-smoke-de tts-tn-de tts2-tnho-de" piper15-de-thorsten
speech_eval/tts/extsweep.sh idle de "tts-smoke-de tts-tn-de" kitten2-nano          # own-venv engines (kittenml, chatterbox)
# TN variants (tts-tn venv), then run them as text sets
/srv/llm/envs/tts-tn/bin/python -I speech_eval/tts/tn.py rules de /srv/llm/benchmarks/speech/tts/tts-tn-de.jsonl speech_eval/tts/texts/tn/tts-tn-de.rules.jsonl
MOS=0 LOAD=0 MODES=full speech_eval/tts/sweep.sh idle de "tts-tn-de.rules" piper15-de-thorsten
# 2 threads / LLM decoding
THR=2 LOADTHR=2 MOS=0 speech_eval/tts/sweep.sh idle de "tts-smoke-de" piper15-de-thorsten
MOS=0 speech_eval/tts/sweep.sh llm-decode de "tts-smoke-de" piper15-de-thorsten
python3 speech_eval/tts/collect.py && python3 speech_eval/tts/table.py      # CSVs + tables
```

The full queues actually run are `speech_eval/tts/queue{1..7}.sh`; queue1 died in the 18:14 OOM and was replaced by
queue2. Candidates and model paths: `speech_eval/tts/cands.py`. Envs:
- `/srv/llm/envs/tts-tn` (num2words, WeTextProcessing, nemo_text_processing);
- `/srv/llm/envs/kitten2` (kittenml);
- `/srv/llm/envs/chatterbox`;
- MOS: `/srv/llm/envs/mos`.

## 10. Open issues

1. Human listening check of the 4 picks plus the alternatives (UTMOS is English-trained; no human ears were used).
2. Legal:
   - espeak-ng GPL-3.0;
   - Piper 1.5 base-model chain (rdh, hifi_tts_92);
   - KittenTTS 2 training data not disclosed;
   - Melo/Matcha data;
   - SIWIS / hifi_tts attribution text.
3. Bundling needs the `kittenml` and `piper15` engines (devops). KittenTTS 2 EN would pull torch (BART G2P), so use it
   for DE/FR only.
4. TN: turn `tn.py rules` into a maintained per-language normaliser (weekdays, house numbers, leading-zero decimals,
   phone grouping), and ship the WeText ZH and NeMo EN `.far` caches.
5. Not done: KittenTTS 2 int4 (half the model size), DE/FR `mls` Piper voices, Kitten2/Kokoro thread sweeps beyond 2/4.
6. The DE/FR round-trip floor on *these* texts with human speech is unknown (no recordings). The Parakeet-v3 numbers
   from human speech are on other texts (7.0 / 7.1 %).
