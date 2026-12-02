# 03 — Latency & quality of speech candidates (ASR)

Owner: `asr`. **Phase 2 (2026-11-30)** first; phase-1 material (EN/ZH cascade, TTS, 2026-11-26) is kept unchanged
below under "Phase 1". Every number in the phase-2 section comes from raw data in `reports/speech/data/asr/phase2/`
(`p2_asr_runs.csv` + `runs/<set>/<run>/{summary.json,hyp.jsonl}`, `load.jsonl`, `longform.jsonl` +
`longform/<run>/`) produced by the commands in §P2.7; LLM-load tok/s in `reports/speech/data/asr/load/*-p2-group.json`.
Numbers marked *(mlq)* are from `04-quantization.md` v2 and its raw data.

## P2.1 Headline — ranked picks per language (CPU, no GPU)

Scenario (a) = push-to-talk commands / short turns: latency = PTT release → final text = decode time of the whole
utterance. Scenario (b) = dictation (minutes, punctuation + casing). Device CPU, 4 threads unless noted, LLM idle
unless noted. WER/CER on data's licence-clean sets: `short-<lang>` (300 utts, 150 FLEURS + 150 Common Voice) and
`cmd-<lang>` (200 Common Voice sentences ≤ 6 s — **a proxy, not real assistant commands**).

| lang | scenario | **recommended** | low-memory alternative | NPU alternative |
|---|---|---|---|---|
| EN | commands | **Parakeet-TDT-0.6B v3, mlq int8 re-quant** (`i8pw-optext`: WER short 4.62 / cmd 8.20, PTT p50 106 ms cmd · 173 ms short, peak RSS 0.77–0.86 GiB, cold→first text 0.96 s); same model serves DE/FR. Parakeet v2 int8 (EN-only) equal: 4.84 / 9.53 | Canary-180M-flash int8 (5.74 / 9.08, 130–229 ms, 0.48–0.61 GiB, cold→text 0.85 s) | FastFlowLM Whisper-v3-turbo: cmd-en 10.86 *(mlq)* — **not recommended while memory is priority #1** (≈2.3 GiB unevictable, ~4 s cold reload *(mlq)*) |
| EN | dictation | **Parakeet v3 `i8mm`** (long-en WER 1.63 / PC-WER 6.44, 0.11 s after release, RTF 0.011) or v2 int8 (1.56 / 6.02, 0.22 s) — VAD chunks (sil 1.0 s, max 20 s), partials per chunk | Canary-180M (1.50 / 7.55, 0.40 s, 0.85 GiB) | as above |
| DE | commands | **Parakeet v3 `i8pw-optext`** (short 5.31 / cmd 3.82, PTT p50 117 ms cmd · 180 ms short, 0.76–0.93 GiB; mlq measured the same 5.31) — or `i8mm` (5.15 / 3.68, 66 ms, +0.25 GiB) | **stt_de_fastconformer_hybrid_large_pc int8** (6.96 / 4.33, **45–66 ms**, 0.35–0.50 GiB, cold→text 0.64 s, CC-BY-4.0) | NPU Whisper-turbo short-de 5.46 / cmd-de 7.64 *(mlq)* — not recommended (memory) |
| DE | dictation | **Parakeet v3** (`i8pw` long-de 8.53 / PC 11.97; `i8mm` 8.65 / 12.22, 0.085 s after release) | stt_de_fastconformer (9.96 / 13.11, 0.056 s, 0.56 GiB) | – |
| FR | commands | **Parakeet v3 `i8pw-optext`** (short 5.86 / cmd 6.16, PTT p50 117 · 178 ms, 0.77–0.92 GiB) or `i8mm` (5.90 / 6.43, 64 ms) | Canary-180M-flash (8.79 / 8.07, 140 ms, 0.48–0.64 GiB) | NPU Whisper-turbo short-fr 7.40 *(mlq)* — not recommended |
| FR | dictation | **Parakeet v3** (`i8mm` long-fr 7.19 / PC 10.57, 0.20 s) | Canary-180M (8.55 / 12.47, 0.75 s) | – |
| ZH | commands | **Fun-ASR-Nano int8** (short CER 4.26 / cmd 8.64, PTT p50 254 ms cmd @ 4 thr · 462 ms short @ 8 thr, 1.6–1.8 GiB, cold→first text 2.96 s; Apache-2.0 per HF tag) ≈ **Qwen3-ASR-0.6B int8** (4.58 / 9.08, 345 / 598 ms, 1.7–2.6 GiB, cold→first text 2.45 s, Apache-2.0) | SenseVoice-Small int8 2024-07-17 (6.06 / 11.18, **48 ms**, 0.38–0.43 GiB, cold→first text 0.63 s) — **licence flagged (FunASR model licence)**; licence-clean low-memory option: none good (Zipformer zh-en 9.97 / 17.44, Apache) | – (r2t2 NPU excluded: revenue-capped licence) |
| ZH | dictation | **Fun-ASR-Nano** (long-zh CER 4.55 / PC-CER 6.45, 0.46 s after release) | SenseVoice (5.85 / 12.62 with ITN off → no punctuation; flagged) | – |

How to read "short WER": FLEURS + CV mixed; CV is in-domain for the NeMo models (Common Voice train), so FLEURS
alone is the fairer cross-model column (see tables). The bundles devops builds should use the variants above:
Parakeet v3 **must not** use the sherpa-onnx int8 release (int8 depthwise convs cost 1.5–2 WER points, see P2.4).

**Key findings**
1. **One model covers EN/DE/FR:** Parakeet-TDT-0.6B v3 re-quantised by mlq beats every other CPU candidate in all three
   languages and is as good as the EN-only v2. 0.65 GB on disk (`i8pw-optext`), < 1 GiB RSS, ~1 s cold to first text.
2. **The sherpa-onnx int8 release of Parakeet v3 is lossy** (my runs: short-de 7.02 vs 5.15 `i8mm`; short-fr 7.12 vs
   5.90; short-en 5.96 vs 4.60). Rows labelled `pk3` below are that release and are kept only as a warning.
3. **Small NeMo FastConformer hybrids (115 M) are the low-memory/low-latency end**: 45–70 ms after PTT release on 4
   threads, 0.35–0.5 GiB, 0.6 s cold to first text, PnC output. The DE one is CC-BY-4.0; the en-de-es-fr "blend" one
   is under the NGC Terms of Use (flagged).
4. **Whisper on CPU is not competitive** here (sherpa int8, 8 threads): turbo short-en 5.07 / cmd-en 11.6 at 491–571 ms
   p50 and 1.6 GiB; small short-en 7.31, whisper-base short-de 23.3. Qwen3-ASR-0.6B without a language hint is weak in
   DE/FR (12.0 / 13.6) — it is a ZH/EN model in practice.
5. **ZH has no fast licence-clean model**: the two accurate Apache models are LLM-decoder models (0.25–0.6 s per turn,
   1.7–2.6 GiB). SenseVoice/Paraformer are 10× faster and 4× smaller but carry the FunASR model licence.
6. **Dictation chunking**: Silero-VAD chunks with **min_silence 1.0 s, max 20 s** gave the lowest WER and PC-WER in both
   EN and DE; min_silence 0.3 s cuts mid-phrase (DE PC-WER 17.5 vs 12.4: spurious full stops at every cut); hard 20 s
   windows are worst (EN WER 12.2 vs 1.3). Latency after release stays 0.06–0.22 s for Parakeet because only the last
   chunk is left; partial results arrive one chunk behind speech (partial lag p50 0.35–1.1 s).
7. **LLM decoding in the background roughly doubles ASR decode time** (power sharing, see 05/architecture): e.g.
   Parakeet v3 `i8mm` cmd-de p50 66 → 126 ms, FastConformer-DE 45 → 79 ms, Fun-ASR-Nano 245 → 375 ms; the LLM
   (Flash-Next, devops' standard decode load) kept 27.6–28.6 tok/s during the 4-thread ASR runs and 26.0 tok/s
   during the 8-thread ZH runs (alone: 28.8 tok/s, devops).
8. **Reload after a kill**: cold (model files evicted with `posix_fadvise(DONTNEED)`) is only +0.05–0.35 s over warm on
   this NVMe; what dominates is ORT session build. Fresh process → first transcript, cold: FastConformer/SenseVoice/
   Moonshine 0.56–0.65 s, Canary-180M 0.85 s, Parakeet v3 `i8pw-optext` 0.96 s (`i8mm` 1.28 s, v2 int8 1.40 s), but the
   ZH LLM-decoder models 2.5–3.0 s (Qwen3-ASR 2.45 s, Fun-ASR-Nano 2.96 s) — for ZH "kill and reload" costs ~2.5 s
   unless the BU accepts SenseVoice (0.63 s, flagged licence). Kroko zipformer 1.26 s despite 68 MB.

## P2.3 Per-language tables (raw: `reports/speech/data/asr/phase2/`)
Ranked by short-set WER/CER. `pk3` = lossy sherpa int8 release of Parakeet v3 (see P2.4). Dictation rows tagged `chunk` are the chunking study (4 recordings, Parakeet v3 `i8mm`), `dict` the candidate runs (VAD sil 1.0 / max 20).
Columns: cmd = `cmd-<lang>` (CV proxy); short = `short-<lang>`; PC-WER = casing+punctuation-aware; cold/warm → first text = fresh process until first transcript of a 4.5 s clip.

#### EN — push-to-talk (idle, CPU, segment = whole utterance at PTT release)

| # | model | licence | thr | cmd WER | short WER (FLEURS / CV) | short PC-WER | PTT latency p50/p90 ms (cmd · short) | RTF | peak RSS MiB | disk MiB | cold → first text s | warm → first text s |
|---|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| 1 | pk3-i8mm | CC-BY-4.0 | 4 | 7.98 | 4.6 (3.87 / 6.39) | 9.94 | 61/76 · 90/149 | 0.0126 | 1131.7 | 856.3 | 1.28 | 0.997 |
| 2 | pk3-i8pw | CC-BY-4.0 | 4 | 8.2 | 4.62 (3.84 / 6.53) | 9.87 | 106/137 · 173/293 | 0.0241 | 857.0 | 651.9 | 0.963 | 0.79 |
| 3 | pk2 | CC-BY-4.0 | 4 | 9.53 | 4.84 (4.21 / 6.39) | 10.04 | 105/133 · 162/272 | 0.0227 | 1237.4 | 630.7 | 1.395 | 1.209 |
| 4 | whisper-turbo | MIT | 8 | 11.6 | 5.07 (3.84 / 8.1) | 11.34 | 491/596 · 772/1381 | 0.1102 | 2119.2 | 988.6 | 2.086 | 1.846 |
| 5 | qwen3asr | Apache-2.0 | 8 | 13.0 | 5.68 (4.36 / 8.95) | 12.68 | 373/442 · 597/1113 | 0.0864 | 2444.5 | 941.3 | 2.454 | 2.187 |
| 6 | canary180 | CC-BY-4.0 | 4 | 9.08 | 5.74 (5.02 / 7.53) | 12.41 | 130/169 · 229/502 | 0.0354 | 608.3 | 197.6 | 0.845 | 0.785 |
| 7 | pk3 | CC-BY-4.0 | 4 | 12.85 | 5.96 (4.87 / 8.66) | 12.11 | 107/136 · 166/273 | 0.0231 | 1245.8 | 639.5 | 1.402 | 1.225 |
| 8 | fc-multi | NGC ToU (flag) | 4 | 10.86 | 6.8 (5.79 / 9.3) | 14.03 | 43/57 · 63/109 | 0.0088 | 503.2 | 132.1 | 0.648 | 0.605 |
| 9 | whisper-small | MIT | 8 | 15.51 | 7.31 (5.42 / 12.0) | 12.85 | 394/539 · 773/1574 | 0.1137 | 1235.8 | 358.1 | 1.764 | 1.671 |
| 10 | sensevoice | FunASR licence (flag) | 4 | 12.63 | 8.05 (6.88 / 10.94) | 28.58 | 49/62 · 75/124 | 0.0104 | 421.5 | 228.5 | 0.628 | 0.574 |
| 11 | kroko-en | CC-BY-SA (flag) | 4 | 18.17 | 11.5 (9.98 / 15.27) | 21.8 | 47/67 · 87/175 | 0.0131 | 205.5 | – | – | – |
| 12 | moonshine-en | MIT | 4 | 19.65 | 12.79 (11.81 / 15.2) | 18.12 | 41/54 · 76/163 | 0.0115 | 370.5 | 134.8 | 0.563 | 0.518 |
| 13 | cohere | Apache-2.0 | 8 | 7.16 | – (– / –) | – | 250/323 · –/– | – | – | – | – | – |

#### EN — dictation (long-en, idle, CPU)

| model | strategy | recs / min | WER/CER | PC-WER/CER | latency after release p50/p90 s | partial lag p50 s | RTF | peak RSS MiB | run tag · cond |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| pk3-i8mm | vad sil1.0/max20 | 4 / 14.0 | 1.32 | 6.34 | 0.098/0.116 | 1.075 | 0.0109 | 1212.4 | chunk |
| pk3-i8mm | vad sil0.6/max30 | 4 / 14.0 | 2.05 | 7.06 | 0.061/0.084 | 0.668 | 0.0117 | 1177.4 | chunk |
| pk3-i8mm | vad sil0.6/max20 | 4 / 14.0 | 2.05 | 7.1 | 0.057/0.095 | 0.666 | 0.0118 | 1175.2 | chunk |
| pk3-i8mm | fixed:30 | 4 / 14.0 | 2.39 | 7.86 | 0.079/0.154 | 0.359 | 0.012 | 1273.2 | chunk |
| pk3-i8mm | vad sil0.3/max20 | 4 / 14.0 | 2.48 | 8.02 | 0.063/0.084 | 0.356 | 0.0122 | 1145.8 | chunk |
| pk3-i8mm | fixed:20 | 4 / 14.0 | 12.17 | 17.56 | 0.129/0.208 | 0.249 | 0.0124 | 1257.7 | chunk |
| pk2 | vad sil1.0/max20 | 6 / 19.3 | 1.56 | 6.02 | 0.217/0.363 | 1.136 | 0.0202 | 1373.1 | dict |
| pk3-i8pw | vad sil1.0/max20 | 6 / 19.3 | 1.66 | 6.39 | 0.225/0.377 | 1.138 | 0.0211 | 965.4 | dict |
| pk3-i8mm | vad sil1.0/max20 | 6 / 19.3 | 1.63 | 6.44 | 0.114/0.195 | 1.077 | 0.011 | 1218.5 | dict |
| canary180 | vad sil1.0/max20 | 6 / 19.3 | 1.5 | 7.55 | 0.401/0.801 | 1.264 | 0.0429 | 850.7 | dict |

#### DE — push-to-talk (idle, CPU, segment = whole utterance at PTT release)

| # | model | licence | thr | cmd WER | short WER (FLEURS / CV) | short PC-WER | PTT latency p50/p90 ms (cmd · short) | RTF | peak RSS MiB | disk MiB | cold → first text s | warm → first text s |
|---|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| 1 | pk3-i8mm | CC-BY-4.0 | 4 | 3.68 | 5.15 (5.46 / 4.43) | 6.85 | 66/78 · 102/178 | 0.0128 | 1229.4 | 856.3 | 1.28 | 0.997 |
| 2 | pk3-i8pw | CC-BY-4.0 | 4 | 3.82 | 5.31 (5.62 / 4.58) | 6.93 | 117/139 · 180/356 | 0.0237 | 926.0 | 651.9 | 0.963 | 0.79 |
| 3 | fc-de-pc | CC-BY-4.0 | 4 | 4.33 | 6.96 (8.19 / 4.06) | 9.46 | 45/57 · 66/121 | 0.0085 | 499.0 | 130.2 | 0.642 | 0.609 |
| 4 | pk3 | CC-BY-4.0 | 4 | 7.28 | 7.02 (7.0 / 7.08) | 8.8 | 119/144 · 190/334 | 0.0238 | 1299.4 | 639.5 | 1.402 | 1.225 |
| 5 | whisper-turbo | MIT | 8 | 8.72 | 7.02 (6.69 / 7.82) | 11.07 | 571/703 · 941/1818 | 0.1227 | 2299.1 | 988.6 | 2.086 | 1.846 |
| 6 | canary180 | CC-BY-4.0 | 4 | 5.05 | 7.38 (8.32 / 5.17) | 10.21 | 139/178 · 289/643 | 0.0404 | 627.0 | 197.6 | 0.845 | 0.785 |
| 7 | fc-multi | NGC ToU (flag) | 4 | 5.19 | 7.93 (8.79 / 5.9) | 10.58 | 47/61 · 74/125 | 0.0092 | 505.6 | 132.1 | 0.648 | 0.605 |
| 8 | kroko-de | CC-BY-SA (flag) | 4 | 5.55 | 8.41 (9.2 / 6.57) | 11.86 | 57/66 · 96/187 | 0.0123 | 204.0 | 67.8 | 1.258 | 1.223 |
| 9 | whisper-small | MIT | 8 | 12.69 | 10.24 (9.2 / 12.69) | 12.27 | 551/761 · 1035/2243 | 0.1406 | 1352.4 | 358.1 | 1.764 | 1.671 |
| 10 | qwen3asr | Apache-2.0 | 8 | 11.54 | 12.0 (11.61 / 12.92) | 13.77 | 477/596 · 778/1507 | 0.1015 | 2665.1 | 941.3 | 2.454 | 2.187 |
| 11 | omni300 | Apache-2.0 | 4 | 16.73 | 17.82 (17.14 / 19.41) | 49.77 | 158/199 · 270/636 | 0.0377 | 1011.0 | – | – | – |
| 12 | whisper-base | MIT | 4 | 27.33 | 23.28 (22.07 / 26.13) | 25.71 | 174/230 · 326/699 | 0.0436 | 789.2 | 153.2 | 0.708 | 0.662 |
| 13 | cohere | Apache-2.0 | 8 | 3.53 | – (– / –) | – | 320/399 · –/– | – | – | – | – | – |

#### DE — dictation (long-de, idle, CPU)

| model | strategy | recs / min | WER/CER | PC-WER/CER | latency after release p50/p90 s | partial lag p50 s | RTF | peak RSS MiB | run tag · cond |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| pk3-i8mm | fixed:30 | 4 / 9.1 | 10.11 | 11.73 | 0.128/0.185 | 0.364 | 0.0123 | 1249.3 | chunk |
| pk3-i8mm | vad sil0.6/max30 | 4 / 9.1 | 10.11 | 12.11 | 0.134/0.199 | 0.688 | 0.0112 | 1223.8 | chunk |
| pk3-i8mm | vad sil1.0/max20 | 4 / 9.1 | 9.68 | 12.42 | 0.106/0.204 | 0.344 | 0.0115 | 1249.9 | chunk |
| pk3-i8mm | vad sil0.6/max20 | 4 / 9.1 | 10.11 | 12.5 | 0.167/0.193 | 0.658 | 0.0111 | 1188.7 | chunk |
| pk3-i8mm | fixed:20 | 4 / 9.1 | 13.66 | 15.9 | 0.075/0.154 | 0.255 | 0.0128 | 1229.8 | chunk |
| pk3-i8mm | vad sil0.3/max20 | 4 / 9.1 | 12.1 | 17.52 | 0.07/0.108 | 0.365 | 0.0131 | 1119.7 | chunk |
| pk3-i8pw | vad sil1.0/max20 | 6 / 20.8 | 8.53 | 11.97 | 0.162/0.339 | 0.579 | 0.0225 | 1018.6 | dict |
| pk3-i8mm | vad sil1.0/max20 | 6 / 20.8 | 8.65 | 12.22 | 0.085/0.19 | 0.351 | 0.0118 | 1283.0 | dict |
| pk3-i8mm | vad sil1.0/max20 | 6 / 20.8 | 8.65 | 12.22 | 0.169/0.436 | 0.644 | 0.0253 | 1280.7 | dict · llm-decode |
| fc-de-pc | vad sil1.0/max20 | 6 / 20.8 | 9.96 | 13.11 | 0.056/0.116 | 0.26 | 0.0075 | 561.6 | dict |
| canary180 | vad sil1.0/max20 | 6 / 20.8 | 10.2 | 15.85 | 0.224/0.647 | 1.082 | 0.0453 | 855.5 | dict |

#### FR — push-to-talk (idle, CPU, segment = whole utterance at PTT release)

| # | model | licence | thr | cmd WER | short WER (FLEURS / CV) | short PC-WER | PTT latency p50/p90 ms (cmd · short) | RTF | peak RSS MiB | disk MiB | cold → first text s | warm → first text s |
|---|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| 1 | pk3-i8pw | CC-BY-4.0 | 4 | 6.16 | 5.86 (5.18 / 7.54) | 8.3 | 117/138 · 178/303 | 0.0241 | 915.3 | 651.9 | 0.963 | 0.79 |
| 2 | pk3-i8mm | CC-BY-4.0 | 4 | 6.43 | 5.9 (5.18 / 7.67) | 8.39 | 64/77 · 95/157 | 0.0129 | 1216.0 | 856.3 | 1.28 | 0.997 |
| 3 | pk3 | CC-BY-4.0 | 4 | 8.79 | 7.12 (6.56 / 8.5) | 10.14 | 119/142 · 181/281 | 0.0238 | 1287.2 | 639.5 | 1.402 | 1.225 |
| 4 | canary180 | CC-BY-4.0 | 4 | 8.07 | 8.79 (8.73 / 8.95) | 12.32 | 140/176 · 264/592 | 0.0406 | 635.1 | 197.6 | 0.845 | 0.785 |
| 5 | fc-multi | NGC ToU (flag) | 4 | 7.48 | 9.65 (10.48 / 7.6) | 12.41 | 48/59 · 68/107 | 0.009 | 496.5 | 132.1 | 0.648 | 0.605 |
| 6 | kroko-fr | CC-BY-SA (flag) | 4 | 10.43 | 11.69 (11.27 / 12.72) | 16.87 | 65/85 · 121/221 | 0.0165 | 205.7 | – | – | – |
| 7 | qwen3asr | Apache-2.0 | 8 | 16.26 | 13.6 (12.99 / 15.08) | 16.0 | 461/575 · 727/1454 | 0.1073 | 2474.3 | 941.3 | 2.454 | 2.187 |
| 8 | zf-fr | Apache-2.0 | 4 | 11.15 | 13.88 (14.54 / 12.27) | 100.16 | 122/155 · 182/312 | 0.025 | 230.7 | 404.3 | 0.695 | 0.642 |
| 9 | omni300 | Apache-2.0 | 4 | 24.07 | 23.32 (23.06 / 23.96) | 38.14 | 156/194 · 259/497 | 0.0369 | 979.8 | – | – | – |
| 10 | whisper-base | MIT | 4 | 34.75 | 32.78 (30.61 / 38.08) | 35.61 | 170/228 · 322/716 | 0.047 | 653.8 | 153.2 | 0.708 | 0.662 |
| 11 | cohere | Apache-2.0 | 8 | 5.38 | – (– / –) | – | 310/394 · –/– | – | – | – | – | – |

#### FR — dictation (long-fr, idle, CPU)

| model | strategy | recs / min | WER/CER | PC-WER/CER | latency after release p50/p90 s | partial lag p50 s | RTF | peak RSS MiB | run tag · cond |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| pk3-i8mm | vad sil1.0/max20 | 6 / 16.1 | 7.19 | 10.57 | 0.201/0.233 | 0.347 | 0.0117 | 1261.1 | dict |
| pk3-i8pw | vad sil1.0/max20 | 6 / 16.1 | 7.19 | 10.72 | 0.342/0.444 | 0.571 | 0.0225 | 991.8 | dict |
| canary180 | vad sil1.0/max20 | 6 / 16.1 | 8.55 | 12.47 | 0.747/1.101 | 1.212 | 0.0534 | 841.4 | dict |

#### ZH — push-to-talk (idle, CPU, segment = whole utterance at PTT release)

| # | model | licence | thr | cmd WER | short WER (FLEURS / CV) | short PC-WER | PTT latency p50/p90 ms (cmd · short) | RTF | peak RSS MiB | disk MiB | cold → first text s | warm → first text s |
|---|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| 1 | funasr-nano | Apache-2.0 (HF tag) | 8 | 8.64 | 4.26 (3.59 / 5.82) | 5.91 | 254/364 · 462/863 | 0.0623 | 1760.0 | 963.3 | 2.956 | 2.631 |
| 2 | qwen3asr | Apache-2.0 | 8 | 9.08 | 4.58 (3.55 / 7.0) | 5.98 | 345/446 · 598/1075 | 0.0793 | 2613.8 | 941.3 | 2.454 | 2.187 |
| 3 | firered2 | Apache-2.0 | 4 | 3.77 | 4.77 (5.18 / 3.82) | 11.69 | 555/758 · 1132/2583 | 0.1643 | 1971.7 | 1177.5 | 2.641 | 2.332 |
| 4 | sensevoice | FunASR licence (flag) | 4 | 11.18 | 6.06 (4.62 / 9.46) | 12.88 | 48/61 · 77/145 | 0.0102 | 431.8 | 228.5 | 0.628 | 0.574 |
| 5 | paraformer | FunASR licence (flag) | 4 | 12.24 | 7.47 (6.18 / 10.5) | 14.18 | 38/47 · 60/107 | 0.0078 | 382.7 | 227.5 | 1.163 | 1.097 |
| 6 | zf-zh-en | Apache-2.0 | 4 | 17.44 | 9.97 (7.77 / 15.14) | 16.52 | 114/147 · 196/386 | 0.0272 | 322.5 | 529.6 | 0.831 | 0.749 |
| 7 | cohere | Apache-2.0 | 8 | 10.74 | – (– / –) | – | 283/402 · –/– | – | – | – | – | – |

#### ZH — dictation (long-zh, idle, CPU)

| model | strategy | recs / min | WER/CER | PC-WER/CER | latency after release p50/p90 s | partial lag p50 s | RTF | peak RSS MiB | run tag · cond |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| funasr-nano | vad sil1.0/max20 | 4 / 19.2 | 4.55 | 6.45 | 0.461/0.817 | 1.599 | 0.0645 | 1771.7 | dict |
| qwen3asr | vad sil1.0/max20 | 4 / 19.2 | 5.42 | 7.05 | 0.595/0.983 | 1.726 | 0.0756 | 2870.9 | dict |
| sensevoice | vad sil1.0/max20 | 4 / 19.2 | 5.85 | 12.62 | 0.048/0.097 | 1.067 | 0.0076 | 517.5 | dict |

## P2.4 Parakeet v3: which int8 file
| variant (encoder) | source | short-en | short-de | short-fr | PTT p50 cmd-de ms | peak RSS MiB (short) | files MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| sherpa-onnx int8 release (`pk3`) | k2-fsa | 5.96 | 7.02 | 7.12 | 119 | 1287–1299 | 640 |
| mlq `i8mm` (MatMul-only int8) | `/srv/llm/models/mlq-p2/parakeet-v3-i8mm` | **4.60** | **5.15** | 5.90 | **66** | 1132–1229 | 856 |
| mlq `i8pw-optext` (int8 except depthwise/pre-encode; ORT-optimised external data) | `/srv/llm/models/mlq-p2/parakeet-v3-i8pw-optext` | 4.62 | 5.31 | **5.86** | 117 | **857–926** | 652 |
All three on the same harness/scoring (4 threads, idle). mlq's root cause and conversion recipe: `04-quantization.md` v2.
Choice: `i8pw-optext` when memory rules (−0.3 GiB), `i8mm` when latency/RTF rules (≈1.8× faster decode); accuracy
is the same within noise. The release file must not ship.

## P2.5 Threads, LLM load (cmd sets = PTT commands) and cold/warm reload
4 threads is the knee: 2 → 4 threads cuts latency ~30 %, 4 → 8 only another 0–25 % at 2.5–3× the CPU; the LLM-decoder
ZH models (Fun-ASR-Nano, Qwen3-ASR) do not get faster beyond 4 threads at all. Under the LLM decode load every model's
decode time roughly doubles (CPU and iGPU share the ~85 W package budget); the LLM kept 27.6–28.6 tok/s with the
4-thread ASR runs and 26.0 tok/s with 8-thread ZH runs (`reports/speech/data/asr/load/20261130-*-p2-group.json`).
Cohere Transcribe (2B, Apache-2.0) is the most accurate model on cmd-de/fr/en (3.53 / 5.38 / 7.16) but needs 3.4 GiB
RSS and 250–320 ms at 8 threads; it was run on the cmd sets only (memory priority → reference, not a pick).

| set | model | thr | cond | WER/CER | PTT p50/p90 ms | RTF | CPU % | peak RSS MiB |
|---|---|---:|---|---:|---|---:|---:|---:|
| cmd-de | cohere | 8 | idle | 3.53 | 320/399 | 0.0697 | 900 | 3411.8 |
| cmd-de | fc-de-pc | 2 | idle | 4.33 | 51/61 | 0.0112 | 289 | 346.5 |
| cmd-de | fc-de-pc | 4 | idle | 4.33 | 45/57 | 0.0102 | 708 | 346.4 |
| cmd-de | fc-de-pc | 8 | idle | 4.33 | 44/56 | 0.01 | 1845 | 353.1 |
| cmd-de | fc-de-pc | 4 | llm-decode | 4.33 | 79/114 | 0.0181 | 753 | 346.3 |
| cmd-de | pk3 | 2 | idle | 7.28 | 163/196 | 0.0357 | 229 | 971.8 |
| cmd-de | pk3 | 4 | idle | 7.28 | 119/144 | 0.0262 | 526 | 970.9 |
| cmd-de | pk3 | 8 | idle | 7.28 | 95/113 | 0.0209 | 1422 | 976.4 |
| cmd-de | pk3 | 4 | llm-decode | 7.28 | 273/341 | 0.0606 | 515 | 969.9 |
| cmd-de | pk3-i8mm | 2 | idle | 3.68 | 95/114 | 0.021 | 248 | 1076.2 |
| cmd-de | pk3-i8mm | 4 | idle | 3.68 | 66/78 | 0.0147 | 634 | 1076.6 |
| cmd-de | pk3-i8mm | 8 | idle | 3.68 | 51/59 | 0.0114 | 1752 | 1081.2 |
| cmd-de | pk3-i8mm | 4 | llm-decode | 3.68 | 126/162 | 0.0282 | 619 | 1076.6 |
| cmd-de | pk3-i8pw | 4 | idle | 3.82 | 117/139 | 0.0256 | 541 | 764.2 |
| cmd-de | pk3-i8pw | 4 | llm-decode | 3.82 | 251/311 | 0.0553 | 519 | 764.2 |
| cmd-de | qwen3asr | 8 | idle | 11.54 | 477/596 | 0.1045 | 868 | 1677.5 |
| cmd-de | whisper-small | 8 | idle | 12.69 | 551/761 | 0.1226 | 817 | 1025.6 |
| cmd-de | whisper-turbo | 8 | idle | 8.72 | 571/703 | 0.1262 | 826 | 1620.1 |
| cmd-en | canary180 | 2 | idle | 9.08 | 166/222 | 0.0396 | 221 | 484.7 |
| cmd-en | canary180 | 4 | idle | 9.08 | 130/169 | 0.031 | 484 | 484.1 |
| cmd-en | canary180 | 8 | idle | 9.08 | 143/190 | 0.0343 | 1048 | 481.4 |
| cmd-en | canary180 | 4 | llm-decode | 9.08 | 258/344 | 0.062 | 484 | 487.1 |
| cmd-en | cohere | 8 | idle | 7.16 | 250/323 | 0.0601 | 923 | 3430.3 |
| cmd-en | pk2 | 2 | idle | 9.53 | 154/198 | 0.0366 | 229 | 967.4 |
| cmd-en | pk2 | 4 | idle | 9.53 | 105/133 | 0.0251 | 523 | 959.7 |
| cmd-en | pk2 | 8 | idle | 9.53 | 90/111 | 0.0216 | 1424 | 965.3 |
| cmd-en | pk2 | 4 | llm-decode | 9.53 | 232/297 | 0.0542 | 529 | 959.8 |
| cmd-en | pk3-i8pw | 4 | idle | 8.2 | 106/137 | 0.0255 | 548 | 772.0 |
| cmd-en | pk3-i8pw | 4 | llm-decode | 8.2 | 232/296 | 0.0547 | 528 | 771.3 |
| cmd-en | qwen3asr | 8 | idle | 13.0 | 373/442 | 0.0886 | 907 | 1719.8 |
| cmd-en | whisper-small | 8 | idle | 15.51 | 394/539 | 0.096 | 832 | 972.0 |
| cmd-en | whisper-turbo | 8 | idle | 11.6 | 491/596 | 0.1185 | 830 | 1649.6 |
| cmd-fr | canary180 | 2 | idle | 8.07 | 172/223 | 0.0395 | 220 | 481.8 |
| cmd-fr | canary180 | 4 | idle | 8.07 | 140/176 | 0.0318 | 374 | 480.2 |
| cmd-fr | canary180 | 8 | idle | 8.07 | 142/177 | 0.0317 | 1038 | 480.2 |
| cmd-fr | canary180 | 4 | llm-decode | 8.07 | 284/371 | 0.0641 | 476 | 484.5 |
| cmd-fr | cohere | 8 | idle | 5.38 | 310/394 | 0.0699 | 902 | 3425.6 |
| cmd-fr | pk3 | 2 | idle | 8.79 | 161/194 | 0.036 | 229 | 971.5 |
| cmd-fr | pk3 | 4 | idle | 8.79 | 119/142 | 0.0269 | 530 | 975.9 |
| cmd-fr | pk3 | 8 | idle | 8.79 | 92/109 | 0.0207 | 1546 | 971.2 |
| cmd-fr | pk3 | 4 | llm-decode | 8.79 | 260/323 | 0.0589 | 516 | 969.8 |
| cmd-fr | pk3-i8mm | 2 | idle | 6.43 | 94/114 | 0.0213 | 248 | 1066.4 |
| cmd-fr | pk3-i8mm | 4 | idle | 6.43 | 64/77 | 0.0147 | 635 | 1058.8 |
| cmd-fr | pk3-i8mm | 8 | idle | 6.43 | 54/74 | 0.0128 | 1734 | 1079.1 |
| cmd-fr | pk3-i8mm | 4 | llm-decode | 6.43 | 122/150 | 0.0278 | 623 | 1058.8 |
| cmd-fr | qwen3asr | 8 | idle | 16.26 | 461/575 | 0.1021 | 868 | 1715.0 |
| cmd-zh | cohere | 8 | idle | 10.74 | 283/402 | 0.0705 | 906 | 3440.2 |
| cmd-zh | funasr-nano | 4 | idle | 8.64 | 254/364 | 0.0614 | 438 | 1636.9 |
| cmd-zh | funasr-nano | 8 | idle | 8.64 | 245/353 | 0.0597 | 923 | 1688.0 |
| cmd-zh | funasr-nano | 8 | llm-decode | 8.64 | 375/583 | 0.0945 | 878 | 1763.4 |
| cmd-zh | qwen3asr | 4 | idle | 9.08 | 345/446 | 0.0829 | 433 | 1701.8 |
| cmd-zh | qwen3asr | 8 | idle | 9.08 | 350/475 | 0.085 | 915 | 1710.3 |
| cmd-zh | qwen3asr | 8 | llm-decode | 9.08 | 500/675 | 0.1199 | 880 | 1718.0 |
| cmd-zh | sensevoice | 2 | idle | 11.18 | 75/95 | 0.0177 | 201 | 377.4 |
| cmd-zh | sensevoice | 4 | idle | 11.18 | 48/61 | 0.0115 | 397 | 378.5 |
| cmd-zh | sensevoice | 8 | idle | 11.18 | 38/46 | 0.0092 | 801 | 376.9 |
| cmd-zh | sensevoice | 4 | llm-decode | 11.18 | 104/136 | 0.0252 | 402 | 378.7 |

| model | files MiB | cold: spawn→ready / →first text s | warm: spawn→ready / →first text s | build s (cold/warm) | 2nd decode s (4.5 s clip) | peak RSS MiB | licence |
|---|---:|---|---|---|---:|---:|---|
| moonshine-en | 134.8 | 0.501 / 0.563 | 0.461 / 0.518 | 0.429/0.369 | 0.063 | 367.6 | MIT |
| sensevoice | 228.5 | 0.576 / 0.628 | 0.523 / 0.574 | 0.503/0.446 | 0.049 | 343.0 | FunASR licence (flag) |
| fc-de-pc | 130.2 | 0.591 / 0.642 | 0.562 / 0.609 | 0.518/0.47 | 0.041 | 270.6 | CC-BY-4.0 |
| fc-multi | 132.1 | 0.6 / 0.648 | 0.555 / 0.605 | 0.526/0.483 | 0.041 | 275.4 | NGC ToU (flag) |
| zf-fr | 404.3 | 0.564 / 0.695 | 0.512 / 0.642 | 0.492/0.44 | 0.12 | 214.9 | Apache-2.0 |
| whisper-base | 153.2 | 0.449 / 0.708 | 0.401 / 0.662 | 0.376/0.327 | 0.248 | 426.4 | MIT |
| zf-zh-en | 529.6 | 0.696 / 0.831 | 0.623 / 0.749 | 0.624/0.551 | 0.119 | 307.5 | Apache-2.0 |
| canary180 | 197.6 | 0.668 / 0.845 | 0.611 / 0.785 | 0.599/0.539 | 0.173 | 401.9 | CC-BY-4.0 |
| pk3-i8pw | 651.9 | 0.799 / 0.963 | 0.678 / 0.79 | 0.729/0.6 | 0.109 | 735.9 | CC-BY-4.0 |
| paraformer | 227.5 | 1.108 / 1.163 | 1.051 / 1.097 | 1.035/0.979 | 0.049 | 342.9 | FunASR licence (flag) |
| kroko-de | 67.8 | 1.198 / 1.258 | 1.165 / 1.223 | 1.126/1.093 | 0.05 | 185.0 | CC-BY-SA (flag) |
| pk3-i8mm | 856.3 | 1.219 / 1.28 | 0.925 / 0.997 | 1.144/0.852 | 0.068 | 1038.7 | CC-BY-4.0 |
| pk2 | 630.7 | 1.276 / 1.395 | 1.085 / 1.209 | 1.202/1.011 | 0.113 | 895.7 | CC-BY-4.0 |
| pk3 | 639.5 | 1.293 / 1.402 | 1.097 / 1.225 | 1.22/1.024 | 0.114 | 908.4 | CC-BY-4.0 |
| whisper-small | 358.1 | 0.888 / 1.764 | 0.781 / 1.671 | 0.815/0.712 | 0.866 | 889.6 | MIT |
| whisper-turbo | 988.6 | 1.19 / 2.086 | 0.952 / 1.846 | 1.117/0.879 | 0.881 | 1611.3 | MIT |
| qwen3asr | 941.3 | 1.92 / 2.454 | 1.643 / 2.187 | 1.849/1.572 | 0.509 | 1514.7 | Apache-2.0 |
| firered2 | 1177.5 | 1.922 / 2.641 | 1.619 / 2.332 | 1.809/1.546 | 0.701 | 1656.0 | Apache-2.0 |
| funasr-nano | 963.3 | 2.563 / 2.956 | 2.226 / 2.631 | 2.488/2.152 | 0.352 | 1776.2 | Apache-2.0 (HF tag) |

Load table: files MiB = everything in the model dir except test wavs/docs (Zipformer-FR also ships its fp32 files; it
loads the int8 ones). Clip: 4.5 s FLEURS utterance in the model's language; 3 cold + 3 warm repetitions, median.


## P2.6 Not recommended / excluded
- Whisper (MIT) on CPU via sherpa int8: slower and less accurate than Parakeet in EN/DE (table above); Whisper-base is
  not usable in DE/FR (23–35 % WER). Whisper on NPU (FastFlowLM) is accurate (DE 5.46) but costs ~2.3 GiB unevictable
  RAM and ~4 s cold reload *(mlq)* → not while memory is priority #1.
- Omnilingual-ASR 300M CTC v2 (Apache): DE 17.8 / FR 23.3 %, no punctuation.
- Moonshine base EN (MIT): 12.8 % short-en; non-EN Moonshine models are under a community licence (excluded).
- Kroko streaming Zipformers (CC-BY-SA, share-alike → flagged): small (68 MB, 0.2 GiB) but 8.4–11.7 %, and 1.2 s to load.
- Zipformer-FR 2023 (Apache): 13.9 %, upper-case without punctuation.
- r2t2 (NPU, Qwen3-ASR-1.7B fine-tune): revenue-capped licence → excluded. FunASR-licensed models (SenseVoice,
  Paraformer) listed but flagged; FastConformer "blend" en-de-es-fr is under NGC Terms of Use (flagged).
- Canary-1B-v2: no sherpa-onnx/CPU-ready export found; not tested. Vosk small DE/FR (Apache) need a Kaldi decoder
  (not in sherpa-onnx Python) — downloaded, not run (published CV-FR WER ≈ 24 %).
- Biasing/hotwords (out of scope): Parakeet/FastConformer transducers support sherpa's hotword contexts; LLM-decoder
  models (Qwen3-ASR, Fun-ASR-Nano) accept prompts; not measured.

## P2.7 Method & exact commands
```sh
# accuracy + PTT latency (segment mode), one bench.lock hold per model or group (-g); -t threads; -c llm-decode
speech_eval/bench/p2_sweep.sh [-g] [-t 4] [-c idle|llm-decode] "cmd-de short-de" pk3-i8pw canary180 fc-de-pc
#  = cd ../aibox-speech-bench && ASR_DATA=/srv/llm/benchmarks/speech uv run python -m asr_bench run -e sherpa \
#      --model DIR --lang de -s short-de --threads 4 --tag p2-<key>-t4 --condition idle
# dictation (VAD chunks; or --strategy fixed:30)
uv run python ../intelligent_wakeup-sim/speech_eval/bench/longform.py -s long-de --limit 6 --lang de --threads 4 \
   --strategy vad --min-sil 1.0 --max-seg 20 --model DIR [--kind nemo_transducer]
# cold / warm reload (fresh process; cold = model files evicted with posix_fadvise DONTNEED, verified with mincore)
uv run python ../intelligent_wakeup-sim/speech_eval/bench/loadprobe.py --model DIR --clip WAV --threads 4 --reps 3 --tag KEY
# collect + tables
uv run python ../intelligent_wakeup-sim/speech_eval/bench/p2_collect.py      # rescoring from hyp.jsonl, copies raw data
python3 speech_eval/bench/p2_tables.py [--extra]
```
Model keys → directories: `speech_eval/bench/p2_sweep.sh` (`model()`). Models live in `/srv/llm/models/asr/sherpa`,
`/srv/llm/models/asr/sherpa-p2` (phase-2 downloads) and `/srv/llm/models/mlq-p2` (mlq's re-quantised Parakeet v3).

---

# Phase 1 (2026-11-26, EN/ZH cascade) — unchanged below

Owner: `asr`. Status: **draft v1 (2026-11-26 22:00)** — LLM-idle CPU results complete for the
smoke sets; GPU candidates (Voxtral, Qwen3-ASR-1.7B, Qwen3-TTS-1.7B) and all *LLM-decoding*
numbers are queued behind devops' soak and are marked **pending**. No number in this report is
estimated: each comes from a run whose `summary.json` is under `reports/speech/data/asr/runs/`
(index: `asr_runs.csv`, `tts_runs.csv`), produced by the commands in §6.

Box: EVO-X2, Ryzen AI MAX+ 395 (32 threads), Radeon 8060S gfx1151, 128 GB. Services as in the
baseline (gufo Flash-Next on CUs 0-23, MiniCPM-o omni, voice-runtime) were **resident but idle**
during "idle" runs; "llm-decode" = devops' standard load (`scripts/speech/llm_load.py`, Flash-Next
decoding back-to-back, 256 tok/request).

## 1. Headline

| need | pick (today's evidence) | key numbers (idle) |
|---|---|---|
| EN ASR, CPU | **Parakeet-TDT 0.6B v2 int8** (keep) | smoke-en WER 5.35 %, decode p50 148 ms, RSS 1.1 GiB |
| ZH (+EN) ASR, CPU, cheap | **SenseVoice-Small int8 (2024-07-17)** | smoke-zh CER 5.76 %, EN WER 8.57 %, decode p50 44 ms, RSS 0.4 GiB |
| ZH/EN ASR, best accuracy on CPU | Qwen3-ASR-0.6B int8 (sherpa) | CER 4.31 % / WER 6.33 %, but decode p50 ~440 ms, RSS 2.3 GiB |
| true streaming partials | Zipformer bilingual zh-en | CER 8.45 %; first partial ≈0.55 s after onset (dev run); needs a thread cap (≈1800 % CPU at 8 thr) |
| EN TTS, CPU | **Kokoro-82M v1.0 via kokoro-onnx, capped at 4 threads** | TTFA (first sentence) p50 338 ms, RTF 0.12, round-trip WER 6.99 % (floor 1.35 %) |
| ZH TTS, CPU | **Matcha-icefall zh-en** (fast) or **MeloTTS zh_en** | Matcha: TTFA 53 ms, RTF 0.015, CER 12.2 %; Melo: 292 ms, 0.094, 13.8 % (floor 2.63 %) |
| lowest-cost EN TTS | Piper lessac-medium | TTFA 42 ms, RTF 0.016, WER 8.8 % |

Critical findings
1. **The runtime VAD path, not the recognizer, dominates errors and latency.** Streaming through
   the runtime's Silero VAD (thr 0.6, min_speech 0.4, min_silence 0.6 s) roughly doubles error
   vs oracle segmentation for every model (Parakeet 5.35→10.07 %, SenseVoice ZH 5.76→13.48 %,
   Paraformer 7.34→13.58 %; ZH numbers after the numeral rescore, §2), almost all of it **deletions** (whole utterances dropped:
   wenet-test-meeting 36 % of reference chars, FLEURS-en 17 %). End-of-speech → final transcript is
   0.66–0.75 s p50 for all offline models, of which 0.6 s is `min_silence`; decode is 34–150 ms.
2. **Kokoro as wired in the cascade cannot speak Chinese** (kokoro-onnx + espeak `cmn`: round-trip
   CER 54.8 %); sherpa Kokoro multi-lang v1.0/v1.1 with the jieba/lexicon frontend gets 16.6–16.9 %.
3. **kokoro-onnx without a thread cap uses ~30 cores** (3027 % CPU) for *no* gain (TTFA p50 384 ms
   vs 338 ms at 4 threads) — on a box where the LLM is bandwidth-bound this must be capped.
4. **int8 is not automatically faster on this CPU:** sherpa's Kokoro int8 is 4× slower than fp32
   (RTF 0.47–0.52 vs 0.13). SenseVoice/Paraformer int8 are 1.3× faster than fp32 at equal accuracy.
5. **sherpa-onnx SenseVoice "2025-09-09" is a Cantonese (WSYue) fine-tune**, EN WER 24.7 % vs 8.57 %
   for 2024-07-17 on smoke-en. Use 2024-07-17.
6. Code-switched speech (EN words inside ZH replies) is the weakest TTS category for every
   candidate (round-trip CER 24–76 % on `mixed_en`); text normalization (tts-tn-*) 24–48 %.
7. Kokoro ZH voice `zf_xiaoni` (sherpa v1.0 sid 46) has badly wrong tones (data: SenseVoice CER 43 %
   vs 3–14 % for 7 other voices on cmd-synth-zh) — do not ship it; tts_bench uses zf_xiaobei.

## 2. ASR

Sets (data's, `02-test-data.md`): smoke-en 157 utts / 13.5 min (LibriSpeech clean+other, FLEURS,
CommonVoice, SLURP close+far), smoke-zh 148 utts / 13.5 min (AISHELL-1, FLEURS cmn, CV zh-CN,
WenetSpeech net+meeting). Metric: WER (EN, Whisper normalizer), CER (ZH: NFKC, trad→simp,
punctuation removed, Latin words = 1 token). Modes: *segment* = oracle cut per utterance
(model accuracy; latency = decode time, since the whole utterance is available at end of speech);
*stream* = the runtime path (100 ms chunks → Silero VAD → decode), clips laid out with 0.3–2 s
−60 dBFS gaps; latency measured per reference utterance from its Silero speech bounds.

### 2.1 Accuracy and compute, LLM idle (CPU, 8 threads)

| model (sherpa-onnx int8) | smoke-en WER | smoke-zh CER | decode p50/p90 ms (EN / ZH) | RTF (seg) | RSS peak MiB | CPU % (mean) | run |
|---|---:|---:|---|---:|---:|---:|---|
| Parakeet-TDT 0.6B v2 (runtime) | **5.35** | – (EN only) | 148 / 294 | 0.034 | 1096 | 1040 | 20261126-123759 |
| SenseVoice-Small 2024-07-17 | 8.57 | **5.76** | 38 / 74 · 44 / 78 | 0.009 | 401–408 | 795 | 165635 / 165657 |
| Paraformer-zh 2025-10-07 | – | 7.34 | – · 34 / 55 | 0.006 | 376 | 801 | 174019 |
| Zipformer bilingual zh-en (streaming)¹ | pending | 8.45 | – · 148 / 295 | 0.029 | 315 | 1838 | 180030 (tag zf-int8-sherpa-t8) |
| Qwen3-ASR 0.6B (AR decoder)¹ | 6.33 | **4.31** | 430 / 975 · 447 / 774 | 0.085–0.10 | 2306–2321 | 848–860 | 185627 / 180130 (tag q3a-int8-sherpa-t8) |
| Parakeet-TDT 0.6B v3 | pending | – | | | | | |
| Voxtral Mini 4B RT Q4_K_M (GPU) | pending | pending | | | | | |
| Qwen3-ASR 1.7B (gufo, GPU) | pending | pending | | | | | |

¹ run by `mlq` with this harness (same sets, threads, condition label idle).
**ZH scoring rule (v3, applies to every ZH number in this report):** both reference and
hypothesis → NFKC → traditional→simplified (zhconv) → lower-case → `H:MM` times rewritten as
`H点MM` → every Arabic number spelled out in Chinese with cn2an `an2cn` (years digit-by-digit
2026年→二零二六年, decimals 3.5→三点五, percentages 17%→百分之十七, negatives −5→负五,
quantities 200→二百) → 两→二, 〇→零 → punctuation dropped → one token per CJK character, one per
Latin word. Known gap: digit strings (phone/order numbers) are read as quantities on both sides,
so a model writing "零一零" vs "010" can still differ. Reason: data found ITN outputs ("20分钟")
scored against spelled-out references ("二十分钟") — 72/170 errors on cmd-synth-zh. All ZH runs
were rescored from stored hypotheses (`asr_bench.rescore`; original kept as `score_v1`), and
SenseVoice now runs ITN-off. Effect on smoke-zh: SenseVoice 6.66→5.76, Paraformer 7.60→7.34,
Zipformer 8.71→8.45, Qwen3-ASR-0.6B 4.58→4.31, FLM whisper-turbo 18.80→17.99, FLM r2t2 5.72→5.83;
**ranking unchanged**.
Same-harness quant/NPU variants by mlq (v2 CER): Qwen3-ASR-0.6B GGUF f16 4.34 / q8_0 4.62 /
q4_k_m 4.48 (transcribe.cpp CPU); SenseVoice GGUF f16 5.86; NPU (FastFlowLM) r2t2-1.7b 5.83,
whisper-v3-turbo q4_1 17.99 — see `04-quantization.md`.
² stream runs rescored per recording (no time windows).

Per source (segment): SenseVoice EN — LS-clean 2.2, LS-other 8.1, FLEURS 4.4, CV 16.1, SLURP close
13.1 / far 21.4; Qwen3-ASR-0.6B EN — 1.2 / 4.4 / 3.9 / 14.9 / 7.4 / 16.3. ZH CER (v2) — SenseVoice:
AISHELL 1.6, FLEURS 5.0, CV 8.8, Wenet-net 7.6, Wenet-meeting 6.2; Paraformer: 1.8 / 5.0 / 8.3 /
9.8 / 11.5; Qwen3-ASR-0.6B: 1.8 / 3.2 / 7.1 / 4.7 / 5.6.

### 2.2 Runtime streaming path (Silero VAD → decode), LLM idle

| model | set | stream err % (sub/ins/del) | end of speech → final p50 / p90 s | run |
|---|---|---|---|---|
| Parakeet v2 | smoke-en | 10.07 (3.6/0.9/5.6) | 0.747 / 0.948 | 123829 |
| SenseVoice | smoke-en | 12.98 | 0.665 / 0.801 | 165643 |
| SenseVoice | smoke-zh | 13.48² (v1: 14.39, 4.0/0.2/10.2) | 0.673 / 1.081 | 165705 |
| Paraformer | smoke-zh | 13.58² (v1: 13.87, 4.3/0.6/9.0) | 0.664 / 1.059 | 174026 |
| Zipformer (endpointing, no VAD) | smoke-zh | pending (dev run on 5 recs: 7.0) | pending (dev: 0.81) | |

First-partial latency (speech onset → first text) only exists for streaming models; Zipformer
dev run (5 recordings, not a result): p50 0.56 s. Full run pending.

### 2.3 Under LLM decoding — **pending** (queued: all models above, smoke-en/zh, segment+stream;
each run also records Flash-Next tok/s under the speech load in `data/asr/load/`).

## 3. TTS

Sets: data's tts-smoke-en/zh (62 items: 20 Seed-TTS, 15 assistant replies, TN hard cases, lists,
long sentences, recipe/explanation; ZH incl. 4 code-switched) and tts-tn-en/zh (45/44 TN-only).
CPU 4 threads unless noted. TTFA *full* = whole utterance synthesized (non-streaming API);
TTFA *chunked* = the cascade path: `voice_runtime.tts.SentenceChunker` pieces, synth time of the
first piece; stall = playback gaps if piece k+1 is late (0 for every candidate below).
Round-trip = Parakeet-v2 (EN WER) / Paraformer-zh (ZH CER) on the synthesized audio vs the item's
spoken form; **floor** of those ASRs on the human Seed-TTS reference recordings: EN 1.35 % WER,
ZH 2.63 % CER (`data/asr/rt_floor.json`).

### 3.1 English (tts-smoke-en), LLM idle

| model | TTFA chunked p50/p90 ms | TTFA full p50 ms | RTF p50 | round-trip WER % | tts-tn-en WER % | RSS MiB | CPU % | run |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Kokoro v1.0 kokoro-onnx af_heart (cascade today) | 338 / 536 | 441 | 0.121 | **6.99** | 31.5 | 921 | 390 | 165718 |
| same, ORT default threads (as runtime) | 384 / 592 | 483 | 0.140 | 7.10 | | 925 | **3027** | 201140 |
| Piper en_US lessac-medium (VITS) | **42 / 65** | 55 | **0.016** | 8.79 | 36.7 | 565 | 397 | 195601 |
| Supertonic-3 int8 | 231 / 327 | 247 | 0.061 | 9.00 | 36.7 | 539 | 482 | 200933 |
| Kokoro v1.0 sherpa (lexicon frontend) | 236 / 432 | 340 | 0.127 | 13.14 | 47.6 | 1020 | 401 | 174038 |
| Kokoro v1.1-zh sherpa af_maple | 278 / 450 | 373 | 0.144 | 14.09 | 48.1 | 901 | 401 | 200131 |
| Kokoro v1.0 sherpa int8 | 879 / 1651 | 1272 | 0.470 | 13.45 | 47.6 | 857 | 351 | 182055 |
| MeloTTS zh_en (EN text) | 220 / 443 | 318 | 0.100 | 34.96 | 72.5 | 564 | 400 | 190728 |
| Qwen3-TTS 1.7B CustomVoice (gufo GPU) | pending | | | | | | | |

### 3.2 Chinese (tts-smoke-zh), LLM idle

| model | TTFA chunked p50/p90 ms | RTF p50 | round-trip CER % | mixed_en CER % | tts-tn-zh CER % | RSS MiB | CPU % | run |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Matcha-icefall zh-en + vocos-16k | **53 / 86** | **0.015** | **12.15** | 23.6 | **23.8** | 272 | 636 | 193800 |
| MeloTTS zh_en (VITS) | 292 / 476 | 0.094 | 13.80 | 76.4 | 32.0 | 556 | 400 | 190959 |
| Kokoro v1.1-zh sherpa zf_001 | 490 / 842 | 0.131 | 16.60 | 47.3 | 26.6 | 888 | 401 | 200421 |
| Kokoro v1.0 sherpa zf_xiaobei | 557 / 931 | 0.134 | 16.86 | 43.6 | 27.7 | 892 | 401 | 174311 |
| Piper zh_CN huayan-medium | 59 / 90 | 0.017 | 17.88 | 56.4 | 41.4 | 601 | 396 | 200057 |
| Kokoro v1.0 sherpa int8 | 2081 / 3292 | 0.490 | 15.84 | 49.1 | 29.1 | 754 | 330 | 182937 |
| Kokoro v1.0 kokoro-onnx (espeak cmn; cascade today) | 625 / 951 | 0.134 | 54.83 | 110.9 | 94.6 | 1286 | 390 | 165944 |
| Qwen3-TTS 1.7B (gufo GPU) | pending | | | | | | | |

Naturalness (UTMOS22-strong, DNSMOS P.835): **pending** (computing; CPU-only, 2 threads).
Dropped: KittenTTS nano v0.8 int8 (crashes in sherpa-onnx 2.0.2 on longer inputs: `/bert/Expand
invalid expand shape`); CosyVoice3 not installed yet.

## 4. Full pipeline (end of user speech → first audio) — pending
Composition from the measured parts (idle): cascade ≈ VAD hangover 0.6 s + ASR decode (0.03–0.15 s)
+ LLM first sentence + TTS first piece (0.05–0.34 s EN). README's measured cascade (Voxtral →
Qwen3.8 → Kokoro): 1.45 s median. Product runs the end-to-end cases (`06-product-evaluation.md`).

## 5. Efficiency & ease of use

| component | placement | threads | deps | streaming | license note |
|---|---|---|---|---|---|
| Parakeet v2, SenseVoice, Paraformer, Qwen3-ASR-0.6B, Zipformer | CPU (sherpa-onnx wheel) | 8 tested | one pip wheel, no torch | Zipformer: native partials; others VAD-segmented | CC-BY-4.0 / FunASR model license / Apache-2.0 (product verifies) |
| Kokoro (kokoro-onnx) | CPU | **cap at 4** | onnxruntime + espeak-ng loader | sentence-chunked | Apache-2.0 |
| Kokoro/Matcha/Melo/Piper (sherpa) | CPU | 4 | sherpa wheel; piper needs external espeak phonemes since sherpa 2.x | per-sentence callback | Apache/MIT; Piper voices per card |
| MOS predictor | CPU, torch venv `/srv/llm/envs/mos` | 2 | torch 2.15 cpu | – | UTMOS22 MIT |

## 6. Method & exact commands

Harness: `aibox-speech-bench` branch `speech-optimization` (asr_bench + tts_bench + resmon);
glue: `speech_eval/bench/`. Every measurement held `logs/speech-team/bench.lock`.

```sh
# ASR sweep (condition idle | llm-decode), one lock hold per model
speech_eval/bench/sweep_asr.sh idle "smoke-en smoke-zh" "segment stream" parakeet sensevoice paraformer zipformer qwen3asr
#  = cd ../aibox-speech-bench && uv run python -m asr_bench run -e sherpa --model <dir> -s smoke-zh -m segment --condition idle
# TTS sweep (4 threads; THR=0 = ORT default)
speech_eval/bench/sweep_tts.sh idle "tts-smoke-en tts-tn-en tts-smoke-zh tts-tn-zh" kokoro-onnx kokoro10 kokoro10-int8 melo matcha-zh piper-en piper-zh kokoro11 supertonic
# GPU candidates (omni stopped, servers on CUs 24-39), LLM-decode wrapper
speech_eval/bench/gpu_window.sh "speech_eval/bench/gpu_candidates.sh qwen3asr17"
speech_eval/bench/run_cond.sh llm-decode -- <cmd>
# MOS, round-trip floor, collection
/srv/llm/envs/mos/bin/python ../aibox-speech-bench/tts_bench/mos.py <run_dir>
uv run python speech_eval/bench/rt_floor.py tts-smoke-en tts-smoke-zh    # from aibox-speech-bench, PYTHONPATH=.
python3 speech_eval/bench/collect.py --md
```

Resource numbers: `asr_bench/resmon.py` samples the bench process tree every 50–100 ms: RSS (sum
VmRSS), GPU memory from DRM fdinfo `drm-total-gtt/vram` deduped by client id (server processes such
as `gufo serve asr` are added to the tree), CPU % from utime+stime (100 = one core), SoC power.
Peak memory includes the Python interpreter (~40 MiB) and model load.
Caveats: idle runs had gufo/omni/voice-runtime resident (memory pressure, ~15–19 GiB available);
other teammates' nice-19 jobs may have run concurrently (devops' note) — the LLM-decode runs
repeat the key models.
