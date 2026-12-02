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
