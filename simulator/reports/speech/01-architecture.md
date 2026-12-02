# 01 — Speech architecture for the Intelligent Wakeup Sim

Owner: `architect` · Status: **DRAFT v1 (2026-11-26)** — candidate shortlist sent; numbers marked
**TBD** are waiting for teammates' measurements (`03`–`06`). Every number below cites its source.

## 1. Problem statement

Speech is an *additional* input/output of a large resident LLM (Qwen3.8 Flash-Next on gufo) that owns
the box: ~82 GiB of the 100 GiB GTT limit and, while decoding, most of the 256-bit LPDDR5X bandwidth.
The speech stack must give natural, low-latency EN + ZH conversation while costing the LLM as little
memory, GPU time and bandwidth as possible, run fully offline, and be shippable to a BU as a compiled
component (`iwsim-speechd`, see `docs/speech-interface.md`).

Box facts (measured 2026-11-26 unless cited): GTT 96.3 / 100 GiB used with the full stack (Flash-Next +
MiniCPM-o + Voxtral worker); system RAM 124 GiB total, 107 used, **17 GiB available** — GTT is carved
from the same pool, so CPU-side speech memory is not free either. RSS: gufo 4.1 GiB, llama-omni-server
1.9 GiB (+~11 GiB GTT), voice-runtime 1.8 GiB (Parakeet + Kokoro + Silero + Mem0 embedder), Voxtral
worker 0.27 GiB (+~3 GiB GTT). NPU: XDNA2 `RyzenAI-npu5` (aie2p 6x8), XRT 2.25, unused by the baseline.

## 2. Architectures considered

| id | architecture | what runs | status on this box |
|---|---|---|---|
| **A** | **Cascade**: VAD/end-of-turn → streaming ASR → main LLM → streaming TTS | small ASR/TTS on CPU (or NPU/GPU) | built: Voxtral(GPU) → Flash-Next → Kokoro(CPU), 1.45 s to first audio |
| **B** | **E2E duplex speech model as front-end** (talks by itself, no main LLM in the loop) | MiniCPM-o 4.5 (or Moshi-class) | built as part of C |
| **C** | **Hybrid**: duplex front-end + LLM router injecting tool/answer text | MiniCPM-o 4.5 + Parakeet CPU + Flash-Next | built (README "duplex" mode) |
| **D** | **Audio-native LLM + separate TTS** (main LLM consumes audio embeddings) | audio encoder/adapter into the main LLM | not available: Flash-Next has vision, no audio adapter |
| **A′** | Cascade with LLM-engine speech: ASR/TTS served by gufo next to the LLM | `gufo serve asr` (Qwen3-ASR-1.7B) / `gufo serve tts` (Qwen3-TTS-1.7B) | supported by gufo, never run next to LLM decode |

## 3. Pros / cons

| | A cascade (CPU speech) | A′ cascade (GPU speech in gufo) | B duplex only | C hybrid (current duplex) | D audio-native LLM |
|---|---|---|---|---|---|
| Memory vs LLM budget | ~1–2 GiB RSS, 0 GTT (TBD exact) | +~4 GiB GTT each for ASR/TTS 1.7B BF16 (TBD) | ~11 GiB GTT + 1.9 GiB RSS | ~11 GiB GTT + CPU ASR | encoder only (~0.6 GiB) — but needs training |
| Compute contention | CPU cores + DRAM bandwidth only; GPU untouched (tok/s loss TBD, devops) | GPU time-shared with LLM decode; serialized kernels | GPU every 1 s step; needs CU split | **needs `HSA_CU_MASK` 0-23 on gufo** (LLM loses 16/40 CUs) or steps fall behind (p50 1485 ms) | LLM prefill on audio tokens |
| Latency to first audio | 1.45 s measured (Voxtral); ~0.8–1.0 s target with better endpointing | TBD | backchannel / "let me check" ~0.8 s | ~0.8 s filler, tool answer 3–3.7 s | n/a |
| Turn-taking / barge-in | VAD-driven, half-duplex + cancel (`audio_flush`) | same | native full duplex, backchannels | native full duplex | n/a |
| Answer consistency with LLM | **exact**: TTS speaks the LLM's text | exact | none: small model answers | partial: small model paraphrases injected results, may answer small talk itself, invented answers without prompt rule | exact |
| Tool use | full (LLM tools/MCP) | full | weak | full via router | full |
| Quality EN / ZH | depends on ASR/TTS chosen; EN measured (Parakeet AMI-IHM 11.1 %), ZH TBD | Qwen3-ASR SOTA open EN+ZH (published), TBD here | MiniCPM-o EN+ZH, quality bounded by an ~8B model | as B for the speech, LLM for facts | — |
| Naturalness | TTS-bound (Kokoro good EN; ZH TBD) | Qwen3-TTS high (TBD) | expressive, prosody follows dialogue | same | — |
| Languages | per engine; EN+ZH reachable (SenseVoice, Qwen3-ASR, Kokoro-zh/CosyVoice) | 10–30 langs | EN+ZH | EN+ZH | — |
| Offline | yes | yes | yes | yes | yes |
| License (BU) | Apache/MIT/CC-BY options exist for every slot (SenseVoice excluded as sole ZH path, see §8) | Apache-2.0 | MiniCPM-o 4.5 Apache-2.0 per LICENSE (upstream parts unchecked) | same + Parakeet CC-BY-4.0 (attribution) | — |
| Integration / maturity | small ONNX/sherpa libs, C API exists, easy to ship | gufo is a single-vendor engine, BF16 only, no VAD/partials | llama.cpp-omni fork with our 2 patches, upstream rejects AI PRs | most moving parts (2 GPU models + CPU ASR + injection protocol) | research |
| NPU suitability | good candidates (Zipformer/Whisper encoders, VITS) — Linux NPU stack immature (mlq TBD) | no | no | no | no |

## 4. Memory / compute budget (GTT limit 100 GiB, LLM ~82 GiB)

GTT/RSS per process from devops (`reports/speech/data/devops/`, amdgpu fdinfo, 2026-11-26): **98.1 / 100 GiB GTT
used, ~2 GiB free** with the baseline stack (gufo 82.4 GiB after a restart — 80.7 before —, omni 11.2, Voxtral
worker 4.5). RSS: gufo 3.1–4.8 GiB, omni 1.2, voice-runtime 1.8 GiB. MemAvailable ~15–17 GiB.

| component | GTT | RSS | compute | source |
|---|---:|---:|---|---|
| Flash-Next (gufo, UD-Q4_K_XL, 128k ctx) | 82.4 GiB | 3.1–4.8 GiB | GPU; ~2 CPU cores while decoding | devops |
| MiniCPM-o 4.5 Q4_K_M (all parts incl. vision) | 11.2 GiB | 1.2 GiB | ~96 ms per 1 s step alone; 473 ms p50 under LLM decode with CU mask | devops, README |
| Voxtral Mini 4B Realtime Q4_K_M | 4.5 GiB | 0.27 GiB | GPU, continuous 80 ms decode | devops |
| Parakeet-TDT-0.6B-v2 int8 (sherpa, 8 thr); fp32: WER 5.09 vs 5.35, faster (RTF .027 vs .042), RSS 2.76 GiB | 0 | 1.1 GiB peak | ~9.4 cores while decoding; seg p50 148–184 ms | mlq, asr |
| Kokoro-82M v1.0 (kokoro-onnx, 8 thr) | 0 | +0.6 GiB | TTFA 0.29 s idle / 0.41 s under LLM; RTF 0.12 / 0.16 | devops |
| Qwen3-ASR-1.7B / Qwen3-TTS-1.7B BF16 (gufo) | TBD (~4 GiB each est.) | TBD | GPU | — would not fit: only ~2 GiB GTT free |
| Whisper-v3-turbo Q4_1 (FastFlowLM NPU) | 0 GTT | ~0.4 GiB | NPU, RTF 0.20, p50 0.9 s/utt, CPU 68 %; repetition loops at utterance end (smoke-en WER 30.5 %, FLEURS 3.2 %) | mlq |
| r2t2-1.7B (FLM NPU) | 0 GTT | TBD | NPU | license blocker for TCL (see §8) |

**Cost to the LLM** — devops `contention.sh` (quiet box, gufo CU mask 0-23 as in the baseline, LLM alone 28.8 tok/s;
`reports/speech/data/devops/contention/summary.json`). Slowdown = LLM-alone (pre/post) vs speech running:

| speech workload running next to Flash-Next decode | LLM tok/s | LLM slowdown | speech side under LLM load |
|---|---:|---:|---|
| none (reference, mask 0-23) | 28.8 | — | — |
| Parakeet CPU real-time, 4 / 8 threads | — | **0.3 % / 0.2 %** | |
| **CPU cascade real-time** (Parakeet 4 thr + Kokoro 4 thr, conversational) | 28.7 | **0.4 %** | ASR final p50 0.74 → 0.80 s; Kokoro TTFA p50 0.30 → 0.58 s |
| same, pinned to CCD1 | — | 0.7 % (no benefit, noise) | |
| Kokoro 8 thr at max pace (saturated, worst case) | — | 11.7 % | TTFA 0.29 → 0.41 s, RTF 0.12 → 0.16 |
| CPU cascade at max pace (saturated) | — | 13.5 % | |
| mlq cross-check (own runs, `04-quantization.md`): any CPU/NPU speech job | 25.9–28.4 | — | Parakeet decode p50 82 → 156 ms, Kokoro TTFA 0.37 → 0.83 s under LLM decode |
| mlq: Voxtral GPU no mask / on CUs 24-39 | 12.9 / 18.2 | large (different run setup than devops) | Voxtral on 4 CUs too slow (RTF 1.94) |
| **MiniCPM-o duplex streaming** (omni unmasked, gufo mask 0-23) | 24.6 | **14.7 %** | (+ the mask itself, below) |
| **Voxtral GPU STT** streaming (no CU mask) | 21.4 | **25.9 %** | |
| CU mask 0-23 itself vs all 40 CUs (noisy-box measurement; quiet re-run pending) | 24.3 vs 26.7 | ~9 % | |

Reading: a *conversational* CPU cascade is essentially free for the LLM (≤ 0.7 %); only saturating the CPU costs
12–14 %, which a real conversation never does. The mechanism is mainly the shared ~85 W package power limit (GFX power
falls from ~45 W to 11–16 W when the CPU is saturated), not L3 — pinning to CCD1 did not help
(`topics/socket-power-sharing.md`). Both GPU speech options are expensive:
the duplex front-end costs ~15 % while streaming (it streams continuously while a session is open, also when the user is
silent) on top of the CU partition, and Voxtral costs 26 %. Memory is the second hard limit: with ~2 GiB GTT free the box
cannot hold another GPU speech model, and the duplex front-end holds 11.2 GiB that a video job or a larger KV cache
could use. NPU speech is not limited by either (0 GTT, no measurable LLM effect with fclk pinned), but no NPU ASR is
usable yet (Whisper loops, r2t2 license).

### 4a. Stability — 2 h soak of the primary (devops, `05-platform-ops.md` §3, `data/devops/soak/cascade_cpu_2h/`)

CPU cascade (Parakeet int8 8 thr + Kokoro 4 thr) on 1.5 h of real conversational EN speech, assistant speaking ~68 %
of the time, Flash-Next decoding continuously:

| metric | result |
|---|---|
| utterances / replies | 1 336 / 1 330, no queue build-up |
| ASR end of speech → text | p50 0.78 s, p90 0.86 s, p99 0.98 s (incl. 0.6 s VAD wait); no drift |
| Kokoro TTFA under LLM load | p50 0.77 s, p90 1.18 s, **p99 2.55 s**; RTF 0.28–0.30; no drift |
| Flash-Next decode | 28.71 vs 28.82 tok/s before → **−0.4 %**, flat over 2 h, 0 errors |
| memory | services flat, GTT 98.29 GiB flat; speech process RSS 1.46 → 2.15 GiB, +38 MiB/h in hour 2 (settling or slow leak → ≥6 h run before release) |
| errors | 0 engine errors, 0 crashes, 120/120 health checks, 0 kernel events (18 TTS errors = harness bug, fixed efac749) |
| thermals | Tctl max 81.9 °C, socket 85 W throughout |

The hybrid-duplex soak was not run (time) — **unmeasured**.

## 5. Latency budget (end of user speech → first audio)

Measured cascade (README, 4 turns, Voxtral → Flash-Next → Kokoro): final transcript 0.88–0.89 s,
first LLM token 1.05 s, first audio 1.45 s median.

| stage | today (measured / derived) | target | lever |
|---|---:|---:|---|
| end-of-turn detection | ~0.6 s (Silero `min_silence_s` = 0.6, inside the 0.88 s) | 0.2–0.3 s | Smart Turn v3 semantic end-of-turn + shorter hangover (asr TBD) |
| ASR final after endpoint | ~0.28 s (Voxtral 480 ms delay overlaps hangover) | ≤ 0.1 s | offline-segment ASR on CPU (Parakeet ~0.125 s / 6 s) |
| LLM TTFT | ~0.17 s (1.05 − 0.88) | 0.15–0.2 s | gufo prompt cache (already hits) |
| first speakable clause | ~0.2 s (derived: 1.45 − 1.05 − TTS) | 0.15 s | chunker soft break at 30 chars |
| TTS first chunk | ~0.19 s idle; **0.58–0.77 s p50, 1.18 s p90 under LLM decode** (devops contention / soak) | ≤ 0.3 s | int8 Kokoro, short first chunk (≤ 30 chars), cache fillers; Matcha (53 ms idle) for ZH if licence-clean |
| **total** | **1.45 s** | **~0.8–1.0 s** | |

**End-to-end (product, headless client, 27 EN scenarios, cascade as in the repo;
`/srv/llm/benchmarks/speech/product/runs/r1/cascade/summary.json`)** — the warm-turn 1.45 s is not what users get:

| turn type | TTFA from ground-truth end of speech |
|---|---:|
| first turn of a new session (non-tool) | 3.0–3.8 s |
| later turns (non-tool) | 2.2–2.5 s |
| tool turn: filler / answer | 1.3–2.9 s / 5–7 s |

Root cause of the first-turn gap: gufo prompt-cache miss on a new session (`cache_miss_reason=no_compatible_boundary`,
~1.16k-token prefill ≈ 1.5 s TTFT). Fix is in the LLM serving layer, not speech: a cache checkpoint at the
system+tools boundary or a warm-up request at session start (product probing). This term is the same for every
architecture that routes through Flash-Next (A and C's router).

**Proposal (not yet measured): LLM pre-warm hook.** On session open, and again on `SPEECH_START`, send Flash-Next a
`max_tokens` 0/1 request with the exact prefix of the coming turn (system prompt + tools + recalled memories + history).
Prefill then overlaps with the user still talking, and the real turn hits gufo's prompt cache (already seen at 94/101
tokens reused on warm turns). Constraint: gufo serves one request at a time, so the pre-warm must be skipped while
another request is in flight and cancelled immediately when the real turn (or a tool call) needs the LLM. Expected gain
≈ the ~1.5 s first-turn prefill; product to confirm with one scenario (first turn with / without) after the soak.

Duplex (C) reference: filler "let me check" ~0.8 s, spoken tool answer 3–3.7 s; cascade tool answer
text ~4.2 s with a pre-synthesized "One moment." at once (README).

## 6. Candidates — measured so far (CPU, LLM idle unless stated)

Source: asr batch 1 (`reports/speech/data/asr/{asr_runs,tts_runs}.csv`), mlq (`reports/speech/data/mlq/asr_runs.csv`);
smoke sets from data (`02-test-data.md`). ASR = segment mode (oracle cuts), 8 threads.

**ASR**

| model (runtime) | license | smoke-en WER % | smoke-zh CER % | decode p50 | RSS | notes |
|---|---|---:|---:|---:|---:|---|
| Parakeet-TDT-0.6B-v2 int8 (sherpa) | CC-BY-4.0 | **5.35** (fp32 5.09) | — (EN only) | 148–184 ms | 1.1 GiB (fp32 2.8) | runtime stream: EoS→final 0.75 / 0.95 s |
| Qwen3-ASR-0.6B int8 (sherpa) | Apache-2.0 | 6.33 | **4.31** (GGUF f16 4.34 / q8_0 4.62 / q4_k_m 4.48) | 430–447 ms | 2.3 GiB | best ZH, one model for EN+ZH |
| SenseVoice-Small int8 2024-07-17 (sherpa, ITN off) | FunASR model lic. (unclear) | 8.57 | 5.76 | **38–44 ms** | 0.4 GiB | stream EoS→final 0.67 / 0.80 s (ZH 0.67 / 1.08) |
| Paraformer-zh int8 (sherpa) | FunASR origin — assume same unclear FunASR model licence until product confirms | — | 7.34 | 34 ms | 0.38 GiB | stream 0.66 / 1.06 s |
| Zipformer bilingual zh-en streaming (sherpa) | Apache-2.0 | TBD | 8.45 | 148 ms | 0.3 GiB | ~1800 % CPU (ORT spin) → needs thread cap |
| Whisper-v3-turbo Q4_1 (FLM, **NPU**) | MIT / FLM binaries | 30.5 raw; **5.14 with client-side de-repeat** | 17.7 (weak on Wenet meeting) | 898 ms | 0.4 GiB | FLEURS-en 3.2 %; repetition loops |
| r2t2-1.7B (FLM, **NPU**) | Youdao licence — blocker for TCL | 4.36 | 5.83 | ~0.6 s (RTF 0.11–0.13) | 1.6 GiB, 0 GTT | ~0.6 CPU core — best device fit, blocked by licence |
| Voxtral 4B RT Q4_K_M (GPU) | Apache-2.0 | TBD | TBD | streaming | 4.5 GiB GTT | LLM −25.9 % |

ZH CER rescored by asr after data's ITN finding (numerals normalized on both sides via cn2an). Runtime stream path
smoke-zh: SenseVoice 13.48 %, Paraformer 13.58 %, end-of-speech→final p50 0.67 s. Streaming WER is ~2× segment WER, mostly **deletions by the VAD** (wenet-meeting 36 % deleted, FLEURS-en 17 %) — VAD
threshold/min-speech and end-of-turn matter more than the recognizer choice.

**TTS** (round-trip floor on human refs: EN WER 1.35, ZH CER 2.63; TTFA = chunked first audio, 4 threads)

| model (runtime) | license | EN WER % | ZH CER % | TTFA p50 | RTF | notes |
|---|---|---:|---:|---:|---:|---|
| Kokoro v1.0 af_heart (kokoro-onnx, espeak) | Apache-2.0 | **6.99** | — | 338 ms (0.58 s under LLM load) | 0.12 | cap at 4 threads (uncapped burns ~3000 % CPU for same TTFA; cap landed 460ae93) |
| ↳ same, int8 dynamic (onnx-community, 89 MB) — mlq | | 8.79 (= fp32 in mlq's run) | — | 370 ms | 0.101 | UTMOS 4.47 = fp32; RSS 0.55 vs 0.77 GiB → recommended |
| Kokoro v1.1-zh (sherpa, lexicon) | Apache-2.0 | — | 16.6 | 490 ms | 0.13 | UTMOS 2.93 (fp32; int8 2.19 and 3.4× slower → keep fp32) — mlq |
| Kokoro v1.0 zf_xiaobei (sherpa) | Apache-2.0 | 13.1 (drops OOV) | 16.9 | 557 ms | 0.13 | sherpa int8 4× slower than fp32 |
| Matcha zh-en (sherpa) | product checking (training data) | — | **12.2** | **53 ms** | 0.015 | |
| MeloTTS zh_en (sherpa) | MIT code, voices? | 35 | 13.8 | 292 ms | 0.094 | |
| Piper (en / zh) | MIT engine, voice data? | 8.8 | 17.9 | 42–59 ms | 0.016 | lowest cost floor |
| Supertonic-3 | product checking | 9.0 | — | 231 ms | | |
| kokoro-onnx espeak `cmn` (today's cascade ZH path) | | — | 54.8 | | | unusable |
| CosyVoice3-0.5B, Qwen3-TTS-1.7B (GPU) | Apache-2.0 | TBD | TBD | TBD | | queued behind soak; no GTT headroom anyway |

Code-switch (mixed EN in ZH) is bad for every TTS (24–76 % CER) and the text-normalization set is 24–41 % CER →
a ZH/EN text-normalization front-end (e.g. WeTextProcessing-class, Apache) is a required deliverable regardless of model.
Naturalness (UTMOS) pending.

## 7. Recommendation (updated with measurements; final numbers still pending where marked)

**Primary: A — cascade with CPU speech, LLM-authored answers.**

```
mic → [AEC] → Silero VAD (+ end-of-turn model) → ASR (CPU) → Flash-Next (tools, memory) → TN + chunker → TTS (CPU) → speaker
                    │ SPEECH_START → cancel TTS (barge-in)
```

| slot | EN | ZH | fallback |
|---|---|---|---|
| VAD / turn | Silero v5 (MIT), retuned; Smart Turn / TEN VAD under evaluation | same | — |
| ASR | Parakeet-TDT-0.6B-v2 int8 sherpa (CC-BY-4.0; WER 5.35 vs fp32 5.09, RSS 1.08 vs 2.69 GiB) | **Qwen3-ASR-0.6B int8** (Apache-2.0, CER 4.31; 0.45 s decode, 2.3 GiB). SenseVoice-Small (CER 5.76, 44 ms, 0.4 GiB — 10× cheaper) if the FunASR licence is cleared | Qwen3-ASR-0.6B alone for EN+ZH (WER 6.33) when RAM matters; SenseVoice/Paraformer only after a licence deal |
| TTS | Kokoro v1.0 kokoro-onnx int8-dynamic, 4 threads (Apache-2.0; = fp32 quality, −0.2 GiB) | Kokoro v1.1-zh (Apache-2.0) now; Matcha/Melo if licence-clean (better CER, lower TTFA) | Piper |
| Device | CPU, 4 threads each, ≤ 8 cores total | | NPU option for **EN**: Whisper-v3-turbo on FLM with de-repeat guard (WER 5.14, MIT, 0 GTT, ~0.7 core) — ZH on NPU only via r2t2 (licence blocker) |

**Pending for the ZH slot:** Qwen3-ASR-0.6B decode latency *under LLM decode* (asr) and the LLM slowdown with Qwen3-ASR as the cascade's ZH recognizer, conversational and saturated (devops) — the 0.4 % figure was measured with Parakeet, and Qwen3-ASR is ~10× heavier per utterance.

Why: (1) **LLM cost** — conversational CPU cascade 0.4 % decode slowdown vs 14.7 % for duplex and 25.9 % for GPU
Voxtral; 0 GTT vs 11.2 / 4.5 GiB with only ~2 GiB GTT free. (2) **Consistency/tool answers** (product priority #1):
the spoken words are the LLM's own text. (3) **Quality** on par or better: Parakeet 5.35 % EN, Qwen3-ASR 4.31 % ZH CER,
Kokoro EN round-trip 6.99 %. (4) **Shippable**: sherpa-onnx/ONNX Runtime C API, small models, permissive licences,
maps 1:1 onto `docs/speech-interface.md`.

Expected latency (end of speech → first audio, LLM decoding): endpoint 0.6 s today (→ 0.25 s with end-of-turn
model) + ASR final 0.15–0.45 s + LLM TTFT ~0.17 s + first clause ~0.2 s + TTS first chunk 0.3–0.6 s →
**~1.5–1.9 s today's settings, ~1.0–1.3 s with endpointing work** (to be confirmed end-to-end by product).
The largest under-load term is Kokoro TTFA (soak p50 0.77 s, p99 2.55 s with the LLM decoding); a short first chunk and
pre-synthesized fillers hide part of it — reducing it is the main remaining speech-side optimisation.

Also: LLM pre-warm on session open / speech start (§5) to remove the ~1.5 s first-turn cache miss.

**Secondary / premium mode: C — hybrid duplex**, opt-in, only when no other GPU job needs the memory: natural
backchannels and full duplex, at 11.2 GiB GTT and ~15 % LLM decode while a session is open (plus the CU partition).
Its router-side ASR must be replaced by the cascade's bilingual ASR (Parakeet is EN-only).

Quantization (mlq, `04-quantization.md`): int8 for every CPU ONNX model (RAM saving, ≤0.3 pt error); GGUF via
transcribe.cpp is accurate but 4–33× slower on CPU → not a CPU path. MiniCPM-o: keep Q4_K_M (11.14 GiB; IQ4_XS −0.57, Q3_K_M −0.75 GiB; Q8_0 OOMs next to gufo); vision
(1.1 GB) cannot be dropped without code changes → the hybrid's 11 GiB is essentially fixed.

**Not recommended:** B (duplex alone: no tool/LLM consistency), A′ (GPU ASR/TTS in gufo: no GTT headroom; GPU speech
measured at 26 % LLM cost for Voxtral), D (no audio-native adapter for Flash-Next).

## 7a. Prototype gaps found so far (product, code-level, 2026-11-26 — `logs/speech-team/product.md`)

These are implementation gaps, not architecture verdicts, but they apply to **both** A and C today:
- Cascade ZH is broken: `KokoroTts` always uses `af_heart` + `en-us` (espeak reads Chinese characters as
  "Chinese letter"), and Kokoro-onnx `cmn` G2P is barely intelligible → ZH needs the lexicon-zh/misaki frontend
  (sherpa kokoro-multi-lang-v1_0) or another ZH TTS. `SentenceChunker` splits only on ASCII punctuation → ZH replies are
  never chunked, so TTFA = full generation time.
- Hybrid ZH is broken on the router side: its transcript comes from Parakeet-TDT v2 (EN only).
- Text normalization gaps (dates, units, currency). Default "mute mic while speaking" disables barge-in.
Kokoro with the misaki ZH G2P fixes intelligibility: SenseVoice round-trip CER **0.14** vs **0.54** with espeak `cmn`
(product, fix pending; raw data to land in `reports/speech/data/product/`).

**Product priorities** (product, 2026-11-26): (a) correctness/consistency of tool answers + ZH that works;
(b) turn-taking without cut-offs, barge-in on a loudspeaker (needs AEC); (c) first audio < ~1.5 s, filler < ~1 s on
tool turns; (d) naturalness last, given high intelligibility. Priority (a) favours architectures where the spoken
words are the LLM's own text (A/A′), not a paraphrasing front-end (B/C).

`docs/speech-interface.md` moves normalization + per-language chunking + language→voice selection into
`libiwsim_speech` (`as_tts_push_text`) so this class of bug is fixed once for the BU.

## 8. Risks

- Bandwidth contention: CPU ASR/TTS may still slow LLM decode (unmeasured — devops).
- ZH TTS on CPU may not reach acceptable naturalness (Kokoro ZH unverified) → may force a GPU TTS.
- Linux XDNA2 speech runtimes are new (FastFlowLM/Lemonade Linux since 2026-03); gufo's NPU path warns
  that fabric-clock changes during NPU work can hang the machine.
- Licenses (team-lead/product findings 2026-11-26): **SenseVoice-Small** (FunASR Model License v1.1: "for reference and
  learning purposes only") → commercial use unclear; it may be benchmarked but never be the *sole* ZH path — an
  Apache-2.0 ZH ASR (streaming Zipformer/Paraformer zh-en via sherpa, Qwen3-ASR-0.6B) is required alongside.
  LFM2.5-Audio: license text unreachable (404) → unverified, desk-only. MiniCPM-o 4.5: Apache-2.0 per metadata and
  LICENSE; upstream components (Whisper encoder, CosyVoice-style token2wav) unchecked. Kokoro weights, Voxtral,
  Qwen3-ASR/TTS: Apache-2.0 (Kokoro voice packs carry no stated license; 5 non-EN/ZH voices need CC-BY attribution). Parakeet-TDT v2: CC-BY-4.0 (commercial OK with attribution); v3 adds 25 European
  languages but no ZH. **r2t2-1.7B** (FastFlowLM NPU, Qwen3-ASR fine-tune): NetEase Youdao Model Use License with a
  clause: royalty-free only below 100 M MAU **and** RMB 1 bn annual revenue incl. affiliates (mlq) → **blocker for TCL**
  without a separate Youdao license; Apache fallback =
  Whisper-v3-turbo on FLM NPU or Qwen3-ASR-0.6B on CPU. FastFlowLM binary: commercial redistribution unmodified. TEN VAD extra conditions: product verifying.
- **AEC is mandatory** (product e2e): on a loudspeaker without AEC the assistant interrupts itself after the first word and
  transcribes itself as user turns; with −42 dB residual echo it works. Hardware AEC or WebRTC AEC3 with the TTS
  output as far-end reference must sit in front of VAD (interface: `as_asr_push_reference`).
- **Endpointing in real rooms** (product e2e): a 1.3 s mid-sentence pause splits a turn; in babble the VAD never closes
  the turn (merged 20 s of other people's speech, reply at 21 s) and noise-only input produced a reply to strangers.
  Needs semantic end-of-turn (Smart Turn class) + max-turn cap + wake word or speaker gating. Equally relevant to C.
- **Backchannels** ("mm-hmm") cancel the answer and are transcribed as "M.M.H" → barge-in must be confirmed (min
  speech duration / first recognized word / backchannel classifier) rather than fired on raw VAD onset. A duplex model
  handles this natively — the main UX argument for C.
- LLM session warm-up (prompt-cache miss, ~1.5 s) dominates first-turn latency — owner: LLM serving.
