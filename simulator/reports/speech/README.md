# On-Device Speech Optimization: reports

Branch `speech-optimization`; nothing is pushed. **Start with [08-model-shortlist.md](08-model-shortlist.md).** It is
the BU-facing summary: picks per language, bag of tricks, NPU verdict, memory budget, open issues.

## Phases
- **Phase 1 (2026-11-26/27):** architecture study for EN and ZH. Cascade vs duplex vs hybrid, plus contention with the
  LLM, quantization, a 2 h soak and product testing.
- **Phase 2 (2026-11-30/12-01), after the BU meeting:** the scope became a ranked model list and bag of tricks, delivered
  as ready-to-run bundles.
  - Languages: EN, DE, FR, ZH.
  - Devices: CPU first, NPU optional, no GPU.
  - Scenarios: push-to-talk commands and dictation.
  - Constraint: memory comes first. The LLM is MiniMax M2.x, and speech may be killed and reloaded.

The scope and rules are in [TEAM.md](TEAM.md).

## Original deliverables → where they are

| # | asked for | where |
|---|---|---|
| 1 | Pros and cons of the architectures | [01-architecture.md](01-architecture.md). The cascade on the CPU is recommended; duplex is an opt-in. |
| 2 | Latency and quality per architecture/model | [03-latency-quality.md](03-latency-quality.md) (ASR, phase 2 first), [07-tts-shortlist.md](07-tts-shortlist.md) (TTS) |
| 3 | Best quantization per model | [04-quantization.md](04-quantization.md) v2, opening with the "Bag of tricks" table |
| 4 | CPU, GPU and NPU options, with the LLM owning compute and memory | [04](04-quantization.md) §NPU, [05-platform-ops.md](05-platform-ops.md) (contention, devices, soak, load harness, bundles). Verdict: CPU. GPU costs the LLM 15–26 %. The NPU costs about 2.3 GiB of unevictable RAM. |
| 5 | Additional topics | [topics/](topics/): socket power sharing, AEC and barge-in, prompt-cache pre-warm, Whisper NPU loops, ZH numeral scoring, lock-fd incident |
| – | Test data | [02-test-data.md](02-test-data.md): licence-clean sets for EN/DE/FR/ZH (short, cmd, long-form, TTS texts) |
| – | Models and interfaces | `deliverables/speech-models/` (14 shippable bundles + 2 deprecated: manifest, `run.py`, README; weights in `/srv/llm/speech-bundles/`; table in 08 §6). [docs/speech-interface.md](../../docs/speech-interface.md) is the phase-1 service API proposal. |
| – | Product evaluation | Phase 1 only. Its findings are in 01 and in `logs/speech-team/product.md`; there is no separate report. |

## Headline numbers
CPU, 4 threads.

| | EN | DE | FR | ZH |
|---|---|---|---|---|
| **ASR pick** | Parakeet v3 (mlq int8) | same | same | Qwen3-ASR-0.6B (Fun-ASR-Nano once its licence is confirmed) |
| ASR WER/CER, short | 4.6 | 5.3 | 5.9 | 4.6 (Fun-ASR 4.3) |
| PTT latency p50 | 0.11–0.17 s | 0.12–0.18 s | 0.12–0.18 s | 0.25–0.46 s |
| ASR peak RSS / cold reload | 0.7–0.9 GiB / about 1 s | same | same | 1.6–2.6 GiB / 2.5–3 s |
| **TTS pick** | Kokoro int8 | KittenTTS 2 nano | KittenTTS 2 mini | Kokoro v1.1-zh + WeText TN |
| TTS TTFA p50 / RSS | 0.30 s / 0.26 GiB | 0.15 s / 0.33 GiB | 0.40 s / 0.4–0.6 GiB | 0.37 s / 0.70 GiB |

Stability and cost:
- **LLM slowdown from real-time speech:** −0.4 to −1.2 %.
- **Soaks:** 2 h cascade and 65 min dictation, with 0 errors, no drift and no leak (05 §9).
