# Topic: CPU speech and LLM decode share one ~85 W socket budget

Author: architect (from devops' data). Source: `reports/speech/data/devops/contention/summary.json` (`res.*_w_mean`,
means over each condition's sampler window), method in `05-platform-ops.md` §2.

**Finding.** On Strix Halo the CPU cores, the iGPU and the NPU sit under one package power limit. In every contention
condition socket power is pinned at ~85 W; what changes is how it is split:

| condition | socket W | CPU W | GFX W | LLM slowdown |
|---|---:|---:|---:|---:|
| Parakeet 4 thr, real time | 85.0 | 4.8 | 45.4 | 0.3 % |
| CPU cascade real time (Parakeet 4 + Kokoro 4) | 85.0 | 8.2 | 35.6 | 0.4 % |
| Kokoro 8 thr, back-to-back | 85.0 | 45.9 | 11.0 | 11.7 % |
| CPU cascade back-to-back (8 + 8 thr) | 85.0 | 36.8 | 16.0 | 13.5 % |

So "CPU speech is free because the LLM is on the GPU" is only true at a conversational duty cycle. A saturated CPU
pulls power away from the GFX block and LLM decode drops 12–14 % — the same loss devops saw from an unrelated 7-core
job (24.3 vs 28.8 tok/s). Pinning speech to CCD1 did not help (0.7 %), because the shared resource is power (and DRAM),
not L3.

**Implications.**
- Cap speech threads (4 per engine, ≤ 8 total) and never synthesize back-to-back/ahead far beyond playback; this is
  in `docs/speech-interface.md` (`engine.threads_total`). Uncapped kokoro-onnx used ~30 cores for no latency gain.
- Prefer models that do less work per second of audio (SenseVoice 44 ms vs Qwen3-ASR 447 ms per utterance) when the
  ZH slot's cost under load is measured.
- The NPU draws from the same budget; its efficiency (FLM r2t2 ~0.6 CPU core) is the reason it stays attractive.
- Thermals: Tctl reached 90 °C+ in saturated conditions; a BU enclosure with weaker cooling would lower the shared
  budget further — re-measure on the target chassis.
