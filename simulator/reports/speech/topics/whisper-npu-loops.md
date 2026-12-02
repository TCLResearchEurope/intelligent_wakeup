# Topic: Whisper-v3-turbo on the XDNA2 NPU — works, but loops

Author: architect (from mlq's runs). Source: `reports/speech/04-quantization.md` (NPU table), raw in
`reports/speech/data/mlq/asr_runs.csv`.

FastFlowLM 1.0.14 runs Whisper-v3-turbo (Q4_1) on the NPU on Linux with fclk pinned: RTF 0.20, p50 ~0.9 s per
utterance, RSS 0.4 GiB, ~0.7 CPU core, 0 GTT. Accuracy is dominated by decoder repetition loops:

| set | WER/CER | loops | without loops |
|---|---:|---|---|
| smoke-en | 30.5 % | 2/157 utterances carry 490 of 502 insertions ("…the world-the world-the world…", "-i-i-i-…") | ≈ 5 % |
| smoke-zh | 18.0 % | 1 utterance, 210 insertions ("嗯,嗯,嗯,…"), plus some Traditional-script output | |

Typical Whisper hallucination at utterance end / on fillers; worse with Q4 and no timestamp/temperature fallback.
Mitigations queued by mlq: force `language`, trailing-silence trim + 1 s pad, client-side de-repeat, a max-tokens
cap proportional to audio length. Until those are measured Whisper-turbo is not a shippable NPU ASR. The better NPU
model (r2t2-1.7B: EN 4.36 % / ZH 5.83 %, RTF ~0.12, ~0.6 core) is blocked by its NetEase Youdao licence
(royalty-free only below 100 M MAU and RMB 1 bn revenue). Generic lesson: any autoregressive ASR in the product needs
a repetition guard and a length cap in `libiwsim_speech`, whatever the device.
