# asr-multi-qwen3-asr-0.6b-int8

ASR · language **multi: zh (Mandarin + dialects), en, de, fr, + ~26 more (auto language ID inside the model)** · Qwen3-ASR 0.6B (ONNX export by Wasser1462, sherpa-onnx qwen3_asr) · quant **int8 (encoder + decoder), fp32 conv frontend** · CPU · 943.7 MiB on disk

## Run

```sh
cd deliverables/speech-models/asr-multi-qwen3-asr-0.6b-int8; P=../../../.venv/bin/python   # or any env with the packages below
$P run.py in.wav                      # -> text
$P run.py --long --partials talk.wav  # dictation, VAD chunks, partial text on stderr
$P run.py --json --stdin < wavs.txt   # stay loaded, JSON per file
$P run.py --verify                   # sha256 of the weights
```

Weights: `/srv/llm/speech-bundles/asr-multi-qwen3-asr-0.6b-int8` (override `--weights DIR` or `$SPEECH_BUNDLES_ROOT`). Threads: 4 (`--threads`). Input: wav, any rate (resampled to 16 kHz mono). Output: text with punctuation (ZH: hanzi; numbers mostly as digits).

Runtime: `sherpa-offline-asr`, Python >=3.10, sherpa-onnx==2.0.2, numpy>=1.24.

## Licence

**Apache-2.0**. Qwen3-ASR-0.6B by the Qwen team, Alibaba Cloud, Apache License 2.0. ONNX export by github.com/Wasser1462 (Qwen3-ASR-onnx; redistributed via modelscope zengshuishui/Qwen3-ASR-onnx and the sherpa-onnx release). Silero VAD by Silero Team, MIT.

Note: The ONNX export repository states no separate licence; derived weights are assumed to follow Apache-2.0 of the original - product/legal to confirm.

Source: https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2 (upstream https://huggingface.co/Qwen/Qwen3-ASR-0.6B)

## Measured (this box: Ryzen AI MAX+ 395, CPU)

| metric | value | condition | raw data |
|---|---|---|---|
| warm load: ready (model loaded) | 1.6477 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/asr-multi-qwen3-asr-0.6b-int8/loadtime-idle-warm.json` |
| warm load: first result | 4.982 s | selftest input | `reports/speech/data/devops/bundles/asr-multi-qwen3-asr-0.6b-int8/loadtime-idle-warm.json` |
| peak RSS (whole process, selftest) | 1984.1 MiB | loadtime sampler | `reports/speech/data/devops/bundles/asr-multi-qwen3-asr-0.6b-int8/loadtime-idle-warm.json` |
| cold load: ready (model loaded) | 1.9076 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/asr-multi-qwen3-asr-0.6b-int8/loadtime-idle-cold.json` |
| cold load: first result | 5.2388 s | selftest input | `reports/speech/data/devops/bundles/asr-multi-qwen3-asr-0.6b-int8/loadtime-idle-cold.json` |
| fullcold load: ready (model loaded) | 2.0437 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/asr-multi-qwen3-asr-0.6b-int8/loadtime-idle-fullcold.json` |
| fullcold load: first result | 5.3796 s | selftest input | `reports/speech/data/devops/bundles/asr-multi-qwen3-asr-0.6b-int8/loadtime-idle-fullcold.json` |

Offline check: `../offline_check.sh asr-multi-qwen3-asr-0.6b-int8`. Format and tools: `../README.md`.
