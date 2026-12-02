# asr-en-parakeet-tdt-0.6b-v2-int8

ASR · language **en** · NVIDIA Parakeet-TDT 0.6B v2 (sherpa-onnx export) · quant **int8** · CPU · 631.5 MiB on disk

## Run

```sh
cd deliverables/speech-models/asr-en-parakeet-tdt-0.6b-v2-int8; P=../../../.venv/bin/python   # or any env with the packages below
$P run.py in.wav                      # -> text
$P run.py --long --partials talk.wav  # dictation, VAD chunks, partial text on stderr
$P run.py --json --stdin < wavs.txt   # stay loaded, JSON per file
$P run.py --verify                   # sha256 of the weights
```

Weights: `/srv/llm/speech-bundles/asr-en-parakeet-tdt-0.6b-v2-int8` (override `--weights DIR` or `$SPEECH_BUNDLES_ROOT`). Threads: 4 (`--threads`). Input: wav, any rate (resampled to 16 kHz mono). Output: text with punctuation and casing.

Runtime: `sherpa-offline-asr`, Python >=3.10, sherpa-onnx==2.0.2, numpy>=1.24.

## Licence

**CC-BY-4.0**. Parakeet-TDT 0.6B v2 by NVIDIA, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); ONNX export by the k2-fsa/sherpa-onnx project (Apache-2.0). Silero VAD (silero_vad.onnx) by Silero Team, MIT licence.

Source: https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2 (upstream https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)

## Measured (this box: Ryzen AI MAX+ 395, CPU)

| metric | value | condition | raw data |
|---|---|---|---|
| warm load: ready (model loaded) | 1.0977 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/asr-en-parakeet-tdt-0.6b-v2-int8/loadtime-idle-warm.json` |
| warm load: first result | 1.2705 s | selftest input | `reports/speech/data/devops/bundles/asr-en-parakeet-tdt-0.6b-v2-int8/loadtime-idle-warm.json` |
| peak RSS (whole process, selftest) | 807.2 MiB | loadtime sampler | `reports/speech/data/devops/bundles/asr-en-parakeet-tdt-0.6b-v2-int8/loadtime-idle-warm.json` |
| cold load: ready (model loaded) | 1.261 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/asr-en-parakeet-tdt-0.6b-v2-int8/loadtime-idle-cold.json` |
| cold load: first result | 1.4354 s | selftest input | `reports/speech/data/devops/bundles/asr-en-parakeet-tdt-0.6b-v2-int8/loadtime-idle-cold.json` |
| fullcold load: ready (model loaded) | 1.4374 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/asr-en-parakeet-tdt-0.6b-v2-int8/loadtime-idle-fullcold.json` |
| fullcold load: first result | 1.6326 s | selftest input | `reports/speech/data/devops/bundles/asr-en-parakeet-tdt-0.6b-v2-int8/loadtime-idle-fullcold.json` |

Offline check: `../offline_check.sh asr-en-parakeet-tdt-0.6b-v2-int8`. Format and tools: `../README.md`.
