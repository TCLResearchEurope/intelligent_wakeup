# tts-de-kittentts2-nano

TTS · language **de** · KittenTTS 2 nano (KittenML), voice Anna · quant **int8 weights (ONNX, DequantizeLinear), fp32 activations** · CPU · 18.6 MiB on disk

## Run

```sh
cd deliverables/speech-models/tts-de-kittentts2-nano; P=../../../.venv/bin/python   # or any env with the packages below
$P run.py -o out.wav "Text to speak."
$P run.py --json --stdin -o outdir/ < lines.txt   # one wav per line
$P run.py --verify                   # sha256 of the weights
```

Weights: `/srv/llm/speech-bundles/tts-de-kittentts2-nano` (override `--weights DIR` or `$SPEECH_BUNDLES_ROOT`). Threads: 4 (`--threads`). Input: UTF-8 text (kittenml normalises numbers). Output: wav 24 kHz mono int16.

Runtime: `kittenml`, Python >=3.10, kittenml==0.9.8, onnxruntime==1.32.0, phonemizer==3.6.0, espeakng-loader==0.2.4, numpy>=1.24.

## Licence

**Apache-2.0**. Kitten TTS 2 Nano by KittenML, Apache License 2.0.

Note: Runtime G2P is espeak-ng (GPL-3.0-or-later) via phonemizer + espeakng-loader: legal review (07 §5).

Source: https://huggingface.co/KittenML/kitten-tts-2-nano

## Measured (this box: Ryzen AI MAX+ 395, CPU)

| metric | value | condition | raw data |
|---|---|---|---|
| warm load: ready (model loaded) | 0.4438 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-de-kittentts2-nano/loadtime-idle-warm.json` |
| warm load: first result | 0.7051 s | selftest input | `reports/speech/data/devops/bundles/tts-de-kittentts2-nano/loadtime-idle-warm.json` |
| peak RSS (whole process, selftest) | 223.6 MiB | loadtime sampler | `reports/speech/data/devops/bundles/tts-de-kittentts2-nano/loadtime-idle-warm.json` |
| cold load: ready (model loaded) | 0.452 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-de-kittentts2-nano/loadtime-idle-cold.json` |
| cold load: first result | 0.7133 s | selftest input | `reports/speech/data/devops/bundles/tts-de-kittentts2-nano/loadtime-idle-cold.json` |
| fullcold load: ready (model loaded) | 0.6018 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-de-kittentts2-nano/loadtime-idle-fullcold.json` |
| fullcold load: first result | 0.8701 s | selftest input | `reports/speech/data/devops/bundles/tts-de-kittentts2-nano/loadtime-idle-fullcold.json` |
| TTFA p50 (whole reply) tts-smoke-de | 0.148 s | idle, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=kitten2-nano, lang=de, texts=tts-smoke-de, threads=4, condition=idle)` |
| TTFA p50 (whole reply) tts-smoke-de | 0.2958 s | llm-decode, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=kitten2-nano, lang=de, texts=tts-smoke-de, threads=4, condition=llm-decode)` |
| RTF p50 tts-smoke-de | 0.0435  | idle, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=kitten2-nano, lang=de, texts=tts-smoke-de, threads=4, condition=idle)` |
| round-trip WER tts-smoke-de | 22.42 % | idle, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=kitten2-nano, lang=de, texts=tts-smoke-de, threads=4, condition=idle)` |
| UTMOS tts-smoke-de | 3.936  | idle, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=kitten2-nano, lang=de, texts=tts-smoke-de, threads=4, condition=idle)` |

Python env: `/srv/llm/envs/kitten2/bin/python` — kittenml is not in the repo .venv (deps.lock): run with /srv/llm/envs/kitten2/bin/python or any env with the packages above; torch is NOT needed for de/fr (ONNX backend)

Offline check: `../offline_check.sh tts-de-kittentts2-nano`. Format and tools: `../README.md`.
