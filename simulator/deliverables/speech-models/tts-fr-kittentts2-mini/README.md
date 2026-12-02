# tts-fr-kittentts2-mini

TTS · language **fr** · KittenTTS 2 mini (KittenML), voice Camille · quant **int8 weights (ONNX, DequantizeLinear), fp32 activations** · CPU · 82.9 MiB on disk

## Run

```sh
cd deliverables/speech-models/tts-fr-kittentts2-mini; P=../../../.venv/bin/python   # or any env with the packages below
$P run.py -o out.wav "Text to speak."
$P run.py --json --stdin -o outdir/ < lines.txt   # one wav per line
$P run.py --verify                   # sha256 of the weights
```

Weights: `/srv/llm/speech-bundles/tts-fr-kittentts2-mini` (override `--weights DIR` or `$SPEECH_BUNDLES_ROOT`). Threads: 4 (`--threads`). Input: UTF-8 text (kittenml normalises numbers). Output: wav 24 kHz mono int16.

Runtime: `kittenml`, Python >=3.10, kittenml==0.9.8, onnxruntime==1.32.0, phonemizer==3.6.0, espeakng-loader==0.2.4, numpy>=1.24.

## Licence

**Apache-2.0**. Kitten TTS 2 Mini by KittenML, Apache License 2.0.

Note: Runtime G2P is espeak-ng (GPL-3.0-or-later) via phonemizer + espeakng-loader: legal review (07 §5).

Source: https://huggingface.co/KittenML/kitten-tts-2-mini

## Measured (this box: Ryzen AI MAX+ 395, CPU)

| metric | value | condition | raw data |
|---|---|---|---|
| warm load: ready (model loaded) | 0.6311 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-fr-kittentts2-mini/loadtime-idle-warm.json` |
| warm load: first result | 1.3644 s | selftest input | `reports/speech/data/devops/bundles/tts-fr-kittentts2-mini/loadtime-idle-warm.json` |
| peak RSS (whole process, selftest) | 399.6 MiB | loadtime sampler | `reports/speech/data/devops/bundles/tts-fr-kittentts2-mini/loadtime-idle-warm.json` |
| cold load: ready (model loaded) | 0.6406 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-fr-kittentts2-mini/loadtime-idle-cold.json` |
| cold load: first result | 1.3693 s | selftest input | `reports/speech/data/devops/bundles/tts-fr-kittentts2-mini/loadtime-idle-cold.json` |
| fullcold load: ready (model loaded) | 0.8137 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-fr-kittentts2-mini/loadtime-idle-fullcold.json` |
| fullcold load: first result | 1.5549 s | selftest input | `reports/speech/data/devops/bundles/tts-fr-kittentts2-mini/loadtime-idle-fullcold.json` |
| TTFA p50 (whole reply) tts-smoke-fr | 0.4113 s | idle, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=kitten2-mini, lang=fr, texts=tts-smoke-fr, threads=4, condition=idle)` |
| RTF p50 tts-smoke-fr | 0.1339  | idle, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=kitten2-mini, lang=fr, texts=tts-smoke-fr, threads=4, condition=idle)` |
| round-trip WER tts-smoke-fr | 23.23 % | idle, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=kitten2-mini, lang=fr, texts=tts-smoke-fr, threads=4, condition=idle)` |
| UTMOS tts-smoke-fr | 4.173  | idle, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=kitten2-mini, lang=fr, texts=tts-smoke-fr, threads=4, condition=idle)` |

Python env: `/srv/llm/envs/kitten2/bin/python` — kittenml is not in the repo .venv (deps.lock): run with /srv/llm/envs/kitten2/bin/python or any env with the packages above; torch is NOT needed for de/fr (ONNX backend)

Offline check: `../offline_check.sh tts-fr-kittentts2-mini`. Format and tools: `../README.md`.
