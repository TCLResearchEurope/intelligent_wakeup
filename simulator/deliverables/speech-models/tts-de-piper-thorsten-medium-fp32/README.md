# tts-de-piper-thorsten-medium-fp32

> **DEPRECATED - do not ship.** DEPRECATED - DO NOT SHIP. These are the OLD Piper checkpoints from the sherpa-onnx tts-models release; their MODEL_CARD says "Finetuned from U.S. English lessac voice (medium)" and lessac is under a Blizzard research-only licence (tts 07 §5, 2026-12-01). Use the Piper 1.5 retrain bundle instead: tts-de-piper15-thorsten-medium. Kept only for reproducibility. Also: runtime G2P is espeak-ng (GPL-3.0).

TTS · language **de** · Piper VITS de_DE-thorsten-medium (sherpa-onnx packaging) · quant **fp32** · CPU · 77.4 MiB on disk

## Run

```sh
cd deliverables/speech-models/tts-de-piper-thorsten-medium-fp32; P=../../../.venv/bin/python   # or any env with the packages below
$P run.py -o out.wav "Text to speak."
$P run.py --json --stdin -o outdir/ < lines.txt   # one wav per line
$P run.py --verify                   # sha256 of the weights
```

Weights: `/srv/llm/speech-bundles/tts-de-piper-thorsten-medium-fp32` (override `--weights DIR` or `$SPEECH_BUNDLES_ROOT`). Threads: 4 (`--threads`). Input: UTF-8 text (caller normalises numbers, dates, currency). Output: wav 22.05 kHz mono int16.

Runtime: `sherpa-offline-tts`, Python >=3.10, sherpa-onnx==2.0.2, phonemizer==3.6.0, espeakng-loader==0.2.4, numpy>=1.24.

## Licence

**CC0-1.0**. Piper voice de_DE thorsten (medium) by Thorsten Mueller (Thorsten-Voice dataset, CC0) and the Piper project (MIT); sherpa-onnx packaging (Apache-2.0).

Source: https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-de_DE-thorsten-medium.tar.bz2 (upstream https://huggingface.co/rhasspy/piper-voices)

## Measured (this box: Ryzen AI MAX+ 395, CPU)

| metric | value | condition | raw data |
|---|---|---|---|
| warm load: ready (model loaded) | 0.4582 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-de-piper-thorsten-medium-fp32/loadtime-idle-warm.json` |
| warm load: first result | 0.5653 s | selftest input | `reports/speech/data/devops/bundles/tts-de-piper-thorsten-medium-fp32/loadtime-idle-warm.json` |
| peak RSS (whole process, selftest) | 185.0 MiB | loadtime sampler | `reports/speech/data/devops/bundles/tts-de-piper-thorsten-medium-fp32/loadtime-idle-warm.json` |
| cold load: ready (model loaded) | 0.5025 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-de-piper-thorsten-medium-fp32/loadtime-idle-cold.json` |
| cold load: first result | 0.6048 s | selftest input | `reports/speech/data/devops/bundles/tts-de-piper-thorsten-medium-fp32/loadtime-idle-cold.json` |
| fullcold load: ready (model loaded) | 0.6773 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-de-piper-thorsten-medium-fp32/loadtime-idle-fullcold.json` |
| fullcold load: first result | 0.8742 s | selftest input | `reports/speech/data/devops/bundles/tts-de-piper-thorsten-medium-fp32/loadtime-idle-fullcold.json` |

## Notes

- DEPRECATED (licence): fine-tuned from the research-licensed lessac voice; replaced by the Piper 1.5 bundle.

Offline check: `../offline_check.sh tts-de-piper-thorsten-medium-fp32`. Format and tools: `../README.md`.
