# tts-de-piper15-thorsten-medium

TTS · language **de** · Piper 1.5 VITS de_DE-thorsten-medium (rhasspy/piper-voices retrain) · quant **fp32** · CPU · 60.3 MiB on disk

## Run

```sh
cd deliverables/speech-models/tts-de-piper15-thorsten-medium; P=../../../.venv/bin/python   # or any env with the packages below
$P run.py -o out.wav "Text to speak."
$P run.py --json --stdin -o outdir/ < lines.txt   # one wav per line
$P run.py --verify                   # sha256 of the weights
```

Weights: `/srv/llm/speech-bundles/tts-de-piper15-thorsten-medium` (override `--weights DIR` or `$SPEECH_BUNDLES_ROOT`). Threads: 4 (`--threads`). Input: UTF-8 text (caller normalises numbers, dates, currency). Output: wav 22.05 kHz mono int16.

Runtime: `piper15`, Python >=3.10, onnxruntime==1.32.0, phonemizer==3.6.0, espeakng-loader==0.2.4, numpy>=1.24.

## Licence

**CC0-1.0**. Piper 1.5 voice de_DE thorsten (medium): Thorsten-Voice dataset by Thorsten Mueller (CC0), fine-tuned from the rdh base model (CC0); Piper voices by the Open Home Foundation / rhasspy.

Note: Runtime G2P is espeak-ng (GPL-3.0-or-later) via phonemizer + espeakng-loader: legal review (07 §5). The Piper runtime itself (piper1-gpl) is NOT used: the bundle runner has its own frontend (no GPL Piper code).

Source: https://huggingface.co/rhasspy/piper-voices (piper 1.5 de_DE-thorsten-medium)

## Measured (this box: Ryzen AI MAX+ 395, CPU)

| metric | value | condition | raw data |
|---|---|---|---|
| warm load: ready (model loaded) | 0.2684 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-de-piper15-thorsten-medium/loadtime-idle-warm.json` |
| warm load: first result | 0.3269 s | selftest input | `reports/speech/data/devops/bundles/tts-de-piper15-thorsten-medium/loadtime-idle-warm.json` |
| peak RSS (whole process, selftest) | 163.3 MiB | loadtime sampler | `reports/speech/data/devops/bundles/tts-de-piper15-thorsten-medium/loadtime-idle-warm.json` |
| cold load: ready (model loaded) | 0.2977 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-de-piper15-thorsten-medium/loadtime-idle-cold.json` |
| cold load: first result | 0.3596 s | selftest input | `reports/speech/data/devops/bundles/tts-de-piper15-thorsten-medium/loadtime-idle-cold.json` |
| fullcold load: ready (model loaded) | 0.5228 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-de-piper15-thorsten-medium/loadtime-idle-fullcold.json` |
| fullcold load: first result | 0.5863 s | selftest input | `reports/speech/data/devops/bundles/tts-de-piper15-thorsten-medium/loadtime-idle-fullcold.json` |
| TTFA p50 (whole reply) tts-smoke-de | 0.0319 s | idle, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=piper15-de-thorsten, lang=de, texts=tts-smoke-de, threads=4, condition=idle)` |
| TTFA p50 (whole reply) tts-smoke-de | 0.0689 s | llm-decode, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=piper15-de-thorsten, lang=de, texts=tts-smoke-de, threads=4, condition=llm-decode)` |
| RTF p50 tts-smoke-de | 0.0122  | idle, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=piper15-de-thorsten, lang=de, texts=tts-smoke-de, threads=4, condition=idle)` |
| round-trip WER tts-smoke-de | 25.0 % | idle, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=piper15-de-thorsten, lang=de, texts=tts-smoke-de, threads=4, condition=idle)` |
| UTMOS tts-smoke-de | 3.451  | idle, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=piper15-de-thorsten, lang=de, texts=tts-smoke-de, threads=4, condition=idle)` |

Offline check: `../offline_check.sh tts-de-piper15-thorsten-medium`. Format and tools: `../README.md`.
