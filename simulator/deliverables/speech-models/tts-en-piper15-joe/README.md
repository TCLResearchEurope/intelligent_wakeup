# tts-en-piper15-joe

TTS · language **en** · Piper 1.5 VITS en_US-joe-medium (rhasspy/piper-voices retrain) · quant **fp32** · CPU · 60.3 MiB on disk

## Run

```sh
cd deliverables/speech-models/tts-en-piper15-joe; P=../../../.venv/bin/python   # or any env with the packages below
$P run.py -o out.wav "Text to speak."
$P run.py --json --stdin -o outdir/ < lines.txt   # one wav per line
$P run.py --verify                   # sha256 of the weights
```

Weights: `/srv/llm/speech-bundles/tts-en-piper15-joe` (override `--weights DIR` or `$SPEECH_BUNDLES_ROOT`). Threads: 4 (`--threads`). Input: UTF-8 text (caller normalises numbers, dates, currency). Output: wav 22.05 kHz mono int16.

Runtime: `piper15`, Python >=3.10, onnxruntime==1.32.0, phonemizer==3.6.0, espeakng-loader==0.2.4, numpy>=1.24.

## Licence

**CC0-1.0**. Piper 1.5 voice en_US joe (medium): OHF voice-datasets (CC0), fine-tuned from the rdh base model (CC0); Piper voices by the Open Home Foundation / rhasspy.

Note: Runtime G2P is espeak-ng (GPL-3.0-or-later) via phonemizer + espeakng-loader: legal review (07 §5). The Piper runtime itself (piper1-gpl) is NOT used: the bundle runner has its own frontend (no GPL Piper code).

Source: https://huggingface.co/rhasspy/piper-voices (piper 1.5 en_US-joe-medium)

## Measured (this box: Ryzen AI MAX+ 395, CPU)

| metric | value | condition | raw data |
|---|---|---|---|
| warm load: ready (model loaded) | 0.2883 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-en-piper15-joe/loadtime-idle-warm.json` |
| warm load: first result | 0.365 s | selftest input | `reports/speech/data/devops/bundles/tts-en-piper15-joe/loadtime-idle-warm.json` |
| peak RSS (whole process, selftest) | 187.1 MiB | loadtime sampler | `reports/speech/data/devops/bundles/tts-en-piper15-joe/loadtime-idle-warm.json` |
| cold load: ready (model loaded) | 0.2949 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-en-piper15-joe/loadtime-idle-cold.json` |
| cold load: first result | 0.3699 s | selftest input | `reports/speech/data/devops/bundles/tts-en-piper15-joe/loadtime-idle-cold.json` |
| fullcold load: ready (model loaded) | 0.4286 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-en-piper15-joe/loadtime-idle-fullcold.json` |
| fullcold load: first result | 0.5111 s | selftest input | `reports/speech/data/devops/bundles/tts-en-piper15-joe/loadtime-idle-fullcold.json` |
| TTFA p50 (whole reply) tts-smoke-en | 0.0467 s | idle, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=piper15-en-joe, lang=en, texts=tts-smoke-en, threads=4, condition=idle)` |
| TTFA p50 (whole reply) tts-smoke-en | 0.0995 s | llm-decode, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=piper15-en-joe, lang=en, texts=tts-smoke-en, threads=4, condition=llm-decode)` |
| RTF p50 tts-smoke-en | 0.0119  | idle, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=piper15-en-joe, lang=en, texts=tts-smoke-en, threads=4, condition=idle)` |
| round-trip WER tts-smoke-en | 8.9 % | idle, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=piper15-en-joe, lang=en, texts=tts-smoke-en, threads=4, condition=idle)` |
| UTMOS tts-smoke-en | 4.131  | idle, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=piper15-en-joe, lang=en, texts=tts-smoke-en, threads=4, condition=idle)` |

Offline check: `../offline_check.sh tts-en-piper15-joe`. Format and tools: `../README.md`.
