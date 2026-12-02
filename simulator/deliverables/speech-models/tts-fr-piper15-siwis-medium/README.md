# tts-fr-piper15-siwis-medium

TTS · language **fr** · Piper 1.5 VITS fr_FR-siwis-medium (rhasspy/piper-voices retrain) · quant **fp32** · CPU · 60.3 MiB on disk

## Run

```sh
cd deliverables/speech-models/tts-fr-piper15-siwis-medium; P=../../../.venv/bin/python   # or any env with the packages below
$P run.py -o out.wav "Text to speak."
$P run.py --json --stdin -o outdir/ < lines.txt   # one wav per line
$P run.py --verify                   # sha256 of the weights
```

Weights: `/srv/llm/speech-bundles/tts-fr-piper15-siwis-medium` (override `--weights DIR` or `$SPEECH_BUNDLES_ROOT`). Threads: 4 (`--threads`). Input: UTF-8 text (caller normalises numbers, dates, currency). Output: wav 22.05 kHz mono int16.

Runtime: `piper15`, Python >=3.10, onnxruntime==1.32.0, phonemizer==3.6.0, espeakng-loader==0.2.4, numpy>=1.24.

## Licence

**CC-BY-4.0**. Piper 1.5 voice fr_FR siwis (medium): SIWIS French speech synthesis database, University of Edinburgh (CC BY 4.0); fine-tuned from the hifi_tts_92 base model (Hi-Fi TTS reader 92, Cori Samuel; Hi-Fi TTS dataset CC BY 4.0); Piper voices by the Open Home Foundation / rhasspy.

Note: Runtime G2P is espeak-ng (GPL-3.0-or-later) via phonemizer + espeakng-loader: legal review (07 §5). The Piper runtime itself (piper1-gpl) is NOT used: the bundle runner has its own frontend (no GPL Piper code).

Source: https://huggingface.co/rhasspy/piper-voices (piper 1.5 fr_FR-siwis-medium)

## Measured (this box: Ryzen AI MAX+ 395, CPU)

| metric | value | condition | raw data |
|---|---|---|---|
| warm load: ready (model loaded) | 0.2972 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-fr-piper15-siwis-medium/loadtime-idle-warm.json` |
| warm load: first result | 0.361 s | selftest input | `reports/speech/data/devops/bundles/tts-fr-piper15-siwis-medium/loadtime-idle-warm.json` |
| peak RSS (whole process, selftest) | 182.6 MiB | loadtime sampler | `reports/speech/data/devops/bundles/tts-fr-piper15-siwis-medium/loadtime-idle-warm.json` |
| cold load: ready (model loaded) | 0.3037 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-fr-piper15-siwis-medium/loadtime-idle-cold.json` |
| cold load: first result | 0.3719 s | selftest input | `reports/speech/data/devops/bundles/tts-fr-piper15-siwis-medium/loadtime-idle-cold.json` |
| fullcold load: ready (model loaded) | 0.4432 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-fr-piper15-siwis-medium/loadtime-idle-fullcold.json` |
| fullcold load: first result | 0.5116 s | selftest input | `reports/speech/data/devops/bundles/tts-fr-piper15-siwis-medium/loadtime-idle-fullcold.json` |
| TTFA p50 (whole reply) tts-smoke-fr | 0.0332 s | idle, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=piper15-fr-siwis, lang=fr, texts=tts-smoke-fr, threads=4, condition=idle)` |
| TTFA p50 (whole reply) tts-smoke-fr | 0.0727 s | llm-decode, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=piper15-fr-siwis, lang=fr, texts=tts-smoke-fr, threads=4, condition=llm-decode)` |
| RTF p50 tts-smoke-fr | 0.0119  | idle, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=piper15-fr-siwis, lang=fr, texts=tts-smoke-fr, threads=4, condition=idle)` |
| round-trip WER tts-smoke-fr | 23.44 % | idle, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=piper15-fr-siwis, lang=fr, texts=tts-smoke-fr, threads=4, condition=idle)` |
| UTMOS tts-smoke-fr | 3.43  | idle, 4 thr (tts 07) | `reports/speech/data/tts/tts_runs.csv (cand=piper15-fr-siwis, lang=fr, texts=tts-smoke-fr, threads=4, condition=idle)` |

Offline check: `../offline_check.sh tts-fr-piper15-siwis-medium`. Format and tools: `../README.md`.
