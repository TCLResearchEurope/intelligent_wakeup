# tts-en-kokoro-82m-v1.0-int8

TTS · language **en** · Kokoro-82M v1.0 (onnx-community ONNX export), voice af_heart · quant **int8 dynamic, ORT-optimised graph + external weights ("optext", mlq 04 v2); load with graph optimisations off** · CPU · 114.8 MiB on disk

## Run

```sh
cd deliverables/speech-models/tts-en-kokoro-82m-v1.0-int8; P=../../../.venv/bin/python   # or any env with the packages below
$P run.py -o out.wav "Text to speak."
$P run.py --json --stdin -o outdir/ < lines.txt   # one wav per line
$P run.py --verify                   # sha256 of the weights
```

Weights: `/srv/llm/speech-bundles/tts-en-kokoro-82m-v1.0-int8` (override `--weights DIR` or `$SPEECH_BUNDLES_ROOT`). Threads: 4 (`--threads`). Input: UTF-8 text (caller normalises numbers, dates, currency; reference normaliser: voice_runtime/tts.py clean_for_speech). Output: wav 24 kHz mono int16.

Runtime: `kokoro-onnx`, Python >=3.10, kokoro-onnx==0.6.1, onnxruntime==1.32.0, espeakng-loader==0.2.4, phonemizer==3.6.0, numpy>=1.24.

## Licence

**Apache-2.0**. Kokoro-82M by hexgrad, Apache License 2.0; ONNX export by onnx-community (Apache-2.0); voices-v1.0.bin packaged by kokoro-onnx (MIT).

Note: Runtime G2P is espeak-ng (GPL-3.0-or-later), loaded by kokoro-onnx via phonemizer + espeakng-loader (shared library, separate process-level component). Flag for BU legal review; sherpa-onnx Kokoro with lexicons avoids espeak for EN but drops out-of-lexicon words.

Source: derived from https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/onnx/model_quantized.onnx (graph-optimised by mlq, 04-quantization.md v2) (upstream https://huggingface.co/hexgrad/Kokoro-82M)

## Measured (this box: Ryzen AI MAX+ 395, CPU)

| metric | value | condition | raw data |
|---|---|---|---|
| warm load: ready (model loaded) | 0.1852 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-en-kokoro-82m-v1.0-int8/loadtime-idle-warm.json` |
| warm load: first result | 0.6619 s | selftest input | `reports/speech/data/devops/bundles/tts-en-kokoro-82m-v1.0-int8/loadtime-idle-warm.json` |
| peak RSS (whole process, selftest) | 264.4 MiB | loadtime sampler | `reports/speech/data/devops/bundles/tts-en-kokoro-82m-v1.0-int8/loadtime-idle-warm.json` |
| cold load: ready (model loaded) | 0.2085 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-en-kokoro-82m-v1.0-int8/loadtime-idle-cold.json` |
| cold load: first result | 0.7091 s | selftest input | `reports/speech/data/devops/bundles/tts-en-kokoro-82m-v1.0-int8/loadtime-idle-cold.json` |
| fullcold load: ready (model loaded) | 0.4403 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-en-kokoro-82m-v1.0-int8/loadtime-idle-fullcold.json` |
| fullcold load: first result | 0.9876 s | selftest input | `reports/speech/data/devops/bundles/tts-en-kokoro-82m-v1.0-int8/loadtime-idle-fullcold.json` |
| TTFA p50 smoke_en | 0.3682 s | idle, 4 thr | `reports/speech/data/mlq/tts_runs.csv (tag=kk-int8dyn-t4, condition=idle)` |
| TTFA p50 smoke_en | 0.8321 s | LLM decoding, 4 thr | `reports/speech/data/mlq/tts_runs.csv (tag=kk-int8dyn-t4, condition=llm-decode)` |
| round-trip WER smoke_en | 8.79 % | Parakeet v2 ASR | `reports/speech/data/mlq/tts_runs.csv (tag=kk-int8dyn-t4, condition=idle)` |
| UTMOS smoke_en | 4.47  | UTMOS22 strong | `reports/speech/data/mlq/tts_runs.csv (tag=kk-int8dyn-t4, condition=idle)` |

ONNX Runtime: int8dyn-optextdata.onnx(.data) were saved by ONNX Runtime 1.32.0 (ORT_ENABLE_EXTENDED, external data); load only with the same ORT version and GraphOptimizationLevel.ORT_DISABLE_ALL (done by the runner). Regenerate from model_quantized.onnx with speech_eval/quant/ort_variants.py optimize --level extended --ext on upgrades.

Offline check: `../offline_check.sh tts-en-kokoro-82m-v1.0-int8`. Format and tools: `../README.md`.
