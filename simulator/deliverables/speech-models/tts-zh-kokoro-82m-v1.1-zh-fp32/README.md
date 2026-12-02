# tts-zh-kokoro-82m-v1.1-zh-fp32

TTS · language **zh (Mandarin; English words inside Chinese via the en lexicon)** · Kokoro-82M v1.1-zh (sherpa-onnx kokoro-multi-lang-v1_1 export), voice zf_001 · quant **fp32 (int8 export is slower and worse, see 04-quantization.md)** · CPU · 400.8 MiB on disk

## Run

```sh
cd deliverables/speech-models/tts-zh-kokoro-82m-v1.1-zh-fp32; P=../../../.venv/bin/python   # or any env with the packages below
$P run.py -o out.wav "Text to speak."
$P run.py --json --stdin -o outdir/ < lines.txt   # one wav per line
$P run.py --verify                   # sha256 of the weights
```

Weights: `/srv/llm/speech-bundles/tts-zh-kokoro-82m-v1.1-zh-fp32` (override `--weights DIR` or `$SPEECH_BUNDLES_ROOT`). Threads: 4 (`--threads`). Input: UTF-8 Chinese text; dates, numbers and phone numbers normalised by the bundled FSTs. Output: wav 24 kHz mono int16.

Runtime: `sherpa-offline-tts`, Python >=3.10, sherpa-onnx==2.0.2, numpy>=1.24.

## Licence

**Apache-2.0**. Kokoro-82M v1.1-zh by hexgrad, Apache License 2.0; ONNX export, lexicons and text-normalisation FSTs by the k2-fsa/sherpa-onnx project (Apache-2.0). jieba dict (MIT).

Note: No espeak-ng at runtime for Chinese (lexicon-based G2P); espeak-ng-data is shipped only for out-of-lexicon English words.

Source: https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_1.tar.bz2 (upstream https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh)

## Measured (this box: Ryzen AI MAX+ 395, CPU)

| metric | value | condition | raw data |
|---|---|---|---|
| warm load: ready (model loaded) | 0.8655 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-zh-kokoro-82m-v1.1-zh-fp32/loadtime-idle-warm.json` |
| warm load: first result | 1.4375 s | selftest input | `reports/speech/data/devops/bundles/tts-zh-kokoro-82m-v1.1-zh-fp32/loadtime-idle-warm.json` |
| peak RSS (whole process, selftest) | 634.9 MiB | loadtime sampler | `reports/speech/data/devops/bundles/tts-zh-kokoro-82m-v1.1-zh-fp32/loadtime-idle-warm.json` |
| cold load: ready (model loaded) | 0.9624 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-zh-kokoro-82m-v1.1-zh-fp32/loadtime-idle-cold.json` |
| cold load: first result | 1.558 s | selftest input | `reports/speech/data/devops/bundles/tts-zh-kokoro-82m-v1.1-zh-fp32/loadtime-idle-cold.json` |
| fullcold load: ready (model loaded) | 1.1432 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/tts-zh-kokoro-82m-v1.1-zh-fp32/loadtime-idle-fullcold.json` |
| fullcold load: first result | 1.7335 s | selftest input | `reports/speech/data/devops/bundles/tts-zh-kokoro-82m-v1.1-zh-fp32/loadtime-idle-fullcold.json` |

Offline check: `../offline_check.sh tts-zh-kokoro-82m-v1.1-zh-fp32`. Format and tools: `../README.md`.
