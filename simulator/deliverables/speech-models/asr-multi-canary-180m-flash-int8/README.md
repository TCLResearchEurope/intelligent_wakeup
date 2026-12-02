# asr-multi-canary-180m-flash-int8

ASR · language **multi: en, de, fr, es (language must be given: --lang en|de|fr|es)** · NVIDIA Canary-180M-Flash (AED, sherpa-onnx export) · quant **int8** · CPU · 198.5 MiB on disk

## Run

```sh
cd deliverables/speech-models/asr-multi-canary-180m-flash-int8; P=../../../.venv/bin/python   # or any env with the packages below
$P run.py in.wav                      # -> text
$P run.py --long --partials talk.wav  # dictation, VAD chunks, partial text on stderr
$P run.py --json --stdin < wavs.txt   # stay loaded, JSON per file
$P run.py --verify                   # sha256 of the weights
```

Weights: `/srv/llm/speech-bundles/asr-multi-canary-180m-flash-int8` (override `--weights DIR` or `$SPEECH_BUNDLES_ROOT`). Threads: 4 (`--threads`). Input: wav, any rate (resampled to 16 kHz mono); pass --lang (no auto language ID). Output: text with punctuation and casing.

Runtime: `sherpa-offline-asr`, Python >=3.10, sherpa-onnx==2.0.2, numpy>=1.24.

## Licence

**CC-BY-4.0**. Canary-180M-Flash by NVIDIA, licensed under CC BY 4.0. ONNX export by the k2-fsa/sherpa-onnx project (Apache-2.0). Silero VAD (silero_vad.onnx) by Silero Team, MIT licence.

Source: https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8.tar.bz2 (upstream https://huggingface.co/nvidia/canary-180m-flash)

## Measured (this box: Ryzen AI MAX+ 395, CPU)

| metric | value | condition | raw data |
|---|---|---|---|
| warm load: ready (model loaded) | 0.5917 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/asr-multi-canary-180m-flash-int8/loadtime-idle-warm.json` |
| warm load: first result | 0.7839 s | selftest input | `reports/speech/data/devops/bundles/asr-multi-canary-180m-flash-int8/loadtime-idle-warm.json` |
| peak RSS (whole process, selftest) | 332.5 MiB | loadtime sampler | `reports/speech/data/devops/bundles/asr-multi-canary-180m-flash-int8/loadtime-idle-warm.json` |
| cold load: ready (model loaded) | 0.6572 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/asr-multi-canary-180m-flash-int8/loadtime-idle-cold.json` |
| cold load: first result | 0.8495 s | selftest input | `reports/speech/data/devops/bundles/asr-multi-canary-180m-flash-int8/loadtime-idle-cold.json` |
| fullcold load: ready (model loaded) | 0.8243 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/asr-multi-canary-180m-flash-int8/loadtime-idle-fullcold.json` |
| fullcold load: first result | 1.0261 s | selftest input | `reports/speech/data/devops/bundles/asr-multi-canary-180m-flash-int8/loadtime-idle-fullcold.json` |
| WER short-de | 7.38 % | idle, 4 thr | `reports/speech/data/asr/phase2/p2_asr_runs.csv (set=short-de, model=canary180)` |
| WER cmd-de | 5.05 % | idle, 4 thr | `reports/speech/data/asr/phase2/p2_asr_runs.csv (set=cmd-de, model=canary180)` |
| WER short-fr | 8.79 % | idle, 4 thr | `reports/speech/data/asr/phase2/p2_asr_runs.csv (set=short-fr, model=canary180)` |
| WER cmd-fr | 8.07 % | idle, 4 thr | `reports/speech/data/asr/phase2/p2_asr_runs.csv (set=cmd-fr, model=canary180)` |
| PTT latency p50 short-de | 289.0 ms | idle, 4 thr | `reports/speech/data/asr/phase2/p2_asr_runs.csv (set=short-de, model=canary180)` |

Offline check: `../offline_check.sh asr-multi-canary-180m-flash-int8`. Format and tools: `../README.md`.
