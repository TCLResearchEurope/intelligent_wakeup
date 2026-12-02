# asr-de-fastconformer-hybrid-large-pc-int8

ASR · language **de** · NVIDIA STT De FastConformer Hybrid Transducer-CTC Large P&C (transducer head, sherpa-onnx export) · quant **int8** · CPU · 130.9 MiB on disk

## Run

```sh
cd deliverables/speech-models/asr-de-fastconformer-hybrid-large-pc-int8; P=../../../.venv/bin/python   # or any env with the packages below
$P run.py in.wav                      # -> text
$P run.py --long --partials talk.wav  # dictation, VAD chunks, partial text on stderr
$P run.py --json --stdin < wavs.txt   # stay loaded, JSON per file
$P run.py --verify                   # sha256 of the weights
```

Weights: `/srv/llm/speech-bundles/asr-de-fastconformer-hybrid-large-pc-int8` (override `--weights DIR` or `$SPEECH_BUNDLES_ROOT`). Threads: 4 (`--threads`). Input: wav, any rate (resampled to 16 kHz mono); language is detected by the model (no language argument). Output: text with punctuation and casing.

Runtime: `sherpa-offline-asr`, Python >=3.10, sherpa-onnx==2.0.2, numpy>=1.24.

## Licence

**CC-BY-4.0**. STT De FastConformer Hybrid Large P&C by NVIDIA, licensed under CC BY 4.0. ONNX export by the k2-fsa/sherpa-onnx project (Apache-2.0). Silero VAD (silero_vad.onnx) by Silero Team, MIT licence.

Source: https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-transducer-stt_de_fastconformer_hybrid_large_pc-int8.tar.bz2 (upstream https://huggingface.co/nvidia/stt_de_fastconformer_hybrid_large_pc)

## Measured (this box: Ryzen AI MAX+ 395, CPU)

| metric | value | condition | raw data |
|---|---|---|---|
| warm load: ready (model loaded) | 0.5473 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/asr-de-fastconformer-hybrid-large-pc-int8/loadtime-idle-warm.json` |
| warm load: first result | 0.5812 s | selftest input | `reports/speech/data/devops/bundles/asr-de-fastconformer-hybrid-large-pc-int8/loadtime-idle-warm.json` |
| peak RSS (whole process, selftest) | 224.9 MiB | loadtime sampler | `reports/speech/data/devops/bundles/asr-de-fastconformer-hybrid-large-pc-int8/loadtime-idle-warm.json` |
| cold load: ready (model loaded) | 0.6205 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/asr-de-fastconformer-hybrid-large-pc-int8/loadtime-idle-cold.json` |
| cold load: first result | 0.6539 s | selftest input | `reports/speech/data/devops/bundles/asr-de-fastconformer-hybrid-large-pc-int8/loadtime-idle-cold.json` |
| fullcold load: ready (model loaded) | 0.7037 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/asr-de-fastconformer-hybrid-large-pc-int8/loadtime-idle-fullcold.json` |
| fullcold load: first result | 0.7423 s | selftest input | `reports/speech/data/devops/bundles/asr-de-fastconformer-hybrid-large-pc-int8/loadtime-idle-fullcold.json` |
| WER short-de | 6.96 % | idle, 4 thr | `reports/speech/data/asr/phase2/p2_asr_runs.csv (set=short-de, model=fc-de-pc)` |
| WER cmd-de | 4.33 % | idle, 4 thr | `reports/speech/data/asr/phase2/p2_asr_runs.csv (set=cmd-de, model=fc-de-pc)` |
| PTT latency p50 short-de | 66.0 ms | idle, 4 thr | `reports/speech/data/asr/phase2/p2_asr_runs.csv (set=short-de, model=fc-de-pc)` |

Offline check: `../offline_check.sh asr-de-fastconformer-hybrid-large-pc-int8`. Format and tools: `../README.md`.
