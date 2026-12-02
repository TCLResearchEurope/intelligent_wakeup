# asr-multi-parakeet-tdt-0.6b-v3-i8mm-dictation

ASR · language **multi: en, de, fr + 22 more European languages (bg hr cs da nl et fi el hu it lv lt mt pl pt ro sk sl es sv ru uk); no zh** · NVIDIA Parakeet-TDT 0.6B v3 (encoder re-quantised by the team, decoder/joiner from the sherpa-onnx int8 release) · quant **int8 "i8mm" (MatMul int8, all Conv fp32), ORT-optimised graph + external weights ("optext")** · CPU · 857.2 MiB on disk

## Run

```sh
cd deliverables/speech-models/asr-multi-parakeet-tdt-0.6b-v3-i8mm-dictation; P=../../../.venv/bin/python   # or any env with the packages below
$P run.py in.wav                      # -> text
$P run.py --long --partials talk.wav  # dictation, VAD chunks, partial text on stderr
$P run.py --json --stdin < wavs.txt   # stay loaded, JSON per file
$P run.py --verify                   # sha256 of the weights
```

Weights: `/srv/llm/speech-bundles/asr-multi-parakeet-tdt-0.6b-v3-i8mm-dictation` (override `--weights DIR` or `$SPEECH_BUNDLES_ROOT`). Threads: 4 (`--threads`). Input: wav, any rate (resampled to 16 kHz mono); language is detected by the model (no language argument). Output: text with punctuation and casing.

Runtime: `sherpa-offline-asr`, Python >=3.10, sherpa-onnx==2.0.2, onnxruntime (generator of the optext encoder)==1.32.0, numpy>=1.24.

## Licence

**CC-BY-4.0**. Parakeet-TDT 0.6B v3 by NVIDIA, licensed under CC BY 4.0; ONNX export by k2-fsa/sherpa-onnx (Apache-2.0); encoder modified (re-quantised, graph-optimised) by the Intelligent Wakeup Sim speech team - CC BY 4.0 requires indicating the modification. Silero VAD by Silero Team, MIT.

Source: derived: encoder from https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3.tar.bz2 (fp32) re-quantised by mlq (04-quantization.md v2); decoder/joiner/tokens from the sherpa-onnx int8 release (upstream https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)

## Measured (this box: Ryzen AI MAX+ 395, CPU)

| metric | value | condition | raw data |
|---|---|---|---|
| warm load: ready (model loaded) | 0.5743 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/asr-multi-parakeet-tdt-0.6b-v3-i8mm-dictation/loadtime-idle-warm.json` |
| warm load: first result | 0.6275 s | selftest input | `reports/speech/data/devops/bundles/asr-multi-parakeet-tdt-0.6b-v3-i8mm-dictation/loadtime-idle-warm.json` |
| peak RSS (whole process, selftest) | 860.6 MiB | loadtime sampler | `reports/speech/data/devops/bundles/asr-multi-parakeet-tdt-0.6b-v3-i8mm-dictation/loadtime-idle-warm.json` |
| cold load: ready (model loaded) | 0.6906 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/asr-multi-parakeet-tdt-0.6b-v3-i8mm-dictation/loadtime-idle-cold.json` |
| cold load: first result | 0.822 s | selftest input | `reports/speech/data/devops/bundles/asr-multi-parakeet-tdt-0.6b-v3-i8mm-dictation/loadtime-idle-cold.json` |
| fullcold load: ready (model loaded) | 0.7491 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/asr-multi-parakeet-tdt-0.6b-v3-i8mm-dictation/loadtime-idle-fullcold.json` |
| fullcold load: first result | 0.8802 s | selftest input | `reports/speech/data/devops/bundles/asr-multi-parakeet-tdt-0.6b-v3-i8mm-dictation/loadtime-idle-fullcold.json` |
| WER smoke-en | 5.45 % | idle, 4 thr (i8mm, same graph) | `reports/speech/data/mlq/asr_runs.csv (set=smoke-en, tag=p2-pk3-i8mm-t4)` |
| WER short-de | 5.15 % | idle, 4 thr | `reports/speech/data/mlq/asr_runs.csv (set=short-de, tag=p2-pk3-i8mm-t4)` |
| WER short-fr | 5.9 % | idle, 4 thr | `reports/speech/data/mlq/asr_runs.csv (set=short-fr, tag=p2-pk3-i8mm-t4)` |
| segment decode p50 short-de | 95.287 ms | idle, 4 thr | `reports/speech/data/mlq/asr_runs.csv (set=short-de, tag=p2-pk3-i8mm-t4)` |

ONNX Runtime: Encoder saved by ONNX Runtime 1.32.0 (mlq env /srv/llm/envs/mlq-quant) as an optimised graph (ORT_ENABLE_EXTENDED) with page-aligned external weights; loaded through sherpa-onnx 2.0.2 (its bundled libonnxruntime), verified by mlq and by this bundle's selftest/offline check. Regenerate on any ORT/sherpa upgrade: speech_eval/quant/ort_variants.py optimize --level extended --ext (source: /srv/llm/models/mlq-p2/parakeet-v3-i8pw/ resp. -i8mm/). sherpa-onnx cannot switch graph optimisation off; mlq measured that re-optimising the saved graph at load is cheap (load 0.62 s warm).

## Notes

- Dictation variant: 1.7x faster decode than i8pw (RTF 0.014 vs 0.025, mlq) for +200 MiB (1001 MiB peak); same WER (5.45 / 5.15 / 5.90).
- Do not swap the encoder for another ORT version without regenerating it (see runtime.ort_note).

Offline check: `../offline_check.sh asr-multi-parakeet-tdt-0.6b-v3-i8mm-dictation`. Format and tools: `../README.md`.
