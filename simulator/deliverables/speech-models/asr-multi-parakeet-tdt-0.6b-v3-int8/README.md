# asr-multi-parakeet-tdt-0.6b-v3-int8

ASR · language **multi: en, de, fr + 22 more European languages (bg hr cs da nl et fi el hu it lv lt mt pl pt ro sk sl es sv ru uk); no zh** · NVIDIA Parakeet-TDT 0.6B v3 (encoder re-quantised by the team, decoder/joiner from the sherpa-onnx int8 release) · quant **int8 "i8pw" (MatMul + pointwise Conv int8, 24 depthwise Convs + pre-encode fp32; mlq re-quantisation from the fp32 encoder), ORT-optimised graph + external page-aligned weights ("optext")** · CPU · 653.3 MiB on disk

## Run

```sh
cd deliverables/speech-models/asr-multi-parakeet-tdt-0.6b-v3-int8; P=../../../.venv/bin/python   # or any env with the packages below
$P run.py in.wav                      # -> text
$P run.py --long --partials talk.wav  # dictation, VAD chunks, partial text on stderr
$P run.py --json --stdin < wavs.txt   # stay loaded, JSON per file
$P run.py --verify                   # sha256 of the weights
```

Weights: `/srv/llm/speech-bundles/asr-multi-parakeet-tdt-0.6b-v3-int8` (override `--weights DIR` or `$SPEECH_BUNDLES_ROOT`). Threads: 4 (`--threads`). Input: wav, any rate (resampled to 16 kHz mono); language is detected by the model (no language argument). Output: text with punctuation and casing.

Runtime: `sherpa-offline-asr`, Python >=3.10, sherpa-onnx==2.0.2, onnxruntime (generator of the optext encoder)==1.32.0, numpy>=1.24.

## Licence

**CC-BY-4.0**. Parakeet-TDT 0.6B v3 by NVIDIA, licensed under CC BY 4.0; ONNX export by k2-fsa/sherpa-onnx (Apache-2.0); encoder modified (re-quantised, graph-optimised) by the Intelligent Wakeup Sim speech team - CC BY 4.0 requires indicating the modification. Silero VAD by Silero Team, MIT.

Source: derived: encoder from https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3.tar.bz2 (fp32) re-quantised by mlq (04-quantization.md v2); decoder/joiner/tokens from the sherpa-onnx int8 release (upstream https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)

## Measured (this box: Ryzen AI MAX+ 395, CPU)

| metric | value | condition | raw data |
|---|---|---|---|
| warm load: ready (model loaded) | 0.6681 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/asr-multi-parakeet-tdt-0.6b-v3-int8/loadtime-idle-warm.json` |
| warm load: first result | 0.7521 s | selftest input | `reports/speech/data/devops/bundles/asr-multi-parakeet-tdt-0.6b-v3-int8/loadtime-idle-warm.json` |
| peak RSS (whole process, selftest) | 685.6 MiB | loadtime sampler | `reports/speech/data/devops/bundles/asr-multi-parakeet-tdt-0.6b-v3-int8/loadtime-idle-warm.json` |
| cold load: ready (model loaded) | 0.8966 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/asr-multi-parakeet-tdt-0.6b-v3-int8/loadtime-idle-cold.json` |
| cold load: first result | 1.0346 s | selftest input | `reports/speech/data/devops/bundles/asr-multi-parakeet-tdt-0.6b-v3-int8/loadtime-idle-cold.json` |
| fullcold load: ready (model loaded) | 0.8626 s | median of 5, LLM idle, recommended threads | `reports/speech/data/devops/bundles/asr-multi-parakeet-tdt-0.6b-v3-int8/loadtime-idle-fullcold.json` |
| fullcold load: first result | 0.9887 s | selftest input | `reports/speech/data/devops/bundles/asr-multi-parakeet-tdt-0.6b-v3-int8/loadtime-idle-fullcold.json` |
| WER smoke-en | 5.35 % | idle, 4 thr, optext file | `reports/speech/data/mlq/asr_runs.csv (set=smoke-en, tag=p2-pk3-i8pwopt-t4)` |
| WER short-de | 5.31 % | idle, 4 thr (i8pw, same graph) | `reports/speech/data/mlq/asr_runs.csv (set=short-de, tag=p2-pk3-i8pw-t4)` |
| WER short-fr | 5.86 % | idle, 4 thr (i8pw, same graph) | `reports/speech/data/mlq/asr_runs.csv (set=short-fr, tag=p2-pk3-i8pw-t4)` |
| segment decode p50 short-de | 182.403 ms | idle, 4 thr | `reports/speech/data/mlq/asr_runs.csv (set=short-de, tag=p2-pk3-i8pw-t4)` |

ONNX Runtime: Encoder saved by ONNX Runtime 1.32.0 (mlq env /srv/llm/envs/mlq-quant) as an optimised graph (ORT_ENABLE_EXTENDED) with page-aligned external weights; loaded through sherpa-onnx 2.0.2 (its bundled libonnxruntime), verified by mlq and by this bundle's selftest/offline check. Regenerate on any ORT/sherpa upgrade: speech_eval/quant/ort_variants.py optimize --level extended --ext (source: /srv/llm/models/mlq-p2/parakeet-v3-i8pw/ resp. -i8mm/). sherpa-onnx cannot switch graph optimisation off; mlq measured that re-optimising the saved graph at load is cheap (load 0.62 s warm).

## Notes

- Default EN/DE/FR pick (memory first): fp32-level WER (mlq smoke-en 5.35, short-de 5.31, short-fr 5.86 vs release int8 7.68 / 7.02 / 7.12), 798 MiB peak.
- Do not swap the encoder for another ORT version without regenerating it (see runtime.ort_note).

Offline check: `../offline_check.sh asr-multi-parakeet-tdt-0.6b-v3-int8`. Format and tools: `../README.md`.
