#!/bin/sh
# sherpa-onnx C++ CLI (v2.0.2 linux-x64-shared, no Python) one-shot decode, cold/warm via devops' loadtime.py.
# usage (under bench.lock): speech_eval/quant/cpp_load.sh <tag> <model-dir> [threads]
set -eu
SIM=/home/tcl/projects/intelligent_wakeup-sim; TAG=$1; D=$2; T=${3:-4}
B=/srv/llm/envs/sherpa-cpp-2.0.2/sherpa-onnx-v2.0.2-linux-x64-shared
WAV=/srv/llm/benchmarks/speech/audio/ls-test-clean/1089-134686-0000.wav
OUT=$SIM/reports/speech/data/mlq/phase2/load
python3 $SIM/scripts/speech/loadtime.py --cold 3 --warm 3 --evict "$D" --result '"text"' --label "cpp $TAG" \
  --json "$OUT/cpp-$TAG.json" -- $B/bin/sherpa-onnx-offline --encoder=$D/encoder.int8.onnx --decoder=$D/decoder.int8.onnx \
  --joiner=$D/joiner.int8.onnx --tokens=$D/tokens.txt --model-type=nemo_transducer --num-threads=$T $WAV
