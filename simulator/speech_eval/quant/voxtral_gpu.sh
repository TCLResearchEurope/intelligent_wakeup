#!/bin/sh
# Voxtral GGUF variants on the iGPU (and CPU): frees GTT by stopping voice-runtime (its own Voxtral
# worker) and the omni server, runs the variant list on the given sets, then restores the baseline.
# Caller holds the bench lock (batch.sh). usage: speech_eval/quant/voxtral_gpu.sh <variants.txt> <set>...
set -u
SIM=/home/tcl/projects/intelligent_wakeup-sim; V=$1; shift
cd "$SIM"; export SVC_WHO=mlq SWEEP_NOLOCK=1
scripts/speech/svc.sh stop voice; scripts/speech/svc.sh stop omni
for s in "$@"; do speech_eval/quant/sweep_asr.sh "$V" "$s" "${LIMIT:-0}" idle; done
scripts/speech/svc.sh restore-baseline
