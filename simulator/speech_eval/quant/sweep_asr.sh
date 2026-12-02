#!/bin/sh
# ASR quantization / device sweep through asr's harness (aibox-speech-bench) with mlq's engines.
# Each line of the variant file:  <tag> <engine> <model> [provider] [threads] [lang]
# usage: speech_eval/quant/sweep_asr.sh <variants.txt> <set> <limit> <condition> [mode]
# Takes the bench lock per variant (so other teammates can interleave); SWEEP_NOLOCK=1 when the caller
# already holds it (e.g. around a service stop/start). Results land in
# /srv/llm/benchmarks/asr/runs/<set>/...; collect them with speech_eval/quant/collect.py.
set -u
VARS=$1; SET=$2; LIMIT=$3; COND=$4; MODE=${5:-segment}
SIM=/home/tcl/projects/intelligent_wakeup-sim
cd /home/tcl/projects/aibox-speech-bench || exit 1
grep -v '^#' "$VARS" | while read -r tag eng model prov thr lang; do
  [ -n "$tag" ] || continue
  [ -n "${ONLY:-}" ] && [ "$tag" != "$ONLY" ] && continue   # run a single variant
  set -- -e "$eng" -s "$SET" --limit "$LIMIT" -m "$MODE" --tag "$tag" --condition "$COND"
  envs=""
  if [ "$eng" = voxtral ]; then   # model column = generated config (speech_eval/quant/mkconfig.py), provider = ggml backend
    set -- "$@" --config "$model"
    [ -n "${prov:-}" ] && [ "$prov" != - ] && envs="TRANSCRIBE_BACKEND=$prov"
  else
    set -- "$@" --model "$model"
    [ -n "${prov:-}" ] && [ "$prov" != - ] && set -- "$@" --provider "$prov"
  fi
  [ -n "${thr:-}" ] && [ "$thr" != - ] && set -- "$@" --threads "$thr"
  [ -n "${lang:-}" ] && [ "$lang" != - ] && set -- "$@" --lang "$lang"
  echo "== $(date -Is) $tag $*"
  LOCK="flock $SIM/logs/speech-team/bench.lock"; [ -n "${SWEEP_NOLOCK:-}" ] && LOCK=""   # caller already holds it
  $LOCK env $envs ${SWEEP_WRAP:-} uv run python "$SIM/speech_eval/quant/asr_run.py" run "$@" 2>&1 \
    | grep -E '^\{|WER|CER|Error|error|Traceback' | tail -4
done
