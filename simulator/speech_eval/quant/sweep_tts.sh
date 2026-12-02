#!/bin/sh
# TTS quantization / threads sweep through asr's tts_bench (aibox-speech-bench), one bench lock per variant.
# Variant line:  <tag> <engine> <model> <threads> <lang> <voice> <texts>
# usage: speech_eval/quant/sweep_tts.sh <variants.txt> <condition>
set -u
VARS=$1; COND=$2
SIM=/home/tcl/projects/intelligent_wakeup-sim
cd /home/tcl/projects/aibox-speech-bench || exit 1
grep -v '^#' "$VARS" | while read -r tag eng model thr lang voice texts; do
  [ -n "$tag" ] || continue
  [ -n "${ONLY:-}" ] && [ "$tag" != "$ONLY" ] && continue   # run a single variant
  set -- -e "$eng" --model "$model" -t "$texts" --tag "$tag" --condition "$COND"
  [ "$thr" != - ] && set -- "$@" --threads "$thr"
  [ "$lang" != - ] && set -- "$@" --lang "$lang"
  [ "$voice" != - ] && set -- "$@" --voice "$voice"
  echo "== $(date -Is) $tag $*"
  LOCK="flock $SIM/logs/speech-team/bench.lock"; [ -n "${SWEEP_NOLOCK:-}" ] && LOCK=""
  $LOCK uv run python -m tts_bench run "$@" 2>&1 | grep -vE "^\s*$" | tail -3
done
