#!/usr/bin/env bash
# Sustained-operation (soak) test. Owner: devops.
#   speech_eval/soak/soak.sh <name> <hours> [speech_loop args...]
# Example (CPU cascade, Parakeet 4 thr + Kokoro 4 thr, real time, LLM decoding the whole time):
#   speech_eval/soak/soak.sh cascade_cpu 2 --asr parakeet --asr-threads 4 --tts kokoro --tts-threads 4 \
#       --audio /srv/llm/benchmarks/speech/<long-form list or dir>
# Env: LOCK=bench|soak (default bench: holds logs/speech-team/bench.lock for the whole run - only when the team
#      agreed on the window), LLM=decode|mixed|none (default mixed), PIN=<cpu list> for the speech process.
# Runs, all for <hours>:
#   * speech_loop.py at real time (ASR every utterance + TTS of every transcript), JSONL per utterance
#   * llm_load.py (Flash-Next on gufo), JSONL per request
#   * memsample.py --services every 5 s (system + gufo/omni/voice/stt + the speech process)
#   * every 60 s: svc.sh health + dmesg tail for amdgpu/amdxdna errors
# Output: reports/speech/data/devops/soak/<name>/ ; summarise with speech_eval/soak/soak_report.py <dir>
set -uo pipefail
ROOT=/home/tcl/projects/intelligent_wakeup-sim
NAME="$1"; HOURS="$2"; shift 2
OUT="$ROOT/reports/speech/data/devops/soak/$NAME"; mkdir -p "$OUT"
SECS=$(python3 -c "print(int(float('$HOURS')*3600))")
LOCKF="$ROOT/logs/speech-team/${LOCK:-bench}.lock"
LLM="${LLM:-mixed}"
PIN_ARGS=(); [[ -n "${PIN:-}" ]] && PIN_ARGS=(--affinity "$PIN")
export SVC_WHO=devops
printf '%s\n' "$@" > "$OUT/args.txt"
[[ "${LOCK:-bench}" == none ]] && exec "$ROOT/speech_eval/soak/soak_run.sh" "$OUT" "$SECS" "$LLM" "${PIN_ARGS[@]}" -- "$@" < /dev/null   # caller holds the lock
exec flock "$LOCKF" "$ROOT/speech_eval/soak/soak_run.sh" "$OUT" "$SECS" "$LLM" "${PIN_ARGS[@]}" -- "$@" < /dev/null
