#!/usr/bin/env bash
# Dictation soak with the LLM decoding in background (owner: devops). Holds the bench lock for the whole run.
#   speech_eval/soak/dictation_soak.sh <name> <minutes> <asr-bundle> [tts-bundle] [extra dictation_soak.py run args]
# Inputs: /srv/llm/speech-bundles/_soak-dict-ls-clean (made by `dictation_soak.py prep --out ...`; 87 LibriSpeech
# test-clean chapters, 5.6 h). LLM: scripts/speech/llm_load.py --mode decode (standard load). Services sampled by
# memsample.py --services every 10 s; svc.sh health + kernel log every 60 s.
# Output: reports/speech/data/devops/soak/<name>/ ; then: dictation_soak.py report <dir>
set -uo pipefail
ROOT=/home/tcl/projects/intelligent_wakeup-sim; cd "$ROOT"
NAME=$1; MIN=$2; ASRB=$3; TTSB=${4:-}; shift 3; [ $# -gt 0 ] && shift   # rest: extra run args
OUT=reports/speech/data/devops/soak/$NAME; mkdir -p "$OUT"
INPUTS=${INPUTS:-/srv/llm/speech-bundles/_soak-dict-ls-clean}
S=scripts/speech; PY=.venv/bin/python
inner() {
  export SVC_WHO=devops
  local SECS=$(( MIN * 60 + 60 ))
  printf '%s\tdevops\tsoak start %s (%s min, LLM decode load)\n' "$(date -Is)" "$NAME" "$MIN" >> logs/speech-team/services.log
  echo "start $(date -Is)" > "$OUT/run.log"; $S/svc.sh status >> "$OUT/run.log" 2>&1
  $S/llm_load.py --mode decode --duration "$SECS" --tag dictsoak --out "$OUT/llm.jsonl" --summary "$OUT/llm.summary.json" 2> "$OUT/llm.log" & LP=$!
  sleep 20
  $S/memsample.py --interval 10 --services --duration "$SECS" --csv "$OUT/services.csv" --summary "$OUT/services.json" 2> "$OUT/memsample.log" & MP=$!
  $PY speech_eval/soak/dictation_soak.py run --inputs "$INPUTS" --asr-bundle "$ASRB" ${TTSB:+--tts-bundle "$TTSB"} \
      --minutes "$MIN" --out "$OUT" "$@" > "$OUT/soak.log" 2>&1 & SP=$!
  local since; since=$(date '+%F %T')
  while kill -0 $SP 2>/dev/null; do
    sleep 60
    echo "$(date +%s) $($S/svc.sh health 2>&1 | tr '\n' ' ')" >> "$OUT/health.log"
    journalctl -k --since "$since" --no-pager 2>/dev/null | grep -iE "amdgpu|amdxdna|oom|hung|segfault|gpu reset|ring .* timeout" >> "$OUT/dmesg.log"
    since=$(date '+%F %T')
  done
  wait $SP; echo "soak rc=$?" >> "$OUT/run.log"
  kill -INT $LP 2>/dev/null; wait $LP; kill -INT $MP 2>/dev/null; wait $MP
  $S/svc.sh status >> "$OUT/run.log" 2>&1; $S/svc.sh health >> "$OUT/run.log" 2>&1
  printf '%s\tdevops\tsoak end %s\n' "$(date -Is)" "$NAME" >> logs/speech-team/services.log
  echo "end $(date -Is)" >> "$OUT/run.log"
}
if [ "${SOAK_INLOCK:-0}" != 1 ] && [ "${SOAK_NOLOCK:-0}" != 1 ]; then
  # re-exec under the bench lock; -o: the lock fd is not inherited by the soak's children
  SOAK_INLOCK=1 exec flock -o "$ROOT/logs/speech-team/bench.lock" "$0" "$NAME" "$MIN" "$ASRB" "$TTSB" "$@" < /dev/null
fi
inner "$@"
