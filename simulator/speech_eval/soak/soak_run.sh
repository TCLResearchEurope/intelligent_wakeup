#!/usr/bin/env bash
# Inner part of soak.sh (runs under the lock). Args: OUT SECS LLM [--affinity CPUS] -- speech_loop args
set -uo pipefail
OUT="$1"; SECS="$2"; LLM="$3"; shift 3
PIN=(); while [[ "$1" != "--" ]]; do PIN+=("$1"); shift; done; shift
ROOT=/home/tcl/projects/intelligent_wakeup-sim; S="$ROOT/scripts/speech"; cd "$ROOT"
echo "soak start $(date -Is) secs=$SECS llm=$LLM args=$*" | tee "$OUT/run.log"
printf '%s\tdevops\tsoak start %s (%s s)\n' "$(date -Is)" "$(basename "$OUT")" "$SECS" >> "$ROOT/logs/speech-team/services.log"
"$S/svc.sh" status >> "$OUT/run.log" 2>&1
"$S/npu_prep.sh" status >> "$OUT/run.log" 2>&1
journalctl -k -n 1 --no-pager > /dev/null 2>&1 || echo "warning: cannot read kernel log" >> "$OUT/run.log"
T_END=$(( $(date +%s) + SECS ))
LP=""
if [[ "$LLM" != none ]]; then
  "$S/llm_load.py" --mode "$LLM" --duration "$SECS" --tag soak --out "$OUT/llm.jsonl" --summary "$OUT/llm.summary.json" 2> "$OUT/llm.log" & LP=$!
  sleep 20
fi
.venv/bin/python speech_eval/soak/speech_loop.py "$@" "${PIN[@]}" --pace realtime --duration "$SECS" --status-every 60 \
  --tag soak --out "$OUT/speech.jsonl" > "$OUT/speech.log" 2>&1 & SP=$!
sleep 5
"$S/memsample.py" --interval 5 --services --pid "$SP" --tag soak --csv "$OUT/res.csv" --summary "$OUT/res.json" \
  --duration "$SECS" 2> "$OUT/memsample.log" & MP=$!
since=$(date '+%F %T')
while kill -0 "$SP" 2>/dev/null && [[ $(date +%s) -lt $((T_END + 120)) ]]; do
  sleep 60
  h=$("$S/svc.sh" health 2>&1 | tr '\n' ' ')
  echo "$(date +%s) $h" >> "$OUT/health.log"
  journalctl -k --since "$since" --no-pager 2>/dev/null | grep -iE "amdgpu|amdxdna|oom|hung|segfault|xrt|gpu reset|ring .* timeout" >> "$OUT/dmesg.log"
  since=$(date '+%F %T')
done
wait "$SP"; echo "speech_loop rc=$?" >> "$OUT/run.log"
[[ -n "$LP" ]] && { kill -INT "$LP" 2>/dev/null; wait "$LP"; }
kill -INT "$MP" 2>/dev/null; wait "$MP"
"$S/svc.sh" status >> "$OUT/run.log" 2>&1
"$S/svc.sh" health >> "$OUT/run.log" 2>&1
printf '%s\tdevops\tsoak end %s\n' "$(date -Is)" "$(basename "$OUT")" >> "$ROOT/logs/speech-team/services.log"
echo "soak end $(date -Is)" | tee -a "$OUT/run.log"
