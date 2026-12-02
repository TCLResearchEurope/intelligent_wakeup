#!/usr/bin/env bash
# Load/unload cycle tests for bundles (owner: devops); one bench-lock hold (~15-20 min for 2 bundles).
#   flock logs/speech-team/bench.lock speech_eval/soak/cycle_all.sh <bundle>... 
# per bundle: 200 in-process cycles (plain, then with malloc_trim) + 50 kill-and-reload cycles
# Output: reports/speech/data/devops/cycles/<bundle>/cycle-{inproc,inproc-trim,proc}.{csv,json}
set -uo pipefail
ROOT=/home/tcl/projects/intelligent_wakeup-sim; cd "$ROOT"; PY=.venv/bin/python
IN=${CYCLES_INPROC:-200}; PR=${CYCLES_PROC:-50}
for b in "$@"; do
  O=reports/speech/data/devops/cycles/$b
  $PY speech_eval/soak/cycle_test.py inproc "$b" --cycles "$IN" --out "$O" 2> "$O.inproc.log" | grep -E "slope|last_mib|first_mib|fails"
  $PY speech_eval/soak/cycle_test.py inproc "$b" --cycles "$IN" --trim --out "$O" 2> "$O.trim.log" | grep -E "slope|last_mib|first_mib|fails"
  $PY speech_eval/soak/cycle_test.py proc "$b" --cycles "$PR" --out "$O" | grep -E "ready|memavail|shm|fails"
done
