#!/usr/bin/env bash
# Memory-pressure scenario for kill-and-reload (owner: devops). Under the bench lock:
#   flock logs/speech-team/bench.lock scripts/speech/mempressure.sh <bundle-name> "<avail GiB levels>" [runs]
# For each level L (GiB MemAvailable left to the system):
#   1. prime: one run with the weights cached (resident 100 %)
#   2. memhog.py grows anonymous memory until MemAvailable <= L (stands in for MiniMax M2.x growing its KV cache)
#   3. residency of the weights after the pressure built up (did the kernel drop the model from page cache?)
#   4. "asis": N runs without explicit eviction (= the BU restarts the killed process under pressure)
#   5. "cold": N runs with explicit eviction under pressure
#   6. hog released
# plus a no-pressure reference (warm + cold). Output reports/speech/data/devops/mempressure/<bundle>/
set -uo pipefail
echo "mempressure.sh is DISABLED (global OOM 2026-11-30 18:14, TEAM.md memory-safety rules)" >&2; exit 1
ROOT=/home/tcl/projects/intelligent_wakeup-sim; cd "$ROOT"
NAME=$1; LEVELS=${2:-"4 2"}; N=${3:-3}
B=deliverables/speech-models/$NAME; OUT=reports/speech/data/devops/mempressure/$NAME; mkdir -p "$OUT"
PY=$ROOT/.venv/bin/python; S=scripts/speech
mapfile -t META < <($PY -c '
import json,sys,os
m=json.load(open(sys.argv[1]+"/manifest.json")); st=m["selftest"]; wd=m["weights_dir"]
inp=st["input"]; inp=os.path.join(wd,inp[1:]) if inp.startswith("@") else inp
print(wd); print(m["task"]); print(inp)' "$B")
WDIR=${META[0]}; TASK=${META[1]}; INPUT=${META[2]}
TMP=$(mktemp -d); HOG=""
cleanup() { [ -n "$HOG" ] && kill -TERM "$HOG" 2>/dev/null; wait 2>/dev/null; rm -rf "$TMP"; }
trap cleanup EXIT
if [ "$TASK" = asr ]; then CMD=("$PY" "$B/run.py" --print-markers "$INPUT"); RES='^TEXT'
else CMD=("$PY" "$B/run.py" --print-markers -o "$TMP/o.wav" "$INPUT"); RES='^AUDIO'; fi
LT=(scripts/speech/loadtime.py --ready '^READY' --result "$RES" --evict "$WDIR")
log() { echo "$(date -Is) $*" | tee -a "$OUT/run.log"; }
log "start $NAME levels=$LEVELS n=$N; $(grep -E 'MemAvailable|SwapFree|^Cached' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
$PY "${LT[@]}" --cold "$N" --warm "$N" --label "nopressure" --json "$OUT/nopressure.json" -- "${CMD[@]}" 2>&1 | tail -2 | tee -a "$OUT/run.log"
for L in $LEVELS; do
  $PY "${LT[@]}" --cold 0 --warm 1 --no-prime --label prime -- "${CMD[@]}" > /dev/null 2>&1
  $PY $S/evict.py --check-only --json "$OUT/resid-L$L-before.json" "$WDIR" | tail -1 | sed "s/^/L=$L before pressure: /" | tee -a "$OUT/run.log"
  $PY $S/memhog.py --leave-avail "$L" --hold 1800 > "$TMP/hog.out" 2>&1 & HOG=$!
  until grep -q HOLDING "$TMP/hog.out" 2>/dev/null || ! kill -0 $HOG 2>/dev/null; do sleep 0.5; done
  log "L=$L $(cat "$TMP/hog.out"); $(grep -E 'MemAvailable|SwapFree|^Cached' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
  sleep 5
  $PY $S/evict.py --check-only --json "$OUT/resid-L$L-after.json" "$WDIR" | tail -1 | sed "s/^/L=$L under pressure: /" | tee -a "$OUT/run.log"
  $PY "${LT[@]}" --cold 0 --warm "$N" --no-prime --label "L$L asis" --json "$OUT/L$L-asis.json" -- "${CMD[@]}" 2>&1 | tail -2 | tee -a "$OUT/run.log"
  $PY "${LT[@]}" --cold "$N" --warm 0 --label "L$L cold" --json "$OUT/L$L-cold.json" -- "${CMD[@]}" 2>&1 | tail -2 | tee -a "$OUT/run.log"
  log "L=$L during runs: $(grep -E 'MemAvailable|SwapFree' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
  kill -TERM $HOG; wait $HOG; HOG=""
  log "L=$L released; $(grep -E 'MemAvailable|SwapFree|^Cached' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
done
log "done"
