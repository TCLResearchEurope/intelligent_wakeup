#!/usr/bin/env bash
# Cold / full-cold / warm load measurement of one bundle (owner: devops). Call under the bench lock:
#   flock logs/speech-team/bench.lock scripts/speech/bundle_load.sh <bundle-name> [tag] [runs]
# cold      = weights evicted from page cache before each run (runtime libs cached)
# fullcold  = weights + .venv site-packages + /usr/lib/python3.12 evicted (what a process killed under memory
#             pressure sees once the LLM has pushed everything out; files mmapped by running services stay cached)
# warm      = everything cached, process restarted
# The command is the bundle's selftest (one input) via run.py --print-markers; ready = model loaded,
# first result = first transcript / first wav written.
# Output: reports/speech/data/devops/bundles/<name>/loadtime-<tag>-{cold,fullcold,warm}.json
set -euo pipefail
ROOT=/home/tcl/projects/intelligent_wakeup-sim; cd "$ROOT"
NAME=$1; TAG=${2:-idle}; N=${3:-5}
B=deliverables/speech-models/$NAME; OUT=reports/speech/data/devops/bundles/$NAME; mkdir -p "$OUT"
PY=$ROOT/.venv/bin/python
RPY=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]+"/manifest.json"))["runtime"].get("python_bin",""))' "$B"); RPY=${RPY:-$PY}   # bundle runtime env
mapfile -t META < <($PY -c '
import json,sys,os
m=json.load(open(sys.argv[1]+"/manifest.json")); st=m["selftest"]; wd=m["weights_dir"]
inp=st["input"]; inp=os.path.join(wd,inp[1:]) if inp.startswith("@") else inp
print(wd); print(m["task"]); print(inp)' "$B")
WDIR=${META[0]}; TASK=${META[1]}; INPUT=${META[2]}
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
if [ "$TASK" = asr ]; then CMD=("$RPY" "$B/run.py" --print-markers "$INPUT"); RES='^TEXT'
else CMD=("$RPY" "$B/run.py" --print-markers -o "$TMP/o.wav" "$INPUT"); RES='^AUDIO'; fi
SP=$($RPY -c 'import site;print(site.getsitepackages()[0])')
LT=scripts/speech/loadtime.py
$PY $LT --cold "$N" --warm 0 --evict "$WDIR" --ready '^READY' --result "$RES" --label "$NAME cold $TAG" \
    --json "$OUT/loadtime-$TAG-cold.json" -- "${CMD[@]}"
$PY $LT --cold "$N" --warm 0 --evict "$WDIR" --evict "$SP" --evict /usr/lib/python3.12 --ready '^READY' \
    --result "$RES" --label "$NAME fullcold $TAG" --json "$OUT/loadtime-$TAG-fullcold.json" -- "${CMD[@]}"
$PY $LT --cold 0 --warm "$N" --evict "$WDIR" --ready '^READY' --result "$RES" --label "$NAME warm $TAG" \
    --json "$OUT/loadtime-$TAG-warm.json" -- "${CMD[@]}"
