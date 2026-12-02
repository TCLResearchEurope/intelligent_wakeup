#!/usr/bin/env bash
# LLM-side baseline: Flash-Next decode tokens/s with no speech load, gufo with the baseline CU mask (0:0-23)
# and with all CUs (0:0-39), plus a gufo restart/restore check. Owner: devops. Takes the bench lock itself.
#   scripts/speech/llm_cu_baseline.sh [seconds per condition, default 120]
# Output: reports/speech/data/devops/llm_idle_<cond>.{jsonl,summary.json,res.csv,res.json}
set -uo pipefail
ROOT=/home/tcl/projects/intelligent_wakeup-sim
D="$ROOT/reports/speech/data/devops"
S="$ROOT/scripts/speech"
DUR="${1:-120}"
mkdir -p "$D"
export SVC_WHO=devops
exec flock "$ROOT/logs/speech-team/bench.lock" bash -c '
set -uo pipefail
D='"$D"'; S='"$S"'; DUR='"$DUR"'
run() {  # cond
  rm -f "$D/llm_idle_$1.jsonl"
  "$S/memsample.py" --interval 1 --services --tag "llm_idle_$1" --csv "$D/llm_idle_$1.res.csv" --summary "$D/llm_idle_$1.res.json" -- \
    "$S/llm_load.py" --duration "$DUR" --tag "llm_idle_$1" --out "$D/llm_idle_$1.jsonl" --summary "$D/llm_idle_$1.summary.json"
}
"$S/svc.sh" status
"$S/llm_load.py" --requests 1 --max-tokens 16 2>&1 | tee /dev/stderr | grep -q server_decode_tps_median || { echo "llm_load smoke test failed"; exit 1; }
run mask23
"$S/svc.sh" stop gufo
t0=$(date +%s); SVC_GUFO_CU_MASK=none "$S/svc.sh" start gufo; echo "gufo load (all CUs) took $(( $(date +%s) - t0 )) s"
run mask39
t0=$(date +%s); "$S/svc.sh" restore-baseline; echo "restore-baseline took $(( $(date +%s) - t0 )) s"
"$S/svc.sh" status
'
