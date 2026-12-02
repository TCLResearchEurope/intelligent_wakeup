#!/bin/sh
# Run a command while Flash-Next decodes (devops' standard load, scripts/speech/llm_load.py).
# Caller holds the bench lock. usage: speech_eval/quant/with_llm.sh <name> <cmd...>
# LLM tok/s during the run -> reports/speech/data/mlq/llm_load/<name>.{jsonl,txt}
set -u
SIM=/home/tcl/projects/intelligent_wakeup-sim; N=$1; shift
D=$SIM/reports/speech/data/mlq/llm_load; mkdir -p "$D"
R=$SIM/logs/speech-team/mlq/llm-ready-$$; rm -f "$R"
"$SIM/scripts/speech/llm_load.py" --tag "mlq-$N" --out "$D/$N.jsonl" --ready-file "$R" 2> "$D/$N.txt" &
L=$!
i=0; until [ -e "$R" ] || [ $i -ge 120 ]; do sleep 1; i=$((i+1)); done; sleep 10
"$@"; rc=$?
kill -INT $L; wait $L; rm -f "$R"
exit $rc
