#!/usr/bin/env bash
# PRIMARY soak (architect): 3-min pilot + <hours> h CPU cascade, one bench-lock hold, then restore + verify.
#   speech_eval/soak/soak_cascade.sh [hours=2]
set -uo pipefail
ROOT=/home/tcl/projects/intelligent_wakeup-sim; H="${1:-2}"
ARGS=(--asr parakeet --asr-threads 8 --tts kokoro --tts-threads 4 --tts-replies /srv/llm/benchmarks/speech/tts/tts-soak-en.jsonl
      --audio "$ROOT/reports/speech/data/devops/soak/soak-conv-en.list")
exec flock -o "$ROOT/logs/speech-team/bench.lock" bash -c '
  ROOT='"$ROOT"'; cd "$ROOT"; export LOCK=none LLM=decode SVC_WHO=devops
  D=reports/speech/data/devops/soak
  rm -rf "$D/pilot"; speech_eval/soak/soak.sh pilot 0.05 "$@"
  python3 speech_eval/soak/soak_report.py "$D/pilot" --bucket-min 1 > "$D/pilot/report.txt" 2>&1
  n=$(python3 -c "import json;print(json.load(open(\"$D/pilot/summary.json\"))[\"utts\"])" 2>/dev/null || echo 0)
  if [ "${n:-0}" -lt 5 ]; then echo "pilot produced $n utterances - aborting"; scripts/speech/svc.sh health; exit 1; fi
  speech_eval/soak/soak.sh cascade_cpu_2h '"$H"' "$@"
  python3 speech_eval/soak/soak_report.py "$D/cascade_cpu_2h" > "$D/cascade_cpu_2h/report.txt" 2>&1
  scripts/speech/svc.sh restore-baseline > "$D/cascade_cpu_2h/restore.txt" 2>&1
' _ "${ARGS[@]}"
