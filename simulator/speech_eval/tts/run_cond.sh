#!/usr/bin/env bash
# Run a measurement command under the bench lock, LLM idle or decoding (owner: tts; copy of speech_eval/bench/run_cond.sh writing to data/tts/load).
#
#   speech_eval/bench/run_cond.sh idle       -- <cmd ...>
#   speech_eval/bench/run_cond.sh llm-decode -- <cmd ...>
#
# llm-decode = devops' standard load: scripts/speech/llm_load.py --mode decode --max-tokens 256
# (Flash-Next on gufo, CUs 0-23), started first, 10 s warm-up after the first token, stopped after
# the command. Its per-request tok/s goes to reports/speech/data/asr/load/<stamp>-<label>.{jsonl,json},
# so every "under load" number can be paired with the LLM slowdown it caused.
# The lock is taken here (do not wrap in another flock). Set NOLOCK=1 if the caller already holds it.
set -euo pipefail
SIM=/home/tcl/projects/intelligent_wakeup-sim
cond=$1; shift
[[ ${1:-} == "--" ]] && shift
label=${LABEL:-$(basename "${1:-cmd}")}
stamp=$(date +%Y%m%d-%H%M%S)
out=$SIM/reports/speech/data/tts/load
mkdir -p "$out"

inner() {
  local loadpid=""
  if [[ $cond == llm-decode* ]]; then
    local ready
    ready=$(mktemp -u /tmp/tts-load-ready.XXXX)
    python3 "$SIM/scripts/speech/llm_load.py" --mode decode --max-tokens 256 --tag "tts:$label" \
      --out "$out/$stamp-$label.jsonl" --summary "$out/$stamp-$label.json" --ready-file "$ready" 2>/dev/null &
    loadpid=$!
    for _ in $(seq 120); do [[ -e $ready ]] && break; sleep 0.5; done
    [[ -e $ready ]] || { echo "LLM load did not start" >&2; kill -INT $loadpid; exit 1; }
    sleep 10
    rm -f "$ready"
  fi
  echo "[run_cond] $(date +%T) cond=$cond label=$label: $*" >&2
  set +e
  "$@"
  local rc=$?
  set -e
  if [[ -n $loadpid ]]; then
    kill -INT $loadpid; wait $loadpid || true
    [[ -f $out/$stamp-$label.json ]] && echo "[run_cond] LLM load: $(cat "$out/$stamp-$label.json")" >&2
  fi
  return $rc
}

if [[ -n ${NOLOCK:-} ]]; then
  inner "$@"
else
  export -f inner; export cond label stamp out SIM
  flock "$SIM/logs/speech-team/bench.lock" bash -c 'inner "$@"' _ "$@"
fi
