#!/usr/bin/env bash
# GPU candidates, run INSIDE gpu_window.sh (omni stopped, bench lock held, NOLOCK=1).  (owner: asr)
#   gpu_candidates.sh qwen3asr17 | qwen3tts17 | voxtral   [COND...]   (default: idle llm-decode)
# Speech servers get HSA_CU_MASK=0:24-39 (gufo LLM keeps 0-23, as the duplex model does in the baseline).
set -uo pipefail
SIM=/home/tcl/projects/intelligent_wakeup-sim
BENCH=/home/tcl/projects/aibox-speech-bench
GUFO=/home/tcl/projects/gufo/build/release/gufo
RC=$SIM/speech_eval/bench/run_cond.sh
what=$1; shift
conds=${*:-idle llm-decode}
LOG=$SIM/logs/speech-team/asr-gpu-$what.log

wait_up() { for _ in $(seq 240); do curl -sf "$1/v1/models" >/dev/null && return 0; sleep 1; done; return 1; }

case $what in
qwen3asr17)
  HSA_CU_MASK=0:24-39 $GUFO serve --port 8090 asr --model /srv/llm/models/qwen3-asr-1.7b --served-model-name qwen3-asr-1.7b >"$LOG" 2>&1 &
  srv=$!
  wait_up http://127.0.0.1:8090 || { echo "qwen3-asr server did not start" >&2; kill $srv; exit 1; }
  for c in $conds; do
    LABEL=asr-qwen3asr17 $RC "$c" -- bash -ec "cd $BENCH
      for s in smoke-en smoke-zh; do for m in segment stream; do
        uv run python -m asr_bench run -e http --model http://127.0.0.1:8090 -s \$s -m \$m --condition $c --tag qwen3-asr-1.7b-gufo-gpu
      done; done" 2>&1 | grep -E '^\{|run_cond|Error'
  done
  kill $srv; wait $srv 2>/dev/null ;;
qwen3tts17)
  HSA_CU_MASK=0:24-39 $GUFO serve --port 8091 tts --model /srv/llm/models/qwen3-tts-1.7b-customvoice --served-model-name qwen3-tts-1.7b >"$LOG" 2>&1 &
  srv=$!
  wait_up http://127.0.0.1:8091 || { echo "qwen3-tts server did not start" >&2; kill $srv; exit 1; }
  for c in $conds; do
    LABEL=tts-qwen3tts17 $RC "$c" -- bash -ec "cd $BENCH
      uv run python -m tts_bench run -e http --model http://127.0.0.1:8091 --voice ryan --lang en -t /srv/llm/benchmarks/speech/tts/tts-smoke-en.jsonl --condition $c --tag qwen3tts17 --modes full,native
      uv run python -m tts_bench run -e http --model http://127.0.0.1:8091 --voice vivian --lang zh -t /srv/llm/benchmarks/speech/tts/tts-smoke-zh.jsonl --condition $c --tag qwen3tts17 --modes full,native" 2>&1 | grep -E '^\{"engine|run_cond|Error'
  done
  kill $srv; wait $srv 2>/dev/null ;;
voxtral)
  for c in $conds; do
    LABEL=asr-voxtral $RC "$c" -- bash -ec "cd $BENCH
      for s in smoke-en smoke-zh; do for m in segment stream; do
        uv run python -m asr_bench run -e voxtral -s \$s -m \$m --condition $c
      done; done" 2>&1 | grep -E '^\{|run_cond|Error'
  done ;;
esac
