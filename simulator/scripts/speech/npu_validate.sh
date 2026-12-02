#!/usr/bin/env bash
# NPU bring-up check (owner: devops). Takes the bench lock. Holds fclk first (npu_prep.sh hold).
#   scripts/speech/npu_validate.sh            -> reports/speech/data/devops/npu_validate_<date>.log
# 1. LLM decode tok/s with fclk auto vs held (60 s each, gufo baseline) - effect of the hold itself
# 2. xrt-smi validate (all tests) while gufo is idle, then again while gufo decodes
# 3. FastFlowLM `flm validate` (if /srv/llm/envs/flm exists)
set -uo pipefail
ROOT=/home/tcl/projects/intelligent_wakeup-sim
D="$ROOT/reports/speech/data/devops"; S="$ROOT/scripts/speech"
OUT="$D/npu_validate_$(date +%Y%m%d_%H%M).log"
export SVC_WHO=devops
exec flock "$ROOT/logs/speech-team/bench.lock" bash -c '
D='"$D"'; S='"$S"'
{
echo "== $(date -Is) system"; uname -r; xrt-smi examine 2>&1 | sed -n "/XRT/,/Device(s)/p"
echo "== npu_prep status (before)"; "$S/npu_prep.sh" status
if ! "$S/npu_prep.sh" status >/dev/null 2>&1; then
  echo "== LLM decode, fclk auto (60 s)"
  "$S/llm_load.py" --duration 60 --tag fclk_auto --out "$D/llm_fclk_auto.jsonl" --summary "$D/llm_fclk_auto.summary.json"
fi
echo "== npu_prep hold"; "$S/npu_prep.sh" hold
echo "== LLM decode, fclk held (60 s)"
"$S/llm_load.py" --duration 60 --tag fclk_held --out "$D/llm_fclk_held.jsonl" --summary "$D/llm_fclk_held.summary.json"
echo "== xrt-smi validate (gufo idle)"; time xrt-smi validate -r all 2>&1
echo "== xrt-smi validate (gufo decoding)"
"$S/llm_load.py" --out "$D/llm_during_xrt_validate.jsonl" --summary "$D/llm_during_xrt_validate.summary.json" --tag during_xrt_validate & L=$!
sleep 10; time xrt-smi validate -r all 2>&1; kill -INT $L; wait $L
if [ -x /srv/llm/envs/flm/1.0.14/flm ]; then
  echo "== flm version / validate"; /srv/llm/envs/flm/1.0.14/flm version 2>&1 | tail -5; time /srv/llm/envs/flm/1.0.14/flm validate 2>&1 | tail -30
fi
echo "== npu_prep status (after)"; "$S/npu_prep.sh" status
"$S/svc.sh" health
echo "== done $(date -Is)"
} 2>&1
' > "$OUT" 2>&1
echo "$OUT"
