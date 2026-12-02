#!/usr/bin/env bash
# GPU candidates need GTT the full stack does not leave free (~2 GiB). Under ONE bench-lock hold:
# stop omni (MiniCPM-o, ~11 GiB) [and voice if STOP_VOICE=1], run the given commands, restore baseline.
#
#   speech_eval/bench/gpu_window.sh "<cmd1>" "<cmd2>" ...
# Each cmd typically is `speech_eval/bench/run_cond.sh idle|llm-decode -- ...` (NOLOCK is set for them).
# Keep the whole window <= ~20 min.  (owner: asr)
set -uo pipefail
SIM=/home/tcl/projects/intelligent_wakeup-sim
exec 9>"$SIM/logs/speech-team/bench.lock"
flock 9
cd "$SIM"
export NOLOCK=1 SVC_WHO=asr
scripts/speech/svc.sh stop omni 9>&-
[[ -n ${STOP_VOICE:-} ]] && scripts/speech/svc.sh stop voice 9>&-
echo "[gpu_window] $(date +%T) GTT used: $(( $(cat /sys/class/drm/card1/device/mem_info_gtt_used) >> 20 )) MiB" >&2
for c in "$@"; do
  echo "[gpu_window] $(date +%T) $c" >&2
  bash -c "$c" 9>&-
done
scripts/speech/svc.sh restore-baseline 9>&-
scripts/speech/svc.sh status 9>&- | tail -5 >&2
