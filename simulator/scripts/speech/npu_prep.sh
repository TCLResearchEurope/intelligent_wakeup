#!/usr/bin/env bash
# NPU run-time prerequisites on the EVO-X2 (owner: devops). Uses sudo (passwordless on this box).
#   scripts/speech/npu_prep.sh hold     before any NPU job while the GPU is busy (i.e. always, gufo decodes on the GPU)
#   scripts/speech/npu_prep.sh status
#   scripts/speech/npu_prep.sh release  back to boot defaults (fclk auto, pmode default, runtime PM auto)
#
# Why: gufo-npu-main (docs/models/qwen3.8-flash-next/NPU.md) found that the GPU fabric clock (pp_dpm_fclk)
# changing speed while the NPU is busy can hang the machine. `hold` pins fclk at its top level
# (power_dpm_force_performance_level=manual), sets the NPU power mode to `performance` (not turbo) and keeps
# the NPU out of runtime suspend. All three reset at boot. Every hold/release is logged to services.log.
set -uo pipefail
TEAM=/home/tcl/projects/intelligent_wakeup-sim/logs/speech-team
WHO="${SVC_WHO:-${USER:-unknown}}"
NPU_PCI=$(basename "$(readlink -f /sys/class/accel/accel0/device)")
for dev in /sys/class/drm/card*/device; do [[ -e "$dev/pp_dpm_fclk" ]] && break; done
top=$(( $(grep -c . "$dev/pp_dpm_fclk") - 1 ))
log() { printf '%s\t%s\tnpu_prep %s\n' "$(date -Is)" "$WHO" "$*" | tee -a "$TEAM/services.log" >&2; }

fclk_held() {
  [[ "$(cat "$dev/power_dpm_force_performance_level")" == manual ]] &&
    [[ "$(grep -c '\*' "$dev/pp_dpm_fclk")" == 1 ]] && grep '\*' "$dev/pp_dpm_fclk" | grep -q "^$top:"
}
pmode() { xrt-smi examine -r platform 2>/dev/null | awk -F: '/Power Mode/{gsub(/ /,"",$2); print $2}'; }

status() {
  if fclk_held; then echo "fclk: held at level $top ($(grep '\*' "$dev/pp_dpm_fclk" | tr -d '*' | xargs))"
  else echo "fclk: NOT held (perf level $(cat "$dev/power_dpm_force_performance_level"); current $(grep '\*' "$dev/pp_dpm_fclk" | tr -d '*' | xargs))"; fi
  echo "npu pmode: $(pmode)"
  echo "npu runtime PM: control=$(cat /sys/bus/pci/devices/$NPU_PCI/power/control) status=$(cat /sys/bus/pci/devices/$NPU_PCI/power/runtime_status)"
  fclk_held
}

case "${1:-status}" in
  hold)
    if fclk_held && [[ "$(pmode)" == performance ]] && [[ "$(cat /sys/bus/pci/devices/$NPU_PCI/power/control)" == on ]]; then
      status; exit 0; fi
    echo manual | sudo -n tee "$dev/power_dpm_force_performance_level" >/dev/null &&
      echo "$top" | sudo -n tee "$dev/pp_dpm_fclk" >/dev/null || { log "hold FAILED (fclk)"; exit 1; }
    for _ in $(seq 50); do fclk_held && break; sleep 0.1; done
    sudo -n xrt-smi configure --pmode performance >/dev/null 2>&1 || log "warning: xrt-smi configure --pmode performance failed"
    echo on | sudo -n tee /sys/bus/pci/devices/$NPU_PCI/power/control >/dev/null
    log "hold: fclk level $top, pmode $(pmode), runtime PM on"
    status ;;
  release)
    echo auto | sudo -n tee "$dev/power_dpm_force_performance_level" >/dev/null
    sudo -n xrt-smi configure --pmode default >/dev/null 2>&1 || true
    echo auto | sudo -n tee /sys/bus/pci/devices/$NPU_PCI/power/control >/dev/null
    log "release: fclk auto, pmode $(pmode), runtime PM auto"
    status ;;
  status) status ;;
  *) sed -n 2,10p "$0"; exit 2 ;;
esac
