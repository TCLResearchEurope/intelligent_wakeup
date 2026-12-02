#!/usr/bin/env bash
# devops: re-check bundles switched to mlq's optext models (offline_check + cold/full-cold/warm load), one lock hold each.
set -uo pipefail
cd /home/tcl/projects/intelligent_wakeup-sim
L=logs/speech-team/bench.lock
for n in "$@"; do
  flock $L bash -c '
    a=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo); [ "$a" -ge 10 ] || { echo "abort: MemAvailable $a GiB"; exit 3; }
    echo "== $1 $(date -Is) avail=$a"
    deliverables/speech-models/offline_check.sh "$1"
    scripts/speech/bundle_load.sh "$1" idle 5 2>&1 | grep -E "^(cold|warm):"' _ "$n" < /dev/null
done
echo "== done $(date -Is)"
