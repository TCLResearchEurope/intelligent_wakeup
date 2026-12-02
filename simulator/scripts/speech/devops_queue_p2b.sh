#!/usr/bin/env bash
# second devops queue: load measurements of the bundles built after the first queue started. Waits for the first.
set -uo pipefail
cd /home/tcl/projects/intelligent_wakeup-sim
L=logs/speech-team/bench.lock
[ -n "${WAIT_PID:-}" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 15; done
avail() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
guard() { while [ "$(avail)" -lt 10 ]; do echo "waiting: MemAvailable $(avail) GiB < 10"; sleep 30; done; }
for n in "$@"; do
  guard; echo "== bundle_load $n $(date -Is) avail=$(avail)"
  flock $L bash -c '[ "$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo)" -ge 10 ] || exit 3; exec "$@"' _ scripts/speech/bundle_load.sh $n idle 5 < /dev/null 2>&1 | grep -E "^(cold|warm):"
done
echo "== queue b done $(date -Is)"
