#!/bin/sh
# Run mlq's measurement jobs in few, bounded bench-lock holds (flock is not FIFO, so many small
# waiters starve). Each line of JOBFILE is one shell command, run from the repo root with
# SWEEP_NOLOCK=1 (the batch holds the lock). Finished lines are appended to JOBFILE.done and skipped
# on the next start. A hold ends after the job that crosses MAX_HOLD_S (default 1080 s = 18 min),
# then the lock is released for HOLD_GAP_S (default 60 s) so others get a turn.
# usage: speech_eval/quant/batch.sh JOBFILE
set -u
SIM=/home/tcl/projects/intelligent_wakeup-sim
JOBS=$1; DONE=$JOBS.done; touch "$DONE"
MAX=${MAX_HOLD_S:-1080}; GAP=${HOLD_GAP_S:-60}
cd "$SIM"
export SWEEP_NOLOCK=1
pending() { grep -v '^#' "$JOBS" | grep -v '^\s*$' | grep -vxF -f "$DONE"; }
while [ -n "$(pending)" ]; do
  flock -o logs/speech-team/bench.lock sh -c '
    t0=$(date +%s)
    for i in $(seq 1 1000); do
      job=$(grep -v "^#" "$1" | grep -v "^\s*$" | grep -vxF -f "$2" | head -1)
      [ -n "$job" ] || exit 0
      echo "### $(date -Is) START $job"
      sh -c "$job"
      echo "### $(date -Is) END rc=$? $job"
      printf "%s\n" "$job" >> "$2"
      [ $(( $(date +%s) - t0 )) -ge "$3" ] && exit 0
    done' _ "$JOBS" "$DONE" "$MAX"
  [ -n "$(pending)" ] && sleep "$GAP"
done
echo "### $(date -Is) all jobs done"
