#!/bin/sh
# Run load_probe.py jobs, one bench-lock hold per line.
# job line:  <tag> <cold|warm> <reps> <threads> <comp|--probe-opt> [...]   (e.g. --trim, --env=K=V)   (# = comment; TASKSET=cpus env optional per run)
# env: TASKSET=cpus, LP_EXTRA="--trim --env K=V" (passed to load_probe.py)
# usage: speech_eval/quant/load_sweep.sh <jobs.txt> [only-tag-regex]
# out:   reports/speech/data/mlq/phase2/load/<tag>-<mode>.json
set -u
SIM=/home/tcl/projects/intelligent_wakeup-sim
OUT=$SIM/reports/speech/data/mlq/phase2/load
cd /home/tcl/projects/aibox-speech-bench || exit 1
grep -v '^#' "$1" | while read -r tag mode reps thr comps; do
  [ -n "$tag" ] || continue
  [ -n "${2:-}" ] && ! echo "$tag" | grep -qE "$2" && continue
  args=""; for c in $comps; do case "$c" in --*) args="$args $c";; *) args="$args --comp $c";; esac; done
  ts=""; [ -n "${TASKSET:-}" ] && ts="--taskset $TASKSET"
  [ -n "${LP_EXTRA:-}" ] && ts="$ts $LP_EXTRA"   # e.g. LP_EXTRA="--trim" or "--env GLIBC_TUNABLES=..."
  [ -f "$OUT/$tag-$mode.json" ] && [ -z "${FORCE:-}" ] && continue   # done already (FORCE=1 reruns)
  echo "== $(date -Is) $tag $mode"
  LOCK="flock $SIM/logs/speech-team/bench.lock"; [ -n "${SWEEP_NOLOCK:-}" ] && LOCK=""   # caller holds it (batch.sh)
  $LOCK uv run python $SIM/speech_eval/quant/load_probe.py --mode "$mode" --reps "$reps" \
    --threads "$thr" --tag "$tag" $ts --out "$OUT/$tag-$mode.json" $args 2>&1 | grep -vE '^\s*$' | tail -2 | cut -c1-400
done
