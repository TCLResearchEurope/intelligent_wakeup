#!/bin/sh
# MiniCPM-o 4.5 quant variants: duplex step time (idle and while Flash-Next decodes) + GPU memory.
# usage (takes the bench lock itself; stops the baseline omni server and restores it at the end):
#   speech_eval/quant/duplex_sweep.sh <case-dir> <variant>...      variant = dir under MiniCPM-o-4_5-gguf/variants
# Variant dirs come from speech_eval/quant/minicpm_variant.sh. Output: reports/speech/data/mlq/duplex/<variant>/
set -u
SIM=/home/tcl/projects/intelligent_wakeup-sim
CASE=$1; shift
OUT=$SIM/reports/speech/data/mlq/duplex
mkdir -p "$OUT"
export SVC_WHO=mlq
exec 9>"$SIM/logs/speech-team/bench.lock"
[ -n "${SWEEP_NOLOCK:-}" ] || flock 9     # batch.sh already holds it
cd "$SIM"
scripts/speech/svc.sh stop omni
gpu_mib() { awk '/^drm-client-id:/{c=$2} /^drm-memory-(gtt|vram):/{m[c]+=$2} END{s=0; for(k in m) s+=m[k]; printf "%.0f", s/1024}' /proc/"$1"/fdinfo/* 2>/dev/null; }
for v in "$@"; do
  D=/srv/llm/models/MiniCPM-o-4_5-gguf/variants/$v
  Q=$(basename "$(ls "$D"/MiniCPM-o-4_5-*.gguf)" .gguf); Q=${Q#MiniCPM-o-4_5-}
  O=$OUT/$v; mkdir -p "$O"
  echo "$(date -Is) mlq start omni variant $v" >> logs/speech-team/services.log
  # fd 9 (the lock) must not leak into the server
  ( MODEL_DIR=$D QUANT=$Q setsid scripts/run-omni-server.sh 9>&- > "$O/server.log" 2>&1 & )
  i=0; until curl -sf -m 2 127.0.0.1:9060/health | grep -q ok || [ $i -ge 180 ]; do sleep 1; i=$((i+1)); done
  P=$(pgrep -n -f '^[^ ]*llama-omni-server( |$)')
  echo "load_s=$i pid=$P gpu_mib_loaded=$(gpu_mib "$P") rss_kib=$(awk '/VmRSS/{print $2}' /proc/$P/status)" | tee "$O/mem.txt"
  for cond in idle llm-decode; do
    if [ $cond = llm-decode ]; then
      rm -f $SIM/logs/speech-team/mlq/llm-ready
      scripts/speech/llm_load.py --out "$O/llm_load.jsonl" --ready-file $SIM/logs/speech-team/mlq/llm-ready 9>&- 2> "$O/llm_load.txt" &
      LOAD=$!
      j=0; until [ -e $SIM/logs/speech-team/mlq/llm-ready ] || [ $j -ge 60 ]; do sleep 1; j=$((j+1)); done; sleep 10
    fi
    uv run scripts/duplex_probe.py --case "$CASE" --no-video --sliding-window basic --tts-chunk 40 --tts-final 200 \
      --cfg listen_prob_scale=1.25 --out "$O/$cond.wav" 9>&- > "$O/probe-$cond.txt" 2>&1
    [ $cond = llm-decode ] && { kill -INT $LOAD; wait $LOAD; }
    echo "$v $cond: $(grep -E 'p50=' "$O/probe-$cond.txt")"
  done
  echo "gpu_mib_after=$(gpu_mib "$P")" >> "$O/mem.txt"
  kill "$P"; k=0; while kill -0 "$P" 2>/dev/null && [ $k -lt 30 ]; do sleep 1; k=$((k+1)); done
  echo "$(date -Is) mlq stop omni variant $v" >> logs/speech-team/services.log
done
scripts/speech/svc.sh start omni 9>&-
scripts/speech/svc.sh verify 9>&- | tail -3
