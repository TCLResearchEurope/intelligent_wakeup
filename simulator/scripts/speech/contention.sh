#!/usr/bin/env bash
# Contention study, LLM side (+ speech side for free). Owner: devops. Takes the bench lock per condition.
#   scripts/speech/contention.sh <cond> [<cond> ...]          W=60 (window s) env overrides
# Per condition, inside one bench-lock hold (~4.5 min):
#   1. speech alone       W s   -> <cond>.speech_alone.jsonl     (speech metrics, LLM idle)
#   2. LLM load starts, 15 s warm-up, LLM alone W s (pre)
#   3. speech + LLM       W s   -> <cond>.speech_llm.jsonl + memsample <cond>.res.csv/json
#   4. LLM alone          W s   (post)
# LLM decode tok/s comes from llm_load's per-request JSONL (<cond>.llm.jsonl); scripts/speech/contention_report.py
# splits requests into pre/during/post windows using the markers in <cond>.marks.
# Conditions are defined in COND below (speech_loop.py arguments).
set -uo pipefail
ROOT=/home/tcl/projects/intelligent_wakeup-sim
S="$ROOT/scripts/speech"; D="$ROOT/reports/speech/data/devops/contention"; mkdir -p "$D"
W="${W:-60}"
PY="$ROOT/.venv/bin/python"
LIST="$D/ls-test-clean.list"
[[ -f $LIST ]] || ls /srv/llm/benchmarks/speech/audio/ls-test-clean/*.wav | head -300 > "$LIST"
TXT="$ROOT/speech_eval/soak/tts_lines_en.txt"
Q3=/srv/llm/models/asr/sherpa/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25
ZHR=/srv/llm/benchmarks/speech/tts/tts-soak-zh.jsonl
ZHL="$D/soak-conv-zh.list"; [[ -f $ZHL ]] || echo /srv/llm/benchmarks/speech/soak/soak-conv-zh.wav > "$ZHL"   # speech starts at 30 s: use W>=90
declare -A COND=(
  [cpu_asr4_rt]="--asr parakeet --asr-threads 4 --tts none --pace realtime --audio $LIST"
  [cpu_asr8_rt]="--asr parakeet --asr-threads 8 --tts none --pace realtime --audio $LIST"
  [cpu_asr8_max]="--asr parakeet --asr-threads 8 --tts none --pace max --audio $LIST"
  [cpu_tts4_rt]="--asr none --tts kokoro --tts-threads 4 --tts-text $TXT --pace realtime --audio $LIST"
  [cpu_tts8_max]="--asr none --tts kokoro --tts-threads 8 --tts-text $TXT --pace max --audio $LIST"
  [cpu_cascade_rt]="--asr parakeet --asr-threads 4 --tts kokoro --tts-threads 4 --pace realtime --audio $LIST"
  [cpu_cascade_rt_ccd1]="--asr parakeet --asr-threads 4 --tts kokoro --tts-threads 4 --pace realtime --audio $LIST --affinity 8-15,24-31"
  [cpu_cascade_max]="--asr parakeet --asr-threads 8 --tts kokoro --tts-threads 8 --pace max --audio $LIST"
  [gpu_voxtral_rt]="--asr ws-voxtral --tts none --pace realtime --audio $LIST"
  [gpu_voxtral_kokoro_rt]="--asr ws-voxtral --tts kokoro --tts-threads 4 --pace realtime --audio $LIST"
  [zh_qwen3_cascade4_rt]="--asr sherpa --sherpa-dir $Q3 --sherpa-kind qwen3_asr --asr-threads 4 --tts kokoro --tts-threads 4 --tts-replies $ZHR --pace realtime --audio $ZHL"
  [zh_qwen3_cascade8_rt]="--asr sherpa --sherpa-dir $Q3 --sherpa-kind qwen3_asr --asr-threads 8 --tts kokoro --tts-threads 4 --tts-replies $ZHR --pace realtime --audio $ZHL"
  [zh_qwen3_cascade4_max]="--asr sherpa --sherpa-dir $Q3 --sherpa-kind qwen3_asr --asr-threads 4 --tts kokoro --tts-threads 4 --tts-replies $ZHR --pace max --audio $ZHL"
  [zh_qwen3_asr8_max]="--asr sherpa --sherpa-dir $Q3 --sherpa-kind qwen3_asr --asr-threads 8 --tts none --pace max --audio $ZHL"
  [gpu_duplex_full]="CMD:uv run -q scripts/duplex_probe.py --case logs/cases/multi_long --no-video --repeat 1 --sliding-window basic --tts-chunk 40 --tts-final 200 --out /dev/null"
  [gpu_duplex_rt]="CMD:uv run -q scripts/duplex_probe.py --case logs/cases/multi_long --no-video --repeat 3 --sliding-window basic --tts-chunk 40 --tts-final 200 --out /dev/null"
  [npu_whisper_rt]="--asr http --asr-url ${FLM_URL:-http://127.0.0.1:52625/v1/audio/transcriptions} --asr-model whisper-v3:turbo --tts none --pace realtime --audio $LIST"
  [npu_whisper_max]="--asr http --asr-url ${FLM_URL:-http://127.0.0.1:52625/v1/audio/transcriptions} --asr-model whisper-v3:turbo --tts none --pace max --audio $LIST"
)
[[ $# -eq 0 ]] && { echo "conditions: ${!COND[*]}"; exit 2; }
export SVC_WHO=devops
for c in "$@"; do
  [[ -n "${COND[$c]:-}" ]] || { echo "unknown condition $c"; exit 2; }
  args="${COND[$c]}"
  flock "$ROOT/logs/speech-team/bench.lock" bash -c '
    set -uo pipefail
    c='"$c"'; D='"$D"'; S='"$S"'; W='"$W"'; PY='"$PY"'; ROOT='"$ROOT"'; args="'"$args"'"
    cd "$ROOT"
    rm -f "$D/$c".*
    mark() { echo "$1 $(date +%s.%N)" >> "$D/$c.marks"; }
    echo "== $c $(date -Is)  W=$W  fclk: $("$S/npu_prep.sh" status 2>/dev/null | head -1)"
    "$S/svc.sh" health >/dev/null || { echo "services unhealthy, skipping $c"; exit 1; }
    mark speech_alone_start
    speech() {  # tag out
      if [[ $args == CMD:* ]]; then
        echo "{\"type\": \"start\", \"t\": $(date +%s.%N)}" > "$2.jsonl"
        timeout -s INT "$W" ${args#CMD:} > "$2.log" 2>&1
        echo "{\"type\": \"end\", \"t\": $(date +%s.%N)}" >> "$2.jsonl"
      else
        $PY speech_eval/soak/speech_loop.py $args --duration "$W" --status-every 30 --tag "$c/$1" --out "$2.jsonl" > "$2.log" 2>&1
      fi
    }
    speech alone "$D/$c.speech_alone"
    mark speech_alone_end
    "$S/llm_load.py" --tag "$c" --out "$D/$c.llm.jsonl" --summary "$D/$c.llm.summary.json" --ready-file "$D/$c.ready" 2> "$D/$c.llm.log" & L=$!
    for i in $(seq 120); do [[ -f "$D/$c.ready" ]] && break; sleep 1; done
    sleep 15
    mark pre_start; sleep "$W"; mark pre_end
    mark during_start
    export -f speech; export args W PY c
    "$S/memsample.py" --interval 1 --services --tag "$c" --csv "$D/$c.res.csv" --summary "$D/$c.res.json" -- \
      bash -c "speech llm \"$D/$c.speech_llm\""
    mark during_end
    mark post_start; sleep "$W"; mark post_end
    kill -INT $L; wait $L
    rm -f "$D/$c.ready"
    "$S/svc.sh" health >/dev/null || echo "WARNING: services unhealthy after $c"
    echo "== $c done $(date -Is)"
  '
done
