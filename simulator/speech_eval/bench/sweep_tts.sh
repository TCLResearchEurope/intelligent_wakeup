#!/usr/bin/env bash
# TTS sweep: candidates x text sets, one bench-lock hold per candidate (owner: asr).
#
#   speech_eval/bench/sweep_tts.sh COND "TEXTSETS" CANDIDATE...
#   e.g. speech_eval/bench/sweep_tts.sh idle "tts-smoke-en tts-tn-en" kokoro-onnx kokoro10 piper-en
#
# TEXTSETS: names under /srv/llm/benchmarks/speech/tts/ (data's sets) or tts_bench built-ins (smoke_en).
# Language of a set is taken from its rows; EN-only / ZH-only candidates skip the other language.
# Extra args via TTS_ARGS (e.g. "--threads 8"). MOS is computed afterwards (mos.py, no lock needed: CPU only, not timed).
set -euo pipefail
SIM=/home/tcl/projects/intelligent_wakeup-sim
BENCH=/home/tcl/projects/aibox-speech-bench
T=/srv/llm/models/tts; S=$T/sherpa
cond=$1; sets=$2; shift 2
THR=${THR:-4}

# name -> "engine|model|voice_en|voice_zh|langs"
declare -A C=(
  [kokoro-onnx]="kokoro-onnx|$T/kokoro-onnx/kokoro-v1.0.onnx|af_heart|zf_xiaobei|en zh"
  [kokoro10]="sherpa|$T/kokoro-multi-lang-v1_0|af_heart|zf_xiaobei|en zh"
  [kokoro10-int8]="sherpa|$T/kokoro-int8-multi-lang-v1_0|af_heart|zf_xiaobei|en zh"
  [kokoro11]="sherpa|$S/kokoro-multi-lang-v1_1|af_maple|zf_001|en zh"
  [kokoro11-int8]="sherpa|$S/kokoro-int8-multi-lang-v1_1|af_maple|zf_001|en zh"
  [melo]="sherpa|$S/vits-melo-tts-zh_en|||en zh"
  [matcha-zh]="sherpa|$S/matcha-icefall-zh-en|||zh"
  [piper-en]="sherpa|$S/vits-piper-en_US-lessac-medium|||en"
  [piper-zh]="sherpa|$S/vits-piper-zh_CN-huayan-medium|||zh"
  [kokoro-misaki]="runtime||||en zh"
  [kitten]="sherpa|$S/kitten-nano-en-v0_8-int8|||en"
  [supertonic]="sherpa|$S/sherpa-onnx-supertonic-3-tts-int8-2026-05-11|||en"
)

for c in "$@"; do
  IFS='|' read -r eng model ven vzh langs <<<"${C[$c]}"
  cmds=()
  for t in $sets; do
    f=/srv/llm/benchmarks/speech/tts/$t.jsonl; [[ -f $f ]] || f=$t
    l=en; [[ $t == *zh* ]] && l=zh
    [[ " $langs " == *" $l "* ]] || continue
    v=$ven; [[ $l == zh ]] && v=$vzh
    cmds+=("uv run python -m tts_bench run -e $eng ${model:+--model $model} ${v:+--voice $v} --lang $l --threads $THR -t $f --condition $cond --tag $c ${TTS_ARGS:-}")
  done
  ((${#cmds[@]})) || continue
  script=$(printf '%s\n' "cd $BENCH" "${cmds[@]}")
  LABEL="tts-$c" "$SIM/speech_eval/bench/run_cond.sh" "$cond" -- bash -ec "$script" 2>&1 \
    | grep -E '^\{"engine|^\[run_cond\]|Error|error' || true
done
