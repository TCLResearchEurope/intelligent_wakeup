#!/usr/bin/env bash
# ASR sweep over candidates x sets, one bench-lock hold per candidate (owner: asr).
#
#   speech_eval/bench/sweep_asr.sh COND "SETS" MODES CANDIDATE...
#   e.g. speech_eval/bench/sweep_asr.sh idle "smoke-en smoke-zh" "segment stream" parakeet sensevoice qwen3asr
#
# COND: idle | llm-decode (see run_cond.sh). Extra args to asr_bench via ASR_ARGS (e.g. "--threads 4").
# Candidates (CPU, sherpa-onnx int8 unless noted):
#   parakeet     runtime Parakeet-TDT 0.6B v2 int8 (EN)            parakeet3   Parakeet-TDT 0.6B v3 int8 (EU langs)
#   sensevoice   SenseVoice-Small int8 2024-07-17 (NOT 2025-09-09 = Cantonese WSYue finetune) paraformer  Paraformer-zh int8 2025-10-07
#   qwen3asr     Qwen3-ASR 0.6B int8 (sherpa)                       zipformer   streaming Zipformer bilingual zh-en
#   firered      FireRedASR2 AED zh_en int8                         funasrnano  Fun-ASR-Nano int8
#   moonshine    Moonshine base en (quantized)
# Language filter: EN-only models skip *-zh sets, ZH-only models skip *-en sets.
set -euo pipefail
SIM=/home/tcl/projects/intelligent_wakeup-sim
BENCH=/home/tcl/projects/aibox-speech-bench
M=/srv/llm/models/asr/sherpa
cond=$1; sets=$2; modes=$3; shift 3

declare -A MODEL=(
  [parakeet3]=$M/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8
  [sensevoice]=$M/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17
  [paraformer]=$M/sherpa-onnx-paraformer-zh-int8-2025-10-07
  [qwen3asr]=$M/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25
  [zipformer]=$M/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20
  [firered]=$M/sherpa-onnx-fire-red-asr2-zh_en-int8-2026-02-26
  [funasrnano]=$M/sherpa-onnx-funasr-nano-int8-2025-12-30
  [moonshine]=$M/sherpa-onnx-moonshine-base-en-quantized-2026-02-27
)
declare -A LANGS=([parakeet]=en [parakeet3]=en [moonshine]=en [paraformer]=zh)

for c in "$@"; do
  cmds=()
  for s in $sets; do
    l=${LANGS[$c]:-any}
    [[ $l == en && $s == *zh* ]] && continue
    [[ $l == zh && $s == *en* ]] && continue
    for m in $modes; do
      if [[ $c == parakeet ]]; then
        cmds+=("uv run python -m asr_bench run -e parakeet -s $s -m $m --condition $cond ${ASR_ARGS:-}")
      else
        cmds+=("uv run python -m asr_bench run -e sherpa --model ${MODEL[$c]} -s $s -m $m --condition $cond ${ASR_ARGS:-}")
      fi
    done
  done
  ((${#cmds[@]})) || continue
  script=$(printf '%s\n' "cd $BENCH" "${cmds[@]}")
  LABEL="asr-$c" "$SIM/speech_eval/bench/run_cond.sh" "$cond" -- bash -ec "$script" 2>&1 \
    | grep -E '^\{|^\[run_cond\]|Error|error' || true
done
