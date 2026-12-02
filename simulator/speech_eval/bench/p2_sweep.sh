#!/usr/bin/env bash
# Phase-2 ASR accuracy/latency sweep (owner: asr). One bench.lock hold per (model, set list).
#
#   speech_eval/bench/p2_sweep.sh [-g] [-t THREADS] [-c idle|llm-decode] [-l LIMIT] "<sets>" <model-key>...
#   -g: all models in ONE lock hold (cheap models; keep a group under ~15 min)
#   e.g. p2_sweep.sh "cmd-de short-de cmd-fr short-fr" pk3 canary180 whisper-turbo
#
# Segment mode = push-to-talk: the whole utterance is available at PTT release, so
# seg_latency_ms (decode time) = latency after release. Language hint = set suffix (-de -> de).
# Runs land in $ASR_DATA/runs/<set>/; collect with speech_eval/bench/p2_collect.py.
set -euo pipefail
SIM=/home/tcl/projects/intelligent_wakeup-sim
BENCH=/home/tcl/projects/aibox-speech-bench
M=/srv/llm/models/asr
P2=$M/sherpa-p2
thr=4; cond=idle; limit=""; group=""
while getopts "gt:c:l:" o; do case $o in g) group=1;; t) thr=$OPTARG;; c) cond=$OPTARG;; l) limit="--limit $OPTARG";; *) exit 2;; esac; done
shift $((OPTIND - 1))
sets=$1; shift

model() {   # key -> "DIR [--kind K]"
  case $1 in
    pk2) echo "$M/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8 --kind nemo_transducer";;
    pk3) echo "$M/sherpa/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8";;
    pk3-i8pw) echo "/srv/llm/models/mlq-p2/parakeet-v3-i8pw-optext --kind nemo_transducer";;   # mlq: int8 w/o depthwise, ORT-optimised ext data
    pk3-i8mm) echo "/srv/llm/models/mlq-p2/parakeet-v3-i8mm --kind nemo_transducer";;   # mlq: MatMul-only int8 encoder
    canary180) echo "$P2/sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8";;
    fc-multi) echo "$P2/sherpa-onnx-nemo-fast-conformer-transducer-en-de-es-fr-14288-int8 --kind nemo_transducer";;
    fc-de-pc) echo "$P2/sherpa-onnx-nemo-transducer-stt_de_fastconformer_hybrid_large_pc-int8 --kind nemo_transducer";;
    kroko-de|kroko-fr|kroko-en) echo "$P2/sherpa-onnx-streaming-zipformer-${1#kroko-}-kroko-2025-08-06";;
    zf-fr) echo "$P2/sherpa-onnx-streaming-zipformer-fr-2023-04-14";;
    whisper-base|whisper-small|whisper-turbo) echo "$P2/sherpa-onnx-${1}";;
    moonshine-en) echo "$M/sherpa/sherpa-onnx-moonshine-base-en-quantized-2026-02-27";;
    qwen3asr) echo "$M/sherpa/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25";;
    sensevoice) echo "$M/sherpa/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17";;
    paraformer) echo "$M/sherpa/sherpa-onnx-paraformer-zh-int8-2025-10-07";;
    zf-zh-en) echo "$M/sherpa/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20";;
    firered2) echo "$M/sherpa/sherpa-onnx-fire-red-asr2-zh_en-int8-2026-02-26";;
    funasr-nano) echo "$M/sherpa/sherpa-onnx-funasr-nano-int8-2025-12-30";;
    omni300) echo "$P2/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-v2-int8-2026-02-05 --kind omnilingual_ctc";;
    cohere) echo "$P2/sherpa-onnx-cohere-transcribe-14-lang-int8-2026-04-01";;
    *) echo "unknown model key $1" >&2; exit 2;;
  esac
}

run() {
  LABEL="$1" "$SIM/speech_eval/bench/run_cond.sh" "$cond" -- bash -c "cd $BENCH && export ASR_DATA=/srv/llm/benchmarks/speech && $2" \
    2>&1 | grep -E '^\{|WER|segments|Error|error|Traceback' | grep -v '^\{' || true
}
gcmds=""
for key in "$@"; do
  if [[ -n ${P2_SKIP:-} && $key =~ $P2_SKIP ]] || [[ -f /home/tcl/projects/intelligent_wakeup-sim/logs/speech-team/asr-p2-skip && $key =~ $(cat /home/tcl/projects/intelligent_wakeup-sim/logs/speech-team/asr-p2-skip) ]]; then
    echo "skip $key"; continue
  fi
  spec=$(model "$key")
  cmds=""
  for s in $sets; do
    lang=${s##*-}
    cmds+="uv run python -m asr_bench run -e sherpa --model $spec --lang $lang -s $s --threads $thr --tag p2-$key-t$thr --condition $cond $limit; "
  done
  if [[ -n $group ]]; then gcmds+="$cmds"; else run "p2-$key" "$cmds"; fi
done
[[ -n $group ]] && run "p2-group" "$gcmds"
exit 0
