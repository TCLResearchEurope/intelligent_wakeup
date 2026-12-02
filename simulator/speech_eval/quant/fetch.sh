#!/bin/sh
# Download the quantization variants mlq evaluates into /srv/llm/models/<model>/<variant>.
# usage: speech_eval/quant/fetch.sh [parakeet|kokoro|voxtral|minicpm|...]   (resumable, nice'd)
set -eu
M=/srv/llm/models
get() {  # repo file dest_dir
  mkdir -p "$3"
  out="$3/$(basename "$2")"
  [ -s "$out" ] && [ ! -e "$out.part" ] && return 0
  touch "$out.part"
  nice -n 19 curl -sSfL --retry 5 -C - -o "$out" "https://huggingface.co/$1/resolve/main/$2"
  rm -f "$out.part"
}
[ $# -gt 0 ] || set -- parakeet kokoro
for what in "$@"; do case $what in
parakeet)
  R=csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-fp16; D=$M/parakeet-tdt-0.6b-v2/parakeet-sherpa-fp16
  for f in encoder.fp16.onnx decoder.fp16.onnx joiner.fp16.onnx tokens.txt; do get $R $f $D; done
  R=csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2; D=$M/parakeet-tdt-0.6b-v2/parakeet-sherpa-fp32
  for f in encoder.onnx encoder.weights decoder.onnx joiner.onnx tokens.txt; do get $R $f $D; done
  R=handy-computer/parakeet-tdt-0.6b-v2-gguf; D=$M/parakeet-tdt-0.6b-v2/gguf
  for q in F16 Q8_0 Q6_K Q5_K_M Q4_K_M; do get $R parakeet-tdt-0.6b-v2-$q.gguf $D; done ;;
kokoro)
  R=onnx-community/Kokoro-82M-v1.0-ONNX; D=$M/tts/kokoro-v1.0-variants
  for f in model_fp16.onnx model_quantized.onnx model_q8f16.onnx model_uint8.onnx model_q4.onnx; do get $R onnx/$f $D; done ;;
voxtral)
  R=handy-computer/Voxtral-Mini-4B-Realtime-2602-gguf; D=$M/voxtral
  for q in F16 Q6_K Q5_K_M; do get $R Voxtral-Mini-4B-Realtime-2602-$q.gguf $D; done ;;
minicpm)
  R=openbmb/MiniCPM-o-4_5-gguf; D=$M/MiniCPM-o-4_5-gguf
  for q in Q4_0 Q5_K_M Q6_K; do get $R MiniCPM-o-4_5-$q.gguf $D; done ;;
zh)
  R=csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17; D=$M/sensevoice-small/sherpa-onnx-sense-voice-fp32-2024-07-17
  for f in model.onnx tokens.txt; do get $R $f $D; done
  R=csukuangfj/sherpa-onnx-paraformer-zh-2025-10-07; D=$M/paraformer-zh/sherpa-onnx-paraformer-zh-fp32-2025-10-07
  for f in model.onnx tokens.txt; do get $R $f $D; done
  R=handy-computer/SenseVoiceSmall-gguf; D=$M/sensevoice-small/gguf
  for q in F16 Q8_0 Q4_K_M; do get $R SenseVoiceSmall-$q.gguf $D; done
  R=handy-computer/Qwen3-ASR-0.6B-gguf; D=$M/qwen3-asr-0.6b/gguf
  for q in F16 Q8_0 Q4_K_M; do get $R Qwen3-ASR-0.6B-$q.gguf $D; done ;;
*) R=${what%%:*}; rest=${what#*:}; get "$R" "${rest%%@*}" "${rest#*@}" ;;   # repo:file@dir
esac; done
