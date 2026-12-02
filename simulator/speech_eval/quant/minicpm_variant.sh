#!/bin/sh
# Build a MiniCPM-o model dir variant (symlinks) for llama-omni-server, which derives the
# audio/tts/vision/token2wav paths from the directory of -m.
# usage: speech_eval/quant/minicpm_variant.sh <llm-quant> [tts-q8_0]
#   -> /srv/llm/models/MiniCPM-o-4_5-gguf/variants/<llm-quant>[-tts-q8_0]/
set -eu
M=/srv/llm/models/MiniCPM-o-4_5-gguf
Q=$1; T=${2:-}
D=$M/variants/$Q${T:+-tts-$T}
mkdir -p "$D/tts"
ln -sfn "$M/MiniCPM-o-4_5-$Q.gguf" "$D/MiniCPM-o-4_5-$Q.gguf"
for x in audio vision token2wav-gguf; do ln -sfn "$M/$x" "$D/$x"; done
ln -sfn "$M/tts/MiniCPM-o-4_5-projector-F16.gguf" "$D/tts/MiniCPM-o-4_5-projector-F16.gguf"
if [ -n "$T" ]; then
  # quantized TTS LM (head_code kept F16), built with:
  #   llama-quantize --tensor-type head_code=f16 tts/MiniCPM-o-4_5-tts-F16.gguf tts-q8_0/MiniCPM-o-4_5-tts-F16.gguf Q8_0
  ln -sfn "$M/tts-$T/MiniCPM-o-4_5-tts-F16.gguf" "$D/tts/MiniCPM-o-4_5-tts-F16.gguf"
else
  ln -sfn "$M/tts/MiniCPM-o-4_5-tts-F16.gguf" "$D/tts/MiniCPM-o-4_5-tts-F16.gguf"
fi
echo "$D"
