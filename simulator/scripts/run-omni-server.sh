#!/usr/bin/env bash
# Start llama-omni-server (MiniCPM-o 4.5) on the iGPU.
#   QUANT=Q8_0 PORT=9060 scripts/run-omni-server.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/third_party/llama.cpp-omni/build-hip/bin/llama-omni-server"
MODEL_DIR="${MODEL_DIR:-/srv/llm/models/MiniCPM-o-4_5-gguf}"
QUANT="${QUANT:-Q4_K_M}"
PORT="${PORT:-9060}"
CTX="${CTX:-8192}"

cd "$ROOT/third_party/llama.cpp-omni"  # relative asset paths (default_ref_audio, pyt2w)
exec "$BIN" \
  --host 127.0.0.1 --port "$PORT" \
  --model "$MODEL_DIR/MiniCPM-o-4_5-$QUANT.gguf" \
  -ngl 99 --ctx-size "$CTX" \
  --repeat-penalty 1.05 --temp 0.7 \
  "$@"
