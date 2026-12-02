#!/usr/bin/env bash
# Router/back-end LLM: Qwen3.8 Flash-Next on gufo (OpenAI-compatible, port 8080).
# AR (no MTP) and 1 session x 32k context to fit next to llama-omni-server
# under the 100 GiB GTT cap (Flash-Next AR peak ~85 GiB, omni ~11 GiB).
set -euo pipefail
GUFO="${GUFO:-$HOME/projects/gufo/build/release/gufo}"
MODEL="${MODEL:-/srv/llm/models/qwen3.8-flash-next-gufo/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf}"
# Reserve CUs 24-39 for the voice model (HSA_CU_MASK restricts this process to CUs 0-23):
# under sustained Flash-Next decode, voice steps stay p90 ~0.8 s instead of ~1.9 s.
export HSA_CU_MASK="${HSA_CU_MASK:-0:0-23}"
exec "$GUFO" serve --port "${PORT:-8080}" --sessions "${SESSIONS:-1}" \
  llm --model "$MODEL" --served-model-name "${MODEL_ID:-qwen3.8-flash-next}" --context "${CTX:-131072}" --think off --cache-ram-bytes $((8<<30)) "$@"
