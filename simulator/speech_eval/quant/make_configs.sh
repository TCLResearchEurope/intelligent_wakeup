#!/bin/sh
# Regenerate the (git-ignored) Voxtral variant configs used by variants/voxtral*.txt.
set -eu
cd "$(dirname "$0")"; mkdir -p configs
V=/srv/llm/models/voxtral/Voxtral-Mini-4B-Realtime-2602
for q in F16 Q8_0 Q6_K Q5_K_M Q5_0 Q4_K_M Q4_0; do python3 mkconfig.py configs/voxtral-$q.toml voxtral.model=$V-$q.gguf; done
python3 mkconfig.py configs/voxtral-Q4_K_M-cu36-39.toml voxtral.model=$V-Q4_K_M.gguf voxtral.hsa_cu_mask=0:36-39
python3 mkconfig.py configs/voxtral-Q4_K_M-cu24-39.toml voxtral.model=$V-Q4_K_M.gguf voxtral.hsa_cu_mask=0:24-39
