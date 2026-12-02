#!/bin/sh
# KL divergence of MiniCPM-o 4.5 LLM-backbone quants vs Q8_0 on EN+ZH FLEURS text (CPU, niced).
# usage: speech_eval/quant/kld_minicpm.sh base | <variant.gguf>...
set -eu
SIM=/home/tcl/projects/intelligent_wakeup-sim
B=$SIM/third_party/llama.cpp-omni/build-hip/bin
M=/srv/llm/models/MiniCPM-o-4_5-gguf
TXT=$SIM/reports/speech/data/mlq/kld-text-en-zh.txt
OUT=$SIM/reports/speech/data/mlq/kld
mkdir -p $OUT
run() { nice -n 19 nix develop ~/projects/gufo -c env LD_LIBRARY_PATH=$B $B/llama-perplexity -dev none -ngl 0 -t 8 -c 512 --chunks 16 -f $TXT "$@"; }
if [ "$1" = base ]; then
  run -m $M/MiniCPM-o-4_5-Q8_0.gguf --kl-divergence-base $M/kld/base-q8_0.kld > $OUT/base-q8_0.log 2>&1
  exit
fi
for v in "$@"; do
  n=$(basename "$v" .gguf)
  run -m "$v" --kl-divergence-base $M/kld/base-q8_0.kld --kl-divergence > $OUT/$n.log 2>&1
  grep -E "Mean PPL|Mean    KLD|Same top|ln\(PPL" $OUT/$n.log | head -6
done
