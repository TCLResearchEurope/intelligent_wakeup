#!/usr/bin/env bash
# Build llama.cpp-omni (MiniCPM-o 4.5 runtime) with HIP for Strix Halo (gfx1151).
# Toolchain: gufo's nix dev shell (ROCm 10.1 / clr-10.1, hipClang, gcc, cmake, ninja).
#   usage: scripts/build-omni-hip.sh            # configure + build
#          GUFO_DIR=~/projects/gufo scripts/build-omni-hip.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/third_party/llama.cpp-omni"
BUILD="$SRC/build-hip"
GUFO_DIR="${GUFO_DIR:-$HOME/projects/gufo}"

exec nix develop "$GUFO_DIR" -c bash -euo pipefail -c "
  export HIPCXX=\"\$(hipconfig -l)/clang\"
  export HIP_PATH=\"\$(hipconfig -R)\"
  cmake -S '$SRC' -B '$BUILD' -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 \
    -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF
  cmake --build '$BUILD' -j \"\$(nproc)\" --target llama-omni-server llama-omni-cli
  ls -la '$BUILD/bin'
"
