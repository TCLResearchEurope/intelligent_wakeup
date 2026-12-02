#!/usr/bin/env bash
# Build transcribe.cpp (Voxtral Realtime streaming STT) as a shared library with HIP for gfx1151.
# Toolchain: gufo's nix dev shell (ROCm 10.1). The Python binding finds the library via
# TRANSCRIBE_LIBRARY=<build>/.../libtranscribe.so (see voice_runtime/stt_voxtral.py).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/third_party/transcribe.cpp"
BUILD="$SRC/build-hip"
GUFO_DIR="${GUFO_DIR:-$HOME/projects/gufo}"

exec nix develop "$GUFO_DIR" -c bash -euo pipefail -c "
  export HIPCXX=\"\$(hipconfig -l)/clang\"
  export HIP_PATH=\"\$(hipconfig -R)\"
  cmake -S '$SRC' -B '$BUILD' -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DTRANSCRIBE_HIP=ON -DAMDGPU_TARGETS=gfx1151 \
    -DTRANSCRIBE_BUILD_SHARED=ON -DTRANSCRIBE_BUILD_TESTS=OFF \
    -DTRANSCRIBE_USE_SYSTEM_BLAS=OFF
  cmake --build '$BUILD' -j \"\$(nproc)\"
  find '$BUILD' -name 'libtranscribe.so*' -o -name 'transcribe-cli' -type f | head
"
