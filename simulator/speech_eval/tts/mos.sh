#!/usr/bin/env bash
# UTMOS22 + DNSMOS for TTS run dirs (owner: tts). Pinned to 2 cores, 2 threads, nice 19 (DNSMOS onnxruntime ignores
# torch thread caps -> taskset), call it only while holding the bench lock (RSS > 1 GiB, TEAM.md memory safety); sweep.sh/extsweep.sh do.
set -euo pipefail
export MOS_THREADS=2 OMP_NUM_THREADS=2
for r in "$@"; do
  nice -n 19 taskset -c 30,31 /srv/llm/envs/mos/bin/python /home/tcl/projects/aibox-speech-bench/tts_bench/mos.py "$r"
done
