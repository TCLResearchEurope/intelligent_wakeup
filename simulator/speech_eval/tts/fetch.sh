#!/usr/bin/env bash
# Fetch sherpa-onnx tts-models release assets into /srv/llm/models/tts/p2 (owner: tts). Run with nice -n 19.
#   speech_eval/tts/fetch.sh NAME...      (asset name without .tar.bz2)
set -u
cd /srv/llm/models/tts/p2
for n in "$@"; do
  [ -d "$n" ] && continue
  if curl -sSfL "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/$n.tar.bz2" | tar xjf -; then echo "ok $n"; else echo "FAIL $n"; fi
done
