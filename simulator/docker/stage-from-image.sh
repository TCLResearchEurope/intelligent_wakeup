#!/usr/bin/env bash
# Extract the image build inputs (Parakeet v3 + Kokoro EN bundle weights, fastembed cache) from an earlier image,
# so the image can be rebuilt on a machine without the EVO-X2 box's /srv/llm.
#   docker/stage-from-image.sh <image ref | image .tar.gz> [out dir]
#     e.g. docker/stage-from-image.sh ../aibox-sim/dist/aibox-sim-20261201-f5eafe6.tar.gz
#          docker/stage-from-image.sh intelligent-wakeup-sim:latest
# Works for images of this project and of its predecessor (aibox-sim).
# Then build with the printed exports: docker/build.sh [--push]
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SRC=${1:?usage: $0 <image ref | image .tar.gz> [out dir]}
OUT=$(realpath -m "${2:-$ROOT/data/docker-stage/from-image}")
if [ -f "$SRC" ]; then
  if [ -f "$SRC.sha256" ]; then (cd "$(dirname "$SRC")" && sha256sum -c "$(basename "$SRC").sha256"); fi
  SRC=$(docker load -i "$SRC" | sed -n 's/^Loaded image: //p' | tail -1)
  [ -n "$SRC" ] || { echo "docker load gave no image name" >&2; exit 1; }
fi
echo "staging from $SRC into $OUT"
rm -rf "$OUT"; mkdir -p "$OUT"
CID=$(docker create "$SRC")
trap 'docker rm -f "$CID" >/dev/null' EXIT
mkdir -p "$OUT/bundles"
for b in asr-multi-parakeet-tdt-0.6b-v3-int8 tts-en-kokoro-82m-v1.0-int8; do
  docker cp "$CID:/srv/llm/speech-bundles/$b" "$OUT/bundles/$b"
done
docker cp "$CID:/opt/fastembed_cache" "$OUT/fastembed"
du -sh "$OUT"/*
cat <<EOF

export BUNDLES_DIR=$OUT/bundles FASTEMBED_CACHE=$OUT/fastembed
docker/build.sh            # add --push to publish for k8s
EOF
