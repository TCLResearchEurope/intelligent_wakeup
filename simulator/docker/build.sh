#!/usr/bin/env bash
# Build the Intelligent Wakeup Simulator image; optionally save it as a tar.gz or push it to the registry.
#   docker/build.sh [--save] [--push] [version]
#     version  default: YYYYMMDD-<git short hash>
#     --save   also write dist/intelligent-wakeup-sim-<version>.tar.gz + .sha256 (docker save | gzip)
#     --push   tag and push to $REGISTRY (the k8s deployment pulls from there)
# Inputs (named build contexts), each overridable:
#   BUNDLES_DIR      speech bundle weights (asr-multi-parakeet-tdt-0.6b-v3-int8/, tts-en-kokoro-82m-v1.0-int8/)
#                    default /srv/llm/speech-bundles (EVO-X2 box)
#   FASTEMBED_CACHE  fastembed cache                default /tmp/fastembed_cache
# Anywhere else: docker/stage-from-image.sh extracts both from an earlier image and prints the exports.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
SAVE=0; PUSH=0
while [ $# -gt 0 ]; do
  case "$1" in --save) SAVE=1; shift ;; --push) PUSH=1; shift ;; *) break ;; esac
done
VERSION=${1:-$(date +%Y%m%d)-$(git rev-parse --short HEAD)}
NAME=intelligent-wakeup-sim
REGISTRY=${REGISTRY:-gitlab-registry.tcl-research.pl/tcl-research/voice-assistant-for-tvs/intelligent_wakeup-sim}
BUNDLES_DIR=${BUNDLES_DIR:-/srv/llm/speech-bundles}
FASTEMBED_CACHE=${FASTEMBED_CACHE:-/tmp/fastembed_cache}
BASE=${BASE:-python:3.12-slim-bookworm}
[ -z "$(git status --porcelain -- voice_runtime docker deliverables/speech-models)" ] \
  || echo "WARNING: uncommitted changes in voice_runtime/docker/deliverables: the image will not match commit $(git rev-parse --short HEAD)" >&2

docker build -f docker/Dockerfile \
  --build-context bundles="$BUNDLES_DIR" \
  --build-context fastembed="$FASTEMBED_CACHE" \
  --build-arg BASE="$BASE" \
  --build-arg IWSIM_GIT_COMMIT="$(git rev-parse HEAD)" \
  --build-arg IWSIM_VERSION="$VERSION" \
  -t "$NAME:$VERSION" -t "$NAME:latest" .
docker image ls "$NAME:$VERSION"

if [ $SAVE = 1 ]; then
  mkdir -p dist
  OUT="dist/$NAME-$VERSION.tar.gz"
  docker save "$NAME:$VERSION" | gzip -1 > "$OUT"
  (cd dist && sha256sum "$(basename "$OUT")" > "$(basename "$OUT").sha256")
  ls -la "$OUT"; cat "$OUT.sha256"
fi
if [ $PUSH = 1 ]; then
  docker tag "$NAME:$VERSION" "$REGISTRY:$VERSION"
  docker tag "$NAME:$VERSION" "$REGISTRY:latest"
  docker push "$REGISTRY:$VERSION"
  docker push "$REGISTRY:latest"
  echo "pushed $REGISTRY:$VERSION — set it in k8s/base/kustomization.yaml (images: newTag)"
fi
