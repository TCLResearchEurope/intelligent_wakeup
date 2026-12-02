#!/usr/bin/env bash
# Build the Intelligent Wakeup Simulator image; optionally save it as a tar.gz or push it to the registry.
#   docker/build.sh [--save] [--push] [version]
#     version  default: YYYYMMDD-<git short hash>
#     --save   also write dist/intelligent-wakeup-sim-<version>.tar.gz + .sha256 (docker save | gzip)
#     --push   tag and push to $REGISTRY (the k8s deployment pulls from there)
# Inputs (named build contexts), each overridable:
#   BUNDLES_DIR      speech bundle weights          default /srv/llm/speech-bundles (EVO-X2 box)
#   REPLAY_DIR       ready Replay dir (html + timeline.json + audio/); default: staged from $REPLAY_RUN
#   REPLAY_RUN       recorded demo run              default /srv/llm/benchmarks/speech/demo/run5
#   FASTEMBED_CACHE  fastembed cache                default /tmp/fastembed_cache
# Without the EVO box: docker/stage-from-image.sh extracts all three from an earlier image and prints the exports.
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
REPLAY_RUN=${REPLAY_RUN:-/srv/llm/benchmarks/speech/demo/run5}
FASTEMBED_CACHE=${FASTEMBED_CACHE:-/tmp/fastembed_cache}
BASE=${BASE:-python:3.12-slim-bookworm}
[ -z "$(git status --porcelain -- voice_runtime docker deliverables/speech-models)" ] \
  || echo "WARNING: uncommitted changes in voice_runtime/docker/deliverables: the image will not match commit $(git rev-parse --short HEAD)" >&2

if [ -z "${REPLAY_DIR:-}" ]; then
  REPLAY_DIR="$ROOT/data/docker-stage/replay"; rm -rf "$REPLAY_DIR"; mkdir -p "$REPLAY_DIR"
  cp speech_eval/demo/replay/speech-replay.html "$REPLAY_DIR/"
  cp -r "$REPLAY_RUN/timeline.json" "$REPLAY_RUN/audio" "$REPLAY_DIR/"
fi

docker build -f docker/Dockerfile \
  --build-context bundles="$BUNDLES_DIR" \
  --build-context replay="$REPLAY_DIR" \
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
