# syntax=docker/dockerfile:1
# Intelligent Wakeup Simulator (CPU): voice runtime web UI, push-to-talk (Parakeet v3 EN ASR + Kokoro EN TTS bundles),
# typed chat, long-term memory and boot checks. The LLM runs outside (k8s: the iwsim-llm llama.cpp Service).
# Build with docker/build.sh, which passes the named contexts below.
#   --build-context bundles=<speech bundle weights>    asr-multi-parakeet-tdt-0.6b-v3-int8/, tts-en-kokoro-82m-v1.0-int8/
#   --build-context fastembed=<fastembed cache>        embedding model for the memory (no download at run time)
ARG BASE=python:3.12-slim-bookworm

FROM ${BASE} AS base
ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------- Python environments (pinned)
FROM base AS envs
COPY docker/requirements-main.txt /tmp/
RUN python -m venv /opt/venv && /opt/venv/bin/pip install -r /tmp/requirements-main.txt
RUN python -m venv /opt/mcp-time && /opt/mcp-time/bin/pip install mcp-server-time==2026.11.18

# ---------------------------------------------------------------- image
FROM base
RUN useradd -m -u 1000 iwsim
COPY --from=envs /opt/venv /opt/venv
COPY --from=envs /opt/mcp-time /opt/mcp-time
# weights at the paths the bundle manifests name (weights_dir)
COPY --from=bundles asr-multi-parakeet-tdt-0.6b-v3-int8 /srv/llm/speech-bundles/asr-multi-parakeet-tdt-0.6b-v3-int8
COPY --from=bundles tts-en-kokoro-82m-v1.0-int8 /srv/llm/speech-bundles/tts-en-kokoro-82m-v1.0-int8
COPY --chmod=a+rX --from=fastembed models--Qdrant--paraphrase-multilingual-MiniLM-L12-v2-onnx-Q /opt/fastembed_cache/models--Qdrant--paraphrase-multilingual-MiniLM-L12-v2-onnx-Q
COPY --chmod=a+rX --from=fastembed models--Qdrant--bm25 /opt/fastembed_cache/models--Qdrant--bm25
COPY --chmod=a+rX --from=fastembed blobs /opt/fastembed_cache/blobs
# code: the runtime, the two bundles (manifest + run.py) and their shared runner
COPY deliverables/speech-models /app/deliverables/speech-models
COPY voice_runtime /app/voice_runtime
COPY docker /app/docker

ENV PATH=/opt/venv/bin:$PATH \
    FASTEMBED_CACHE_PATH=/opt/fastembed_cache \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 \
    IWSIM_MODES=ptt
ARG IWSIM_GIT_COMMIT=""
ARG IWSIM_VERSION=""
ARG BASE
RUN IWSIM_GIT_COMMIT="$IWSIM_GIT_COMMIT" IWSIM_VERSION="$IWSIM_VERSION" IWSIM_BASE_IMAGE="$BASE" \
    python /app/docker/iwsim_check.py --make-manifest \
 && mkdir -p /app/data/logs && chown -R iwsim:iwsim /app/data \
 && ln -s /app/data/logs /app/logs      # session recordings go to the data volume
LABEL org.opencontainers.image.title="intelligent-wakeup-sim" \
      org.opencontainers.image.description="Intelligent Wakeup Simulator: push-to-talk Parakeet v3 + Kokoro (CPU), chat UI, memory, boot checks" \
      org.opencontainers.image.revision="$IWSIM_GIT_COMMIT" org.opencontainers.image.version="$IWSIM_VERSION"
USER iwsim
WORKDIR /app
VOLUME /app/data
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/api/ui' % os.environ.get('IWSIM_PORT', '8765'), timeout=4)"
ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["serve"]
