# Intelligent Wakeup Simulator image (CPU)

One image with everything that runs on the CPU:
- the voice runtime with its web UI (push-to-talk, plus typed chat)
- the two speech bundles: Parakeet-TDT 0.6B v3 int8 (ASR, English) and Kokoro-82M v1.0 int8 (TTS, English)
- the memory's embedding model (fastembed multilingual MiniLM) and the MCP time server
- boot checks

The LLM runs outside the container: on Kubernetes it is the `iwsim-llm` Service (llama.cpp + Gemma 4, `../k8s/`).
Any OpenAI-compatible endpoint works (`IWSIM_LLM_URL`).

## Build

```sh
docker/build.sh                 # -> intelligent-wakeup-sim:<date>-<commit>
docker/build.sh --push          # + GitLab registry (what k8s/base pulls)
docker/build.sh --save          # + dist/intelligent-wakeup-sim-<version>.tar.gz + .sha256
```

Inputs: the bundle weights (`BUNDLES_DIR`, default `/srv/llm/speech-bundles`) and the fastembed cache
(`FASTEMBED_CACHE`). Without them, `docker/stage-from-image.sh <earlier image or its .tar.gz>` extracts both from
an earlier image (this project's or aibox-sim's) and prints the exports.

If `~/.docker/buildx` has root-owned files (from an old `sudo docker buildx`), the build fails with
"permission denied". Point buildx at another directory: `BUILDX_CONFIG=/tmp/buildx docker/build.sh`.

## Run with Docker

```sh
docker run -d --name iwsim -p 127.0.0.1:8765:8765 -v iwsim-data:/app/data \
  -e IWSIM_LLM_URL=http://host.docker.internal:8080/v1 --add-host=host.docker.internal:host-gateway \
  intelligent-wakeup-sim:latest
```

## Boot checks

The entrypoint runs `docker/iwsim_check.py` before starting the server. On the first start of an image (per data volume) it runs the **full** set; after that it runs **quick**.

| Section | What it checks |
|---|---|
| integrity | Every shipped file against the sha256 manifest made at build time (code, speech weights, embedding model). Quick mode checks sizes and hashes files up to 4 MiB; full mode hashes everything. |
| dependencies | Python version; every pinned package; imports and ONNX Runtime providers; the MCP time server; CPU (AVX2 required, AVX-512/VNNI reported); RAM; disk |
| data | The two push-to-talk bundles (manifest and weight files). Full mode also runs each bundle's own self-test: Parakeet transcribes its test WAV, Kokoro synthesises a sentence. Also: the embedding-model cache, and that the data volume is writable. |
| services | The LLM endpoint (`/v1/models`). Only ever warns, because it runs outside the container. |

A **fail** stops the container (`docker logs iwsim` / `kubectl logs deploy/iwsim` show the table). Set `IWSIM_CHECK_STRICT=0` to start anyway, or `IWSIM_CHECK=off` to skip the checks.

To run the checks on their own:
```sh
docker run --rm -v iwsim-data:/app/data intelligent-wakeup-sim:latest check full
```

The report is saved to `/app/data/checks/boot-check.{json,html}` and served at `/api/checks`.

## Environment variables

| Variable | Default | |
|---|---|---|
| `IWSIM_LLM_URL` | `http://iwsim-llm:8080/v1` | OpenAI-compatible chat endpoint (the k8s Service) |
| `IWSIM_LLM_MODEL` | `gemma-4-26b-a4b-it` | model id sent with each request |
| `IWSIM_LLM_LABEL` | `Gemma 4 26B-A4B` | shown in the UI |
| `IWSIM_MEMORY` | `true` | Long-term memory (Mem0, fastembed on CPU) |
| `IWSIM_WEATHER` | `true` | Weather tool (needs internet) |
| `IWSIM_PTT_THREADS` | `4` | CPU threads per speech model |
| `IWSIM_TZ` | `Europe/Warsaw` | time zone of the MCP time server |
| `IWSIM_CHECK` | `auto` | `auto`, `quick`, `full` or `off` |
| `IWSIM_CHECK_STRICT` | `1` | `0` = start even if a check fails |
