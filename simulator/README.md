# Intelligent Wakeup Simulator (intelligent_wakeup-sim)

Push-to-talk voice assistant simulator on the Kubernetes cluster: hold the mic, speak English, and get a spoken
answer. The LLM can call tools (time, weather, MCP servers) and remembers facts across sessions. Typed chat uses the
same path. Web UI with session history, a memory panel, per-turn latency waterfalls and boot checks.

```
 browser ──kubectl port-forward──► iwsim pod (CPU)                        iwsim-llm pod (1 × RTX 3090)
   mic (hold) ── 16 kHz PCM ──►     ASR  Parakeet-TDT 0.6B v3 int8   ──►  llama.cpp server, OpenAI API
   speaker ◄── 24 kHz PCM ───       TTS  Kokoro-82M v1.0 int8        ◄──  Gemma 4 26B-A4B-it (QAT Q4_0)
                                    tools: time (MCP), weather, ask_expert
                                    memory: Mem0 + fastembed + Qdrant (embedded)
                                    data (sessions, memories): NAS hostPath
```

Derived from `aibox-sim` (commit `f5eafe6`, EVO-X2 box). The full-duplex MiniCPM-o mode, MiniMax H3 video,
Voxtral streaming STT, the other ASR/TTS bundles (DE/FR/ZH, KittenTTS, Piper, Qwen3-ASR, …) and the speech
benchmark reports were removed. They are still in `aibox-sim`.

## How a turn works

1. **Press** (mic button or Space): the ASR and TTS bundles start as child processes (`deliverables/speech-models`,
   `run.py --stdin`) and load while you speak; the mic audio is buffered. After a spoken turn both stay loaded, so
   the next press needs no load. A typed message or the **Release** button unloads them.
2. **Release**: Parakeet transcribes the buffer; the text goes to the LLM with the tool schemas, recalled memories
   and the session history (`voice_runtime/chat_session.py`).
3. The reply streams back; each finished sentence is cleaned for speech (units, dates, markdown:
   `voice_runtime/tts.py`) and synthesized by Kokoro while the LLM keeps writing. If the LLM starts with a tool call,
   "One moment." is spoken first; tool results go back to the LLM in the same turn (max 3 rounds).
4. A timing card shows every stage: model load, ASR, LLM prefill/decode per round, tools, first audio.

## LLM: Gemma 4 26B-A4B on llama.cpp

`google/gemma-4-26B-A4B-it-qat-q4_0-gguf` (14.4 GB): a mixture-of-experts model with 4B active parameters. It
runs on one 3090 with a 64k context and `--parallel 1`, with thinking turned off (`--reasoning-budget 0`) and tool
calling through llama.cpp's `--jinja` chat template. The image is the cluster's existing llama.cpp b11719 CUDA 12.8
build. Measured on `giant` (2026-12-02):

| | |
|---|---|
| load (weights from the NAS) | ~37 s |
| decode | ~135–160 tokens/s |
| prompt (short chat + 2 tools) | 65–300 ms |
| tool calling | single and parallel calls (`time` + `weather` in one turn), streamed; natural answer after the result |

Any other OpenAI-compatible endpoint works: set `IWSIM_LLM_URL` / `IWSIM_LLM_MODEL` / `IWSIM_LLM_LABEL`
(k8s: the `iwsim-llm` ConfigMap in `k8s/base/kustomization.yaml`).

## Deploy (Kubernetes)

```sh
# 1. LLM weights -> NAS (/nas/projects/st/models/msowanski/intelligent-wakeup-sim/models), pinned revision
kubectl create -f k8s/jobs/fetch-models.yaml && kubectl logs -f job/iwsim-fetch-models

# 2. simulator image -> GitLab registry. Needs the two speech bundles' weights and the fastembed cache: on the
#    EVO box they are under /srv/llm; elsewhere, extract them from an earlier image first.
docker/stage-from-image.sh ../aibox-sim/dist/aibox-sim-20261201-f5eafe6.tar.gz   # prints the exports
docker/build.sh --push             # then pin the printed tag in k8s/base/kustomization.yaml (images: newTag)

# 3. run
kubectl apply -k k8s/base
kubectl rollout status deploy/iwsim-llm deploy/iwsim --timeout=15m
kubectl port-forward svc/iwsim 8765:8765          # http://localhost:8765 (the mic needs localhost or https)
```

Remove everything: `kubectl delete -k k8s/base`. Sessions and memories stay on the NAS.

* **Pods.** `iwsim-llm` needs 1 GPU on a `gpu=rtx3090` node (`dragon` / `giant`). It stays Pending until one is free:
  `kubectl describe pod -l app=iwsim-llm`. `iwsim` runs on the CPU (requests 4 cores, 8 GiB) and prefers the same node.
* **Paths.** The NAS root `/nas/projects/st/models/msowanski/intelligent-wakeup-sim` (with `models/` and `data/`)
  appears in `k8s/base/llm.yaml`, `k8s/base/sim.yaml` and `k8s/jobs/fetch-models.yaml`. The simulator runs as
  uid 1000, which owns that directory.
* **Boot checks.** The simulator pod runs `docker/iwsim_check.py` before serving: file integrity, pinned packages,
  both bundles (full mode also runs their self-tests), the embedding model, the data volume and the LLM endpoint.
  Report: `http://localhost:8765/api/checks?html`. A failure keeps the pod from starting (`IWSIM_CHECK_STRICT=0`
  overrides that). See `docker/README.md`.
* **LLM API from your machine:** `kubectl port-forward svc/iwsim-llm 8080:8080`, then use
  `http://localhost:8080/v1`. It has one slot, so other clients queue with the voice turns.

## Run locally (without the cluster's simulator pod)

```sh
uv sync
cp config.example.toml config.toml             # LLM at http://127.0.0.1:8080/v1
kubectl port-forward svc/iwsim-llm 8080:8080 & # or any OpenAI-compatible server
uv run voice-runtime --config config.toml      # http://127.0.0.1:8765
```

The bundles expect their weights under `/srv/llm/speech-bundles/<name>` (or `$SPEECH_BUNDLES_ROOT/<name>`; see
`deliverables/speech-models/README.md`).

## Sessions and long-term memory

* **Sessions** (`data/iwsim.db`, SQLite): every conversation is stored (transcript, tool calls, latency) and listed
  in the sidebar. Opening one and talking/typing resumes it with its history. REST: `GET/PATCH/DELETE /api/sessions[/{id}]`.
* **Memory** (`data/memory`): [Mem0](https://github.com/mem0ai/mem0) extracts and deduplicates facts with the LLM
  (`json_object`), using fastembed multilingual MiniLM on the CPU and embedded Qdrant. Writes are queued and done
  after the conversation has been idle for 15 s, or when the session ends, never in front of a live reply. While
  there are ≤30 memories, all of them go into every prompt; above that, vector search picks them. Memory panel in
  the sidebar: list, forget, save now. REST: `GET /api/memories`, `DELETE /api/memories/{id}`, `POST /api/memories/flush`.

## Layout

| path | |
|---|---|
| `voice_runtime/` | aiohttp server + web UI (`web/index.html`), push-to-talk session, chat/tool loop, memory, MCP tools, system monitor |
| `deliverables/speech-models/` | the two speech bundles (manifest, `run.py`, README) and their shared runner `_runtime/speechbundle.py` |
| `docker/` | simulator image (CPU), entrypoint, container config, boot checks, build / staging scripts |
| `k8s/` | kustomize base (LLM + simulator) and the model download Job |
| `scripts/speech/make_bundle.py` | assemble / verify bundle weights from their manifests |
