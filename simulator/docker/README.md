# Intelligent Wakeup Simulator image (CPU)

One image with everything that runs on the CPU:
- the voice runtime with its web UI (push-to-talk profile, plus typed chat)
- the six push-to-talk speech bundles: Parakeet v3 and Qwen3-ASR for ASR; Kokoro EN, KittenTTS DE/FR and Kokoro ZH for TTS
- the Replay of the recorded demo session (`/replay/`)
- boot checks

The big GPU models stay outside the container, in **gufo** (Qwen3.8 Flash-Next for chat, MiniMax H3 for video).
- **Linux (EVO-X2 box):** the existing services.
- **Windows:** `gufo.exe` from the gufo Windows ZIP, behind **llama-swap**. llama-swap keeps one model loaded at a time and swaps them on request.

```
browser ── http://localhost:8765 ──> [ intelligent-wakeup-sim container: UI, ASR/TTS bundles, memory, Replay, checks ]
                                              │  HTTP (host.docker.internal:8080)
                                              v
                                     llama-swap ──> gufo.exe serve llm   (Qwen3.8)
                                                └─> gufo.exe serve video (MiniMax H3, FFmpeg)
```

## Build and export (on the EVO-X2 box, or anywhere after `stage-from-image.sh`)

```sh
docker/build.sh --save          # -> dist/intelligent-wakeup-sim-<date>-<commit>.tar.gz + .sha256
docker/build.sh --push          # -> GitLab registry, for the Kubernetes profile (../README.md, k8s/)
```

Without `/srv/llm` (any other machine), `docker/stage-from-image.sh <earlier image or its .tar.gz>` pulls
the speech bundles, the fastembed cache and the Replay out of an earlier image and prints the `BUNDLES_DIR` /
`REPLAY_DIR` / `FASTEMBED_CACHE` exports for `build.sh`. The same image runs on Kubernetes, with the LLM in
its own GPU pod (`k8s/`).

Copy the `.tar.gz` **and** its `.sha256` file, together with `docker/windows/`, to the Windows machine.

## Windows

1. **Docker Desktop** (WSL2 backend). Give WSL enough resources in `%UserProfile%\.wslconfig`:
   ```
   [wsl2]
   memory=16GB
   processors=16
   ```
   Then run `wsl --shutdown` and restart Docker Desktop.
2. **gufo:** extract `gufo-vX.Y.Z-windows-x86_64.zip`, keeping the whole folder (see gufo's `BUILD-WINDOWS.md`). Then:
   - Install **llama-swap** (`llama-swap_<ver>_windows_amd64.zip` from its GitHub releases).
   - For video, install an **FFmpeg** build with libx264 and AAC.
   - Copy the models: the Qwen3.8 Flash-Next UD-Q4_K_XL GGUF shards (104 GB) and, optionally, MiniMax H3 (144 GB).
3. **Start the models** (one PowerShell window; it stays in the foreground):
   ```powershell
   .\start-models.ps1 -Gufo C:\iwsim\gufo\gufo.exe -LlamaSwap C:\iwsim\llama-swap\llama-swap.exe `
     -QwenModel D:\models\qwen3.8-flash-next\Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf `
     -H3Dir D:\models\MiniMax-H3 -Ffmpeg C:\iwsim\ffmpeg\bin\ffmpeg.exe
   ```
4. **Load and run the container** (a second window):
   ```powershell
   .\run-iwsim.ps1 -Image .\intelligent-wakeup-sim-<version>.tar.gz   # first time: verifies the sha256, docker load, run
   .\run-iwsim.ps1                                       # later starts
   ```
   It opens http://localhost:8765.
   - **Replay:** http://localhost:8765/replay/
   - **Check report:** http://localhost:8765/api/checks?html

   The Replay works without any LLM. For chat without llama-swap, point `IWSIM_LLM_URL` at any OpenAI-compatible server and use `-Backend fixed`.

## Boot checks

The entrypoint runs `docker/iwsim_check.py` before starting the server. On the first start of an image (per data volume) it runs the **full** set; after that it runs **quick**.

| Section | What it checks |
|---|---|
| integrity | Every shipped file against the sha256 manifest made at build time (code, speech weights, embedding model, Replay). Quick mode checks sizes and hashes files up to 4 MiB; full mode hashes everything. |
| dependencies | Python version; every pinned package in both environments (main, KittenTTS with CPU torch); imports and ONNX Runtime providers; the MCP time server; CPU (AVX2 required, AVX-512/VNNI reported); RAM; disk |
| data | The six push-to-talk bundles (manifest and weight files). Full mode also runs each bundle's own self-test: ASR transcribes its test WAV, TTS synthesises a sentence. Also: the Replay recording, the embedding-model cache, and that the data volume is writable. |
| services | llama-swap reachable, which models it is configured with and which are running; the LLM endpoint. These only ever warn, because they run outside the container. |

A **fail** stops the container (`docker logs intelligent-wakeup-sim` shows the table). Set `IWSIM_CHECK_STRICT=0` to start anyway, or `IWSIM_CHECK=off` to skip the checks.

To run the checks on their own:
```sh
docker run --rm -v iwsim-data:/app/data intelligent-wakeup-sim:latest check full
```

The report is saved to `/app/data/checks/boot-check.{json,html}` and served at `/api/checks`.

## Environment variables

| Variable | Default | |
|---|---|---|
| `IWSIM_SWITCH_BACKEND` | `llama-swap` | `llama-swap`: model switch and video via llama-swap. `fixed`: one LLM, no video. |
| `IWSIM_SWAP_URL` | `http://host.docker.internal:8080` | llama-swap address |
| `IWSIM_LLM_URL` | `http://host.docker.internal:8080/v1` | OpenAI-compatible chat endpoint |
| `IWSIM_LLM_MODEL` | `qwen3.8-flash-next` | |
| `IWSIM_QWEN_ID` / `IWSIM_H3_ID` | `qwen3.8-flash-next` / `minimax-h3` | llama-swap model ids |
| `IWSIM_MEMORY` | `true` | Long-term memory (Mem0, fastembed on CPU) |
| `IWSIM_WEATHER` | `true` | Weather tool (needs internet) |
| `IWSIM_PTT_THREADS` | `4` | CPU threads per speech model |
| `IWSIM_CHECK` | `auto` | `auto`, `quick`, `full` or `off` |
| `IWSIM_CHECK_STRICT` | `1` | `0` = start even if a check fails |

## Not in the container

- **Full-duplex mode** (MiniCPM-o) and **cascade/text modes** (Voxtral streaming STT): these need the Linux HIP builds.
- **GPU memory figures:** the UI cannot read them inside the container.
- **H3 stage detail** (step n/N): it comes from the H3 server log, which is on the host. The progress percentage still works.
