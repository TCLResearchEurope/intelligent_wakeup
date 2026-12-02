# Intelligent Wakeup Simulator (intelligent_wakeup-sim)

Voice assistant simulator: push-to-talk ASR → LLM with tools / MCP / long-term memory → TTS, with a web
UI, session history, a Replay of a recorded demo and boot checks. It started as `aibox-sim` (commit
`f5eafe6`), which ran on an EVO-X2 box. It now has two deployment profiles:

| profile | where | LLM | ASR / TTS |
|---|---|---|---|
| **Kubernetes** (below) | cluster, RTX 3090 nodes `dragon` / `giant` | llama.cpp CUDA: Qwen3.8 Flash-Next (6 × 3090, or 1 × 3090 + RAM) or Gemma 4 26B-A4B (1 × 3090) | speech bundles on the CPU, in the simulator pod |
| **EVO-X2** (rest of this README) | Ryzen AI MAX+ 395, 128 GB unified memory | gufo (HIP) | also full duplex (MiniCPM-o) and Voxtral streaming |

## Kubernetes (RTX 3090)

```
 browser ──kubectl port-forward──► iwsim (CPU pod)                     iwsim-llm (GPU pod)
                                    web UI :8765, push-to-talk     ──►  llama-server :8080, OpenAI API
                                    ASR: Parakeet v3 / Qwen3-ASR        Qwen3.8 Flash-Next UD-Q4_K_XL
                                    TTS: Kokoro / KittenTTS              (or Gemma 4 26B-A4B QAT Q4_0)
                                    memory (Mem0 + Qdrant), MCP time
                                    data: NAS hostPath
```

**Why the stack changed.** gufo is a HIP (AMD) runtime and runs on the EVO-X2's unified memory. A 3090 has
24 GB of VRAM, so the LLM now runs on llama.cpp's CUDA server, which reads the same GGUF and serves the
same OpenAI-compatible API (tool calling via `--jinja`, thinking off via `--reasoning-budget 0`). The
simulator talks to it through `IWSIM_SWITCH_BACKEND=fixed`, so no code paths change. The ASR/TTS bundles
are the same CPU ONNX models as in the Docker image.

**LLM profiles** (`k8s/overlays/`), all on 3090 nodes:

| overlay | model | GPUs | notes |
|---|---|---|---|
| `flash-next` (default) | Qwen3.8 Flash-Next UD-Q4_K_XL, 111 GB | 6 × 3090 | same model as on the EVO box, 128k context. Weights alone are 104 GiB, so 5 cards are too few. |
| `flash-next-cpumoe` | same | 1 × 3090 + ~120 GiB node RAM | MoE experts in RAM (`--cpu-moe`): same answers, fewer tokens/s |
| `gemma` | Gemma 4 26B-A4B-it, QAT Q4_0, 14.4 GB | 1 × 3090 | fallback. MoE with 4B active parameters: fast replies, 64k context |

The `nvidia.com/gpu` request is the only thing that pins cards. A profile pod stays Pending until a
`dragon`/`giant` node has that many 3090s free (`kubectl describe pod -l app=iwsim-llm`).

### Deploy

```sh
# 1. weights -> NAS (/nas/projects/st/models/msowanski/intelligent-wakeup-sim/models), pinned revisions
kubectl create -f k8s/jobs/fetch-models.yaml && kubectl logs -f job/iwsim-fetch-models

# 2. simulator image -> GitLab registry (needs the speech bundles: on the EVO box they are in /srv/llm;
#    elsewhere, extract them from an earlier image first)
docker/stage-from-image.sh ../aibox-sim/dist/aibox-sim-20261201-f5eafe6.tar.gz   # prints the exports
docker/build.sh --push             # then pin the printed tag in k8s/base/kustomization.yaml

# 3. run one profile
kubectl apply -k k8s/overlays/flash-next          # or flash-next-cpumoe / gemma
kubectl rollout status deploy/iwsim-llm --timeout=40m
kubectl port-forward svc/iwsim 8765:8765          # http://localhost:8765 (the mic needs localhost or https)
```

Switching profiles is another `kubectl apply -k` (the LLM pod is recreated; sessions and memories stay
on the NAS). To remove everything: `kubectl delete -k k8s/overlays/<profile>`.

* **Paths.** NAS root `/nas/projects/st/models/msowanski/intelligent-wakeup-sim` (`models/`, `data/`). It
  appears in `k8s/base/llm.yaml`, `k8s/base/sim.yaml` and `k8s/jobs/fetch-models.yaml`. The simulator
  runs as uid 1000, which owns that directory.
* **Boot checks.** The simulator pod runs `docker/iwsim_check.py` before serving (see `docker/README.md`).
  Report: `http://localhost:8765/api/checks?html`. A failing check keeps the pod from starting
  (`IWSIM_CHECK_STRICT=0` overrides that).
* **LLM API from your machine:** `kubectl port-forward svc/iwsim-llm 8080:8080`, then use
  `http://localhost:8080/v1` (e.g. opencode, `clients/opencode/`).
* **Not on k8s (yet):** full duplex (MiniCPM-o, llama.cpp-omni HIP patches), Voxtral streaming STT
  (transcribe.cpp HIP), MiniMax H3 video, and the GPU part of the resource monitor (it reads amdgpu
  sysfs). All of these need CUDA builds first.

---

## EVO-X2 profile

Local multi-agent voice assistant on the EVO-X2 (Ryzen AI MAX+ 395, Radeon 8060S `gfx1151`,
128 GB unified memory). A small **full-duplex** speech model talks to the user; a **router LLM**
listens to the transcript, calls tools / MCP servers / bigger models, and injects the results
back into the speech model, which then says them.

```
 browser mic/cam ──16 kHz PCM──► voice runtime (Python, :8765) ──────────────► browser speaker
                                   │            ▲                    24 kHz PCM
                    1 s chunks +   │            │ speech + text
                    injected text  ▼            │
                     llama-omni-server :9060 — MiniCPM-o 4.5 full duplex (HIP, CUs 0-39)
                                   │
                  same mic audio   ▼
                     ASR: Silero VAD + Parakeet-TDT 0.6B (CPU)
                                   │ user utterance
                                   ▼
                     Router: Qwen3.8 Flash-Next on gufo :8080 (HIP, CUs 0-23), tool calling
                       ├─ get_weather / get_current_time      (built-in)
                       ├─ ask_expert                          (Flash-Next, long answers)
                       ├─ generate_video                      (gufo MiniMax H3, when configured)
                       └─ <server>__<tool>                    (any stdio MCP server)
                                   │ [Tool result] …
                                   └──────────► injected before the next 1 s unit
```

## Text-reply mode (Voxtral → Qwen3.8)

Pick **"Text replies · Voxtral STT → Qwen3.8"** in the page's mode menu. The mic goes to
Voxtral Mini 4B Realtime (streaming STT, transcribe.cpp HIP build, Q4_K_M), Silero VAD ends the
utterance, and Qwen3.8 Flash-Next streams its answer back as text (same tools/MCP; results fed
back into the same turn). MiniCPM-o is not used. Each turn logs its latency
(`uv run scripts/latency_report.py`).

| measured, headless Chromium, 4-turn case | median |
|---|---|
| end of speech → final transcript | 0.88 s |
| end of speech → first reply token | 1.05 s |
| reply complete (plain / with a tool call) | ~2 s / ~5.7 s |

Notes: transcribe.cpp throttles decoding to every 1000 ms by default (+1 s lag); we use 80 ms.
The last word appears ~0.75–0.8 s after speech ends (480 ms model delay + compute), which sets
the transcript floor; `voxtral.delay_tokens` lowers it at some accuracy cost. libtranscribe is
built with the nix toolchain (newer glibc), so it runs in a worker process
(`voice_runtime/stt_worker.py`) under the nix shell's Python. Build: `scripts/build-transcribe-hip.sh`.
With all three models resident GPU memory is ~96 of 100 GiB.

## Cascade voice mode (Voxtral → Qwen3.8 → Kokoro)

Mode **"Voice · Voxtral STT → Qwen3.8 → Kokoro TTS"**: the text mode plus Kokoro-82M v1.0 on
the CPU (kokoro-onnx, voice `af_heart`). The streamed reply is cut into sentences (or early at a
clause break) and each piece is synthesized while Qwen keeps writing. When Qwen opens a tool
call before saying anything, a pre-synthesized "One moment." plays at once. User speech during
playback cancels it (`audio_flush`). Replies use a spoken-style prompt (`text_mode.spoken_suffix`).

| measured, headless Chromium, 4 turns incl. 2 tool turns | median | range |
|---|---|---|
| end of speech → final transcript | 0.89 s | 0.86–0.92 s |
| end of speech → first audio | **1.45 s** | 1.31–1.96 s |
| end of speech → full answer text (tool turns) | ~4.2 s | |

Kokoro via sherpa-onnx 2.x was rejected: it needs a lexicon and silently drops out-of-lexicon
words ("degrees", "Krakow"). Units/symbols are spoken via `tts.clean_for_speech` (°C, km/h, %).
Barge-in needs headphones with "Mute mic while assistant speaks" off.

## Sessions and long-term memory

* **Sessions** (`data/iwsim.db`, SQLite): every conversation is stored (transcript, tool calls,
  latency) and listed in the sidebar. Opening one and talking/typing resumes it: text/cascade
  reload the history into Qwen; duplex gives it to the router and puts the last turns plus
  memories into MiniCPM-o's system prompt. REST: `GET/PATCH/DELETE /api/sessions[/{id}]`.
* **Memory** (`data/memory`): [Mem0](https://github.com/mem0ai/mem0) extracts and deduplicates
  facts with Qwen3.8 on gufo (OpenAI-compatible, `json_object`), fastembed multilingual MiniLM
  on the CPU, embedded Qdrant. Measured: search ~10 ms, a write 1–11 s. Because gufo serves one
  request at a time, writes are queued and done when the conversation has been idle 15 s or the
  session ends -- never in front of a live reply. While there are ≤30 memories all of them go
  into every prompt (vector search with the small embedder missed "lives in Krakow" for "where
  I live"); recalled memories are a system message right before the user turn, so gufo's prompt
  cache still hits (94/101 tokens reused). Memory panel in the sidebar: list, forget, save now.
  REST: `GET /api/memories`, `DELETE /api/memories/{id}`, `POST /api/memories/flush`.

## Resource monitor

Bottom-left of the UI: live CPU / GPU / RAM bar graphs (1 Hz); click for the detailed window
(power, memory bandwidth, temperatures, per-thread CPU, GPU memory per model, process table).
Data: `/proc` + amdgpu sysfs `gpu_metrics` (v3.0) + DRM fdinfo, via `GET /api/system` (2 min
history) and `GET /api/system/stream` (SSE). GPU load is GFX power and DRAM bandwidth: on this
APU `gpu_busy_percent` and gpu_metrics activity read 100% even with every GPU process paused.

## Coding agents (opencode)

Caddy also exposes gufo's OpenAI-compatible API at `https://172.31.4.16/v1` behind an API key
(`/etc/caddy/iwsim.env`, copy in `data/api_key`); gufo runs with a 128k context and the model id
`qwen3.8-flash-next`. Client setup: `clients/opencode/`. Measured: an opencode fix-and-test task
in 26 s; first turn prefills ~10k tokens (~9 s), later turns 0.2–0.4 s to first token.

## Speech benchmarks

The ASR test suite lives in its own repo, `../aibox-speech-bench`. It uses this runtime's
recognizers, and its `e2e` mode streams audio to this server with `?asr_only=1`: transcription only,
no reply, no stored session, no memory writes.

## Run

```sh
scripts/build-omni-hip.sh     # once: builds third_party/llama.cpp-omni with HIP (gufo's nix shell)
cp config.example.toml config.toml
scripts/run-all.sh            # omni server, Flash-Next, voice runtime; `scripts/run-all.sh stop`
# open http://127.0.0.1:8765 (mic needs localhost or https; remote: ssh -L 8765:127.0.0.1:8765 …)
```

Use headphones, or keep "Mute mic while assistant speaks" on: otherwise the model hears itself.

Weights live in `/srv/llm/models`: `MiniCPM-o-4_5-gguf/` (Q4_K_M + audio/tts/token2wav/vision),
`qwen3.8-flash-next-gufo/UD-Q4_K_XL/`, `asr/` (Parakeet int8 + Silero VAD), `piper/` (test TTS).

Tests without a browser:

```sh
uv run scripts/make_case.py --out logs/cases/weather "What's the weather in Warsaw?"   # TTS test input
uv run scripts/e2e_case.py --case logs/cases/weather --config config.toml           # full pipeline
uv run scripts/duplex_probe.py --case <dir> [--inject 9='<|im_start|>system\n…']    # omni server only
```

## Patches to llama.cpp-omni (`patches/`, applied in `third_party/llama.cpp-omni` @ 350a835)

1. **`0001` audio encoder on the iGPU.** ggml registers Strix Halo as `IGPU`; `audition.cpp` only
   asked for `GPU`, so Whisper silently ran on the CPU: 610 ms → **22 ms** per 1 s step.
2. **`0002` duplex text injection + sliding window.** `input.append.input.text` is prefilled
   verbatim (special tokens allowed) right before that second's `<unit>`, as its own
   sliding-window unit. `session.init.config` accepts `sliding_window_mode/high_water/low_water`
   (the `/backend` WebSocket had no way to enable it).

The fork's policy rejects predominantly AI-written PRs, so upstreaming should be done by hand.

## Measured (Q4_K_M, TTS on)

| | |
|---|---|
| Duplex step, audio only / with 1 video frame | ~96 ms / ~330 ms p50 (budget 1000 ms) |
| Same, while Flash-Next decodes continuously, gufo on CUs 0-23 | p50 473 ms, p90 807 ms, 0 steps > 1 s |
| Same, without the CU mask | p50 1485 ms, 20/36 steps > 1 s (falls behind real time) |
| 3 min session with video + sliding window (6000/4500) | 6 slides, p90 562 ms, 0 steps > 1 s |
| ASR (Parakeet int8, 8 CPU threads), 6 s utterance | ~125 ms |
| Router decision (Flash-Next, thinking off) | 0.1–2.5 s; up to ~4 s when calls queue |
| End of question → spoken tool answer (weather) | ~3–3.7 s, with "let me check" after ~0.8 s |
| GPU memory, omni + Flash-Next resident | 93.3 of 100 GiB GTT |

## How the front-end and the router cooperate

* The duplex system prompt (`voice_runtime/config.py`) tells MiniCPM-o to answer small talk itself,
  and for live facts / actions / hard questions to say "let me check" and wait for `[Tool result]`.
  Without that rule it invents answers before results arrive.
* Results are injected as `<|im_start|>system\n[Tool result] name(args): …<|im_end|>\n`; the model
  then speaks them unprompted within ~0.5 s.
* The router runs a short agent loop: failed tool calls go back to the LLM to fix (max 3 rounds);
  successful results are injected immediately.
* If the router decides "no tool" and the front-end is still silent 1.5 s after the user stopped,
  a `[Note] … answer yourself` nudge is injected.

## Known limits / next steps

* **Resource manager is static for now**: memory is planned by start order (omni ~11 GiB +
  Flash-Next ~82 GiB), GPU compute is partitioned with `HSA_CU_MASK`, and one heavy back-end job
  runs at a time. The video model (MiniMax H3, ~40 GiB peak) cannot be resident next to
  Flash-Next: it needs a residency manager that unloads Flash-Next (or switches the router to a
  smaller model) while a video renders. H3 weights are not downloaded yet.
* The first 3 duplex steps of a session (`force_listen_count`) emit no events.
* ASR splits sentences on pauses ≥ 0.35 s; each part is routed separately.
* English tested; the model also speaks Chinese. Other languages untested.
* Pipecat is not used yet; the browser client talks to the runtime directly. A Pipecat
  `FrameProcessor` wrapping `OmniDuplex` would allow WebRTC/telephony transports.
