# 05 — Platform ops: devices, contention, stability, runbook (v2)

Owner: devops. v2 (phase 2, 30 Nov): adds the cold/warm load harness (§6), memory-pressure scenario (§7), the bundle
format and the ready-to-run bundles (§8), the dictation soak and load/unload cycle tests (§9), the ZH contention rows
(§2) and the bundle-level offline check (§4). Status: DRAFT (numbers are filled in only from runs whose raw data is in
`reports/speech/data/devops/`; sections marked *pending* have no data yet).

## Phase 2 at a glance
- **Bundles**: 16 ready-to-run CPU bundles in `deliverables/speech-models/` (14 shippable + 2 deprecated Piper; ASR: Parakeet v2 EN, Parakeet v3 EN/DE/FR i8pw + i8mm-dictation,
  Canary-180M-flash EN/DE/FR, FastConformer-DE P&C, Qwen3-ASR-0.6B ZH/EN/DE/FR; TTS: Kokoro EN/FR/ZH, KittenTTS 2 DE/FR,
  Piper 1.5 DE/FR/EN). Fun-ASR-Nano not bundled: weights licence unconfirmed (§8.1).
  Each has a manifest with sha256 of its weights, licence and metrics, the same CLI, and an offline check that PASSES (§8, §4).
- **Kill-and-reload is cheap on a healthy box**: cold (page cache evicted) vs warm reload differ by only 0.02–0.26 s;
  ready in 0.19 s (Kokoro optext) to 1.9 s (Qwen3-ASR) (§6). **Reloading under memory pressure is not**: 5–56 s, and the pressure
  test itself caused a global OOM that killed the user session. Kill speech early, gate reloads on free memory, and set
  `oom_score_adj`/cgroup limits (§7).
- **No leaks**: 200 in-process load/unload cycles and 50 kill-and-reload cycles per engine (unload + `malloc_trim` frees
  everything) (§9.1). A 65-min dictation soak (10.8 h of audio + TTS + LLM decoding) showed 0 errors, flat latency and
  WER, and the LLM −1.2 %. Engine RSS grows in steps to a plateau: budget ~1.9 GiB for Parakeet dictation (§9.2).

## 0. Tools (all in `scripts/speech/`, `speech_eval/soak/`)

| tool | what |
|---|---|
| `svc.sh status\|health\|verify` | pid, uptime, health, RSS, GPU mem (DRM fdinfo), CU mask; `verify` compares running cmdlines + gufo CU mask with `logs/speech-team/baseline-services.txt` |
| `svc.sh stop\|start <all\|gufo\|omni\|voice>`, `restore-baseline` | under the bench lock only (refuses otherwise); logs to `logs/speech-team/services.log`; closes inherited fds before starting daemons; GTT headroom check; `SVC_GUFO_CU_MASK=none\|0:a-b` for experiments; `restore-baseline` restarts anything whose cmdline/mask differs |
| `llm_load.py` | standard background LLM load: Flash-Next on gufo, streamed `/v1/completions`, `ignore_eos`, 256 tokens/request, prefix-cached prompt (≈ pure decode); `--mode mixed` adds an uncached ~2k-token prefill every 4th request. Per-request JSONL with gufo's own decode tok/s |
| `memsample.py [-- cmd]` | sampler/wrapper: per-process-tree RSS/PSS/CPU%/threads, GPU memory (amdgpu fdinfo), NPU BO memory (amdxdna fdinfo), GTT/VRAM, gpu_metrics v3 (socket/CPU/GFX/NPU W, DRAM + NPU bandwidth, NPU activity + clock), Tctl; CSV + peak summary JSON |
| `npu_prep.sh hold\|status\|release` | NPU prerequisites: pin GPU fabric clock (fclk) at top level, NPU pmode `performance`, NPU runtime-PM on |
| `npu_validate.sh` | xrt-smi validate (GPU idle and GPU decoding), flm validate, LLM tok/s with fclk auto vs held |
| `contention.sh <cond>…` + `contention_report.py` | speech-alone → LLM-alone (pre) → speech+LLM → LLM-alone (post), one bench-lock hold per condition |
| `evict.py <files/dirs>` | evict files from the page cache without root (`posix_fadvise(DONTNEED)`), MiB resident before/after via `mincore`; `--check-only` |
| `loadtime.py --cold N --warm M --evict DIR --ready RE --result RE -- cmd` | cold/warm (re)load harness for any command: spawn, ready, first result, exit, whole-tree peak RSS, `ru_maxrss`, residency before each run (§6) |
| `bundle_load.sh <bundle>` | standard cold / full-cold / warm measurement of a bundle's `run.py` selftest |
| `memhog.py --leave-avail G` + `mempressure.sh <bundle>` | anonymous-memory hog that grows until MemAvailable = G GiB (MiniMax-style LLM stand-in) and the reload-under-pressure experiment (§7) |
| `make_bundle.py`, `deliverables/speech-models/offline_check.sh` | assemble/verify bundles, per-bundle offline check (§8) |
| `speech_eval/soak/dictation_soak.{py,sh}`, `cycle_test.py`, `cycle_all.sh` | long-form ASR soak through the bundle CLI with TTS + LLM load; 200× load/unload in-process and kill-and-reload cycles (§9) |
| `speech_eval/soak/speech_loop.py` | continuous speech workload: VAD + ASR (Parakeet CPU / HTTP e.g. FLM NPU / WS to the running runtime's Voxtral) + Kokoro TTS of every transcript, real-time or max pace; JSONL per utterance |
| `speech_eval/soak/soak.sh` + `soak_report.py` | multi-hour soak with LLM load, sampler, health + dmesg checks; drift/leak analysis |

## 1. Device enablement

Box: GMKtec EVO-X2, Ryzen AI MAX+ 395, 128 GB LPDDR5X unified, Ubuntu 24.04.5, kernel 7.0.0-42-generic,
BIOS EVO-X2 1.11. Kernel cmdline `ttm.pages_limit=26214400 ttm.page_pool_size=26214400` (= 100 GiB GTT).

### CPU
| item | state | source |
|---|---|---|
| topology | 16 cores / 32 threads, SMT on, 2 CCDs with 32 MiB L3 each: CCD0 = cpus 0-7,16-23, CCD1 = cpus 8-15,24-31; one NUMA node | `lscpu -e`, sysfs `cache/index3/shared_cpu_list` |
| frequency | amd-pstate-epp `active`, governor `performance`, EPP `performance`, 0.625–5.19 GHz; power-profiles-daemon `performance` | sysfs cpufreq |
| affinity today | gufo, omni, voice-runtime all unpinned (0-31) | `taskset -p` |
| LLM CPU use | gufo uses ~2 cores (193–200 % CPU) while decoding on the GPU | memsample `gufo_cpu_pct_mean` in `llm_idle_mask23.res.json` |
| thermals | Tctl 88–97 °C during multi-threaded CPU benchmarks + LLM decode (socket ~85 W) — the box runs at its thermal/power limit whenever CPU speech and LLM run together | `*.res.json` (`tctl_c_peak`, `socket_w_mean`) |

Recommendation: speech CPU work ≤ 8 threads, pinned to one CCD (CCD1, `--affinity 8-15,24-31` /
`taskset -c 8-15,24-31`), so its L3 traffic stays off the CCD the LLM host threads use; measured effect in §2.

### GPU (Radeon 8060S, gfx1151, 40 CUs)
| item | state |
|---|---|
| ROCm | system `/usr/bin/rocminfo` cannot create the GPU agent ("Agent creation failed", CPU agent only). Working stack = gufo's nix dev shell: ROCr runtime 1.21, `hipconfig --version` 7.16.0, gfx1151 agent with 40 CUs, max 2900 MHz; it also lists the NPU as an HSA agent (`RyzenAI-npu5`, Device Type DSP) — which is why every ROCm process (gufo, omni, Voxtral worker) keeps an fd on `/dev/accel/accel0` |
| memory | VRAM carve-out 1 GiB; GTT 100 GiB (ttm limit). Baseline stack GTT (DRM fdinfo): gufo 82.4 GiB (80.7 GiB before a restart today), omni 11.2 GiB, Voxtral stt_worker 4.5 GiB → 98.1/100 GiB used, **~2 GiB free**. Any GPU speech model beyond Voxtral needs omni (or Voxtral) stopped |
| CU partitioning | gufo runs with `HSA_CU_MASK=0:0-23` (24 of 40 CUs); CUs 24-39 left for speech/duplex. LLM-alone decode cost of the mask: 24.3 tok/s (mask 0-23) vs 26.7 tok/s (all CUs) median, −9 %. gufo's own reference (AR tg128, quiet box) is 28.3 tok/s |
| clocks | sclk 600–2900 MHz auto; fclk pinned at 2000 MHz (level 7) by `npu_prep.sh hold` since 12:36 (see NPU) |

Data: `data/devops/llm_idle_mask23.*`, `llm_idle_mask39.*` (120 s each; another team job was using ~7 CPU cores at
the time, so these are slightly pessimistic; re-measured as the pre/post windows of every contention condition in §2).

### NPU (XDNA2, RyzenAI-npu5, aie2p, 8 columns / 6x8 topology)
| item | state |
|---|---|
| kernel driver | in-tree `amdxdna` (kernel 7.0.0-42), running NPU FW 1.1.2.65 (`xrt-smi examine`; modinfo lists `amdnpu/17f0_1{0,1}/npu_7.sbin`), device `/dev/accel/accel0` (root:render 660; user in `render`) |
| XRT | 2.25.0 from Ubuntu noble packages (`libxrt2`, `libxrt-npu2`, `libxrt-utils-npu`, `python3-xrt`); no `/opt/xilinx` |
| validate | `xrt-smi validate -r all`: **PASSED** with gufo idle (GEMM INT8 51.0 TOPS, latency 64 µs, throughput 63 514 op/s) and while gufo decodes (51.0 TOPS, 60 µs, 61 225 op/s); no hang (`data/devops/npu_validate_20261126_1225.log`) |
| safety | gufo-npu-main found that a GPU fabric-clock change while the NPU is busy can hang the machine. `scripts/speech/npu_prep.sh hold` pins fclk at its top level, sets NPU pmode `performance` and runtime PM `on` (all reset at boot). The pin did not change LLM decode measurably (22.57 vs 22.49 tok/s, 60 s each). **Productisation: run `npu_prep.sh hold` (or the same three writes in a systemd unit) at boot before any NPU service** |
| FastFlowLM | portable v1.0.14 (no root, no .deb) at `/srv/llm/envs/flm/1.0.14` (installed by mlq): `flm validate` OK (aie2p, 8 columns, amdxdna 0.7, memlock limit 15 929 MB — enough, the documented "unlimited" was not needed). Speech models: `whisper-v3:turbo` (Q4_1) and `r2t2:1.7b` ASR, weights in `/srv/llm/models/flm`. Serves OpenAI `/v1/audio/transcriptions` (`flm serve --asr …`, default port 52625). No TTS/VAD on FLM |
| other stacks | Ryzen AI SW / ONNX Runtime VitisAI EP, IREE-AIE, mlir-aie (IRON): not installed; mlq evaluates the pip-installable ones in `/srv/llm/envs/npu-*` (`04-quantization.md`). gufo-npu-main shows mlir-aie GEMM xclbins via XRT work on this box |
| monitoring | NPU power/activity/clock come from amdgpu `gpu_metrics` v3 (`npu_w`, `npu_activity_*`, `npuclk_mhz` in memsample); NPU buffer memory from amdxdna DRM fdinfo |

## 2. Contention: what speech costs the LLM (and vice versa)

Method (`scripts/speech/contention.sh`, one bench-lock hold per condition, 26 Nov 17:02–20:01, fclk pinned):
speech alone 60 s → `llm_load.py` (Flash-Next, 256-token requests, cached prompt, gufo `HSA_CU_MASK=0:0-23`)
15 s warm-up → LLM alone 60 s (pre) → LLM + speech 60 s (during) → LLM alone 60 s (post). LLM tok/s = median of
gufo's server-side decode rate over requests entirely inside a window (5–6 requests per window); slowdown =
1 − during / mean(pre, post). Speech input: LibriSpeech test-clean utterances with 1 s gaps (real-time pace =
a user talking almost continuously; `max` = back-to-back, worst case). Kokoro in the cascade speaks the ASR
transcript of every utterance. Raw: `data/devops/contention/` (`summary.json` + per-condition JSONL/CSV).

| condition | speech device / threads | LLM tok/s pre / during / post | **LLM slowdown** | speech CPU % (100 = 1 core) | ASR latency p50/p90 alone → with LLM (s) | Kokoro TTFA p50 alone → with LLM (s) |
|---|---|---|---|---|---|---|
| cpu_asr4_rt | Parakeet int8, 4 thr, real time | 28.8 / 28.8 / 28.8 | **0.3 %** | 21 | 0.74/0.91 → 0.83/1.10 | – |
| cpu_asr8_rt | Parakeet int8, 8 thr, real time | 28.7 / 28.6 / 28.7 | **0.2 %** | 36 | 0.73/0.83 → 0.80/0.99 | – |
| cpu_cascade_rt | Parakeet 4 + Kokoro 4 thr, real time | 28.8 / 28.7 / 28.8 | **0.4 %** | 93 | 0.74/0.87 → 0.80/1.04 | 0.30 → 0.58 |
| cpu_cascade_rt_ccd1 | same, pinned to CCD1 (8-15,24-31) | 28.8 / 28.6 / 28.8 | **0.7 %** | 93 | 0.75/0.88 → 0.86/1.14 | 0.32 → 0.51 |
| cpu_cascade_max | Parakeet 8 + Kokoro 8 thr, back-to-back | 28.8 / 24.9 / 28.8 | **13.5 %** | 1038 | (queue-bound) | 2.08 → 2.83 |
| cpu_tts8_max | Kokoro 8 thr, back-to-back | 25.4 / 22.3 / 25.2 | **11.7 %** | 776 | – | 0.29 → 0.41 |
| gpu_voxtral_rt | Voxtral 4B Q4_K_M HIP (running stt_worker, **no CU mask**), real time | 28.8 / 21.4 / 28.8 | **25.9 %** | 4 (+53 worker) | 0.87/1.07 → 0.89/1.09 (server `stt_ms`) | – |
| gpu_duplex_rt | MiniCPM-o 4.5 duplex steps (omni, no CU mask), real time | 28.8 / 24.6 / 28.8 | **14.7 %** | 0 | (step stats lost, see note) | – |
| zh_qwen3_cascade4_rt | ZH: Qwen3-ASR-0.6B int8 4 thr + Kokoro v1.0 (kokoro-onnx, misaki ZH G2P) 4 thr, real time | 28.8 / 28.7 / 28.8 | **0.6 %** | 82 | 1.03/1.20 → 1.35/1.71 | 0.34 → 0.81 |
| zh_qwen3_cascade8_rt | same, Qwen3-ASR 8 thr | 28.8 / 28.5 / 28.8 | **1.0 %** | 109 | 0.98/1.14 → 1.27/1.59 | 0.34 → 0.76 |
| zh_qwen3_cascade4_max | same as cascade4, back-to-back | 28.8 / 25.3 / 28.8 | **12.3 %** | 701 | 1.42/2.14 → 2.17/3.07 (queue-bound) | 1.13 → 0.92 |

ASR latency = wall time from the moment the VAD-end sample was fed to the final transcript, so it includes the
VAD's 0.6 s min-silence wait (`config.asr.min_silence_s`); compute-only RTF for Parakeet rose from 0.025 to 0.047
(4 thr) under LLM load. Kokoro RTF in the real-time cascade rose from 0.13 to 0.29.

The three `zh_qwen3_*` rows (27 Nov 03:18–05:25, Chinese conversational audio `soak-conv-zh`, Kokoro ZH replies from
`tts-soak-zh.jsonl`; 10–11 LLM requests per window) were collected at the end of phase 1 and first written up here
(`contention_report.py` → `summary.json`). Qwen3-ASR is an autoregressive decoder, so its RTF (0.08–0.09 alone) is 3–4×
Parakeet's and it doubles under LLM load (0.17): ZH ASR latency p50 +0.3 s with the LLM decoding. LLM cost of real-time
ZH speech ≤ 1 %; 8 ASR threads buy only 0.05 s of latency (alone) and cost the LLM 0.4 % more.

Findings
1. **Real-time CPU speech is almost free for the LLM** (≤ 0.7 %, inside the run-to-run noise of ±0.1 tok/s).
   Pinning the cascade to CCD1 brought no benefit; 4 vs 8 Parakeet threads makes no LLM difference.
2. **Saturated CPU speech costs 12–14 %**, and so did an unrelated 7-core background job (LLM-alone 24.3 vs
   28.8 tok/s quiet). The mechanism is the shared package power limit, not only DRAM bandwidth: socket power
   stays at ~85 W in every condition, and GFX power falls from ~45 W (CPU idle) to 11–16 W when the CPU is busy
   (`gfx_w_mean`, `cpu_w_mean` in `summary.json`). Cap speech CPU use (threads, batching, no back-to-back synthesis)
   rather than pinning.
3. **GPU speech costs the most**: Voxtral on the GPU −26 % (its worker runs without a CU mask, so it competes for
   gufo's CUs 0-23 — `[voxtral] hsa_cu_mask = "0:24-39"` is the first thing to try), MiniCPM-o duplex −15 %
   with gufo masked to 0-23. The LLM-only cost of the mask itself is ~9 % (§1). So option "hybrid duplex" costs
   the LLM ≈ 15 % while it streams; the CPU cascade < 1 %.
4. Speech side under LLM load: CPU ASR latency +0.06–0.1 s p50, Kokoro TTFA roughly doubles (0.30 → 0.58 s) in the
   real-time cascade; still well inside a conversational budget.

Note: `gpu_duplex_rt` used `scripts/duplex_probe.py`, which prints its per-step latencies only at the end; the 60 s
window killed it first, so only the LLM side is valid (duplex step times under LLM load are in README: p50 473 ms,
p90 807 ms with gufo masked).

## 3. Soak: CPU cascade, 2 h, LLM decoding the whole time

Run `cascade_cpu_2h` (26 Nov 22:31 → 27 Nov 00:32, bench lock held, announced), command:
`speech_eval/soak/soak_cascade.sh 2` = 3-min pilot, then `soak.sh` with
`speech_loop.py --asr parakeet --asr-threads 8 --tts kokoro --tts-threads 4 --tts-replies tts-soak-en.jsonl --pace realtime`
on data's `soak-conv-en.wav` (1.5 h of real conversational EN speech, 36 % silence, music/noise beds; looped once
to fill 2 h) while `llm_load.py` kept Flash-Next decoding (gufo mask 0-23); `memsample.py --services` every 5 s,
`svc.sh health` + kernel log (`journalctl -k`, amdgpu/amdxdna/OOM/hang patterns) every 60 s. After every user
utterance Kokoro speaks the next assistant reply from data's `tts-soak-en.jsonl` (realistic replies incl.
text-normalisation cases) — 4 874 s of synthesized audio in 7 200 s, i.e. the "assistant" talks ~68 % of the
time: a heavy conversational duty cycle. fclk pinned (NPU idle).
Raw: `data/devops/soak/cascade_cpu_2h/` (`speech.jsonl`, `llm.jsonl`, `res.csv`, `health.log`, `summary.json`,
`report.txt` = 10-min buckets). Pilot (3 min) in `soak/pilot/`.

| metric | result |
|---|---|
| utterances / TTS replies | 1 336 / 1 330 (104–120 per 10 min, no queue build-up: ASR and TTS queue depth max 0) |
| ASR (Parakeet 8 thr) latency end-of-speech → text | p50 0.783 s, p90 0.864 s, p99 0.976 s, max 1.089 s (includes the 0.6 s VAD silence wait); RTF p50 0.043–0.046 |
| Kokoro TTFA (text ready → first sentence) | p50 0.773 s, p90 1.178 s, p99 2.549 s; RTF p50 0.28–0.30 |
| latency drift (10-min buckets, least-squares) | ASR p50 −0.005 s/h, ASR p90 −0.010 s/h, TTFA p50 −0.011 s/h, RTF ±0.003/h → **no drift** |
| Flash-Next decode during the soak | 807 requests, 0 errors; median 28.71 tok/s (p10 28.63, p90 28.79, min 28.27) vs 28.82 just before → −0.4 %, flat over 2 h (−0.02 tok/s/h) |
| speech process RSS | 1.46 GiB at start → 2.07 GiB at 20 min → 2.15 GiB at 2 h; slope over the 2nd hour **+0.037 GiB/h** (≈ 38 MiB/h, still settling: ORT arenas / allocator growth; worth a longer run before calling it a leak) |
| services | gufo RSS 2.968 → 2.969 GiB, omni 1.389, voice-runtime 1.935, Voxtral worker 0.255 GiB, all constant; GTT 98.29 GiB constant; MemAvailable 15.4 → 15.1 GiB; swap unchanged |
| errors / crashes | ASR 0; TTS 18 (all `KokoroTts has no attribute _zh`: my harness built KokoroTts without its new ZH init after a teammate added Chinese support mid-day — harness bug, fixed in efac749, not an engine failure); 0 crashes; 120/120 health checks OK; 0 kernel-log lines (no amdgpu/amdxdna/OOM events) |
| thermals / power | Tctl 75.6 → max 81.9 °C, GPU edge max 82.6 °C; socket 85 W (power-limited) throughout; GFX ~35–39 W, CPU 6–11 W |

Verdict: the CPU cascade at a heavy conversational duty cycle runs 2 h with flat latency, flat LLM throughput
(−0.4 %), no errors from the engines, no service memory growth and moderate temperatures. Open item: the speech
process's own RSS grows slowly (+38 MiB/h in hour 2) — re-check in a ≥6 h run before release; restart-per-day is a
cheap mitigation. Baseline verified right after the run (`restore.txt`: all cmdlines match, all healthy).
The hybrid-duplex soak was not run (time); its LLM cost is in §2.

## 4. Offline operation

**Bundles (phase 2).** `deliverables/speech-models/offline_check.sh <bundle>` runs the bundle's selftest under
`strace -f -e trace=%network,openat` with offline env (`HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, telemetry off), all
HTTP(S)/ALL proxies pointing at a dead local port, a throw-away empty `HOME`/`XDG_CACHE_HOME` (catches hidden per-user
caches such as `~/.cache/huggingface`) and `env -i`. PASS = selftest correct, **no AF_INET/AF_INET6 socket() at all**,
no non-loopback connect/sendto, no file opened outside {weights dir, Python env, repo, /usr /lib /etc /proc /sys /dev /tmp}.
Every bundle built so far PASSES (0 inet sockets, 0 connects, 0 files outside; raw:
`data/devops/bundles/<name>/offline/{report.json,strace.txt}`). The weights a bundle actually opens are listed in
`report.json` (`weights_files_opened`) — e.g. Kokoro opens only `model_quantized.onnx` + `voices-v1.0.bin`.
This is no-root evidence for the exercised path; the root-only network-namespace test is not used on this box.

**Full voice-runtime stack (phase 1).** The no-sudo stack check (`scripts/speech/offline_check.sh`, strace on omni,
gufo, voice runtime and children, default vs offline env) was written and queued in phase 1 but **never ran** (the
team stopped after a session loss; `data/devops/offline/` holds only the earlier failed `unshare` attempt:
`unshare: write failed /proc/self/uid_map: Operation not permitted`). It is not re-run in phase 2 because the BU
does not take our pipeline; the bundle check above covers what is delivered. Known online dependencies of the
stack from code reading: the `weather`/web tools (internet by design), MCP servers started via `uvx` (needs `UV_OFFLINE=1`
+ a pre-populated uv cache), fastembed model cache in `/tmp/fastembed_cache` (must be pre-seeded).

## 5. Runbook for BU integration

### 5.1 Install (one box, Ubuntu 24.04, kernel ≥ 7.0 with in-tree amdxdna)
1. Kernel cmdline: `ttm.pages_limit=26214400 ttm.page_pool_size=26214400` (100 GiB GTT); reboot once.
2. Groups: user in `render` and `video` (GPU `/dev/kfd`, `/dev/dri/renderD128`; NPU `/dev/accel/accel0`).
3. NPU runtime: XRT 2.25 NPU packages (`libxrt2 libxrt-npu2 libxrt-utils-npu`), check `xrt-smi examine`
   (NPU FW ≥ 1.1.0; ours 1.1.2.65). FastFlowLM portable tarball unpacked to `/srv/llm/envs/flm/<ver>` (no root).
4. GPU toolchain: gufo's nix flake (`nix develop ~/projects/gufo`) provides ROCm/HIP for gfx1151; the distro
   `rocminfo` does not see the GPU. Build: gufo (`~/projects/gufo`, release preset), `scripts/build-omni-hip.sh`,
   `scripts/build-transcribe-hip.sh`.
5. Python runtime: `uv sync` in the repo (sherpa-onnx, kokoro-onnx, onnxruntime CPU, mem0, fastembed …).
6. Weights under `/srv/llm/models` (see README). Pre-seed every cache that would otherwise download on first
   use (see §4 Offline) — notably the fastembed model cache, which today lives in `/tmp/fastembed_cache`.

### 5.2 Configure (device / quantisation)
- `config.toml` (copy of `config.example.toml`): `[asr] threads`, `[voxtral] model/hsa_cu_mask`, `[tts] voice`,
  `[llm] base_url`, `[memory]`, `[tools]` (disable `weather` for strictly offline use).
- GPU partition: LLM `HSA_CU_MASK=0:0-23` (`scripts/run-router-llm.sh`), speech/duplex GPU work on CUs 24-39.
- CPU speech: ≤ 8 threads, pinned to CCD1 (`taskset -c 8-15,24-31`).
- NPU: run `scripts/speech/npu_prep.sh hold` at boot (fclk pin, pmode performance, runtime PM on) before any
  NPU service; then e.g. `flm serve … --asr whisper-v3:turbo`.
- Memory order: omni (~11 GiB) before gufo (~82 GiB); only ~2 GiB GTT stay free with the full stack.

### 5.3 Start / stop / status
```sh
scripts/run-all.sh                     # cold start of the stack (omni -> gufo -> voice runtime)
scripts/speech/svc.sh status           # pid, health, RSS, GPU mem, CU mask
scripts/speech/svc.sh verify           # cmdlines + CU mask == baseline snapshot, health
flock -o logs/speech-team/bench.lock scripts/speech/svc.sh restore-baseline   # repair (restarts what differs)
```
Start-up times measured: gufo ~20 s (weights in page cache), voice runtime ~10–15 s (Voxtral worker ready < 1 s
after load), omni not re-measured. Long-lived daemons must never be started from inside a `flock` without `-o`
(they inherit the lock fd; happened once today).

### 5.4 Monitor
- UI resource panel (`/api/system`), or `scripts/speech/memsample.py --services --interval 5 --csv mon.csv`
  (per-service RSS/GPU/NPU memory, power, temperatures, NPU activity).
- Health: `scripts/speech/svc.sh health` (exit code) every minute; kernel: `dmesg | grep -iE "amdgpu|amdxdna"`.

### 5.5 Acceptance tests
```sh
scripts/speech/svc.sh verify                                        # stack == baseline, all healthy
.venv/bin/python scripts/speech/ws_case.py --mode cascade --text "Tell me a short fun fact about owls."
.venv/bin/python scripts/speech/ws_case.py --mode text --wav logs/cases/weather_browser.wav
scripts/speech/contention.sh cpu_cascade_rt gpu_duplex_rt && scripts/speech/contention_report.py
speech_eval/soak/soak.sh accept 2 --asr parakeet --asr-threads 8 --tts kokoro --tts-threads 4 \
    --audio reports/speech/data/devops/soak/en_librispeech.list && \
  python3 speech_eval/soak/soak_report.py reports/speech/data/devops/soak/accept
scripts/speech/offline_check.sh                                     # no hidden network dependencies
scripts/speech/make_bundle.py --verify-all                          # bundles: weights == manifest sha256
for b in deliverables/speech-models/*-*/; do deliverables/speech-models/offline_check.sh $(basename $b); done
```
Pass criteria (proposed): `ws_case` ok=true; LLM slowdown from the chosen speech path ≤ the value in §2; soak
with 0 crashes, 0 health failures, no monotonic RSS growth (slope < 10 MiB/h), ASR latency p90 drift < 10 %;
offline check with all cases passing and no non-loopback connect() other than documented online tools.

## 6. Cold / warm load harness (phase 2)

`scripts/speech/evict.py` evicts files from the page cache without root (`posix_fadvise(POSIX_FADV_DONTNEED)` per file,
residency before/after from `mincore(2)` on a read-only mapping). Pages that a *running* process has mmapped stay
resident: stop the process first. `scripts/speech/loadtime.py` runs any command N times cold (evict before each run)
and M times warm (one untimed priming run first) and reports per run: spawn, **ready** (first stdout/stderr line matching
`--ready`, e.g. the bundles' `READY` marker after model load), **first result** (`--result` match, default process exit),
exit, peak RSS of the whole process tree (sampled every 50 ms), `ru_maxrss` from `wait4`, and the percentage of the
evicted files that was resident right before the run.
```sh
scripts/speech/loadtime.py --cold 5 --warm 5 --evict /srv/llm/speech-bundles/<name> --ready '^READY' --result '^TEXT' \
    --json out.json -- .venv/bin/python deliverables/speech-models/<name>/run.py --print-markers in.wav
flock logs/speech-team/bench.lock scripts/speech/bundle_load.sh <name> idle 5     # cold / full-cold / warm for a bundle
```
`bundle_load.sh` conditions: **cold** = weights evicted (Python and runtime libraries cached); **full-cold** = weights +
the venv's `site-packages` + `/usr/lib/python3.12` evicted (what a killed process meets once the LLM has pushed
everything out; libraries that running services keep mmapped stay resident, 4–7 % of the evicted set here);
**warm** = everything cached, new process. Input = the bundle's selftest (one utterance / one sentence pair), LLM idle,
4 threads, NVMe SSD.

| bundle | cold: ready / first result (s) | full-cold | warm | peak RSS (MiB) |
|---|---|---|---|---|
| `asr-de-fastconformer-hybrid-large-pc-int8` | 0.62 / 0.65 | 0.70 / 0.74 | 0.55 / 0.58 | 225 |
| `asr-en-parakeet-tdt-0.6b-v2-int8` | 1.26 / 1.44 | 1.44 / 1.63 | 1.10 / 1.27 | 807 |
| `asr-multi-canary-180m-flash-int8` | 0.66 / 0.85 | 0.82 / 1.03 | 0.59 / 0.78 | 332 |
| `asr-multi-parakeet-tdt-0.6b-v3-i8mm-dictation` | 0.69 / 0.82 | 0.75 / 0.88 | 0.57 / 0.63 | 861 |
| `asr-multi-parakeet-tdt-0.6b-v3-int8` | 0.90 / 1.03 | 0.86 / 0.99 | 0.67 / 0.75 | 686 |
| `asr-multi-qwen3-asr-0.6b-int8` | 1.91 / 5.24 | 2.04 / 5.38 | 1.65 / 4.98 | 1984 |
| `tts-de-kittentts2-nano` | 0.45 / 0.71 | 0.60 / 0.87 | 0.44 / 0.71 | 224 |
| `tts-de-piper-thorsten-medium-fp32` | 0.50 / 0.60 | 0.68 / 0.87 | 0.46 / 0.57 | 185 |
| `tts-de-piper15-thorsten-medium` | 0.30 / 0.36 | 0.52 / 0.59 | 0.27 / 0.33 | 163 |
| `tts-en-kokoro-82m-v1.0-int8` | 0.21 / 0.71 | 0.44 / 0.99 | 0.19 / 0.66 | 264 |
| `tts-en-piper15-joe` | 0.29 / 0.37 | 0.43 / 0.51 | 0.29 / 0.36 | 187 |
| `tts-fr-kittentts2-mini` | 0.64 / 1.37 | 0.81 / 1.55 | 0.63 / 1.36 | 400 |
| `tts-fr-kokoro-82m-v1.0-int8` | 0.22 / 0.69 | 0.46 / 1.00 | 0.19 / 0.66 | 261 |
| `tts-fr-piper-siwis-medium-fp32` | 0.50 / 0.62 | 0.65 / 0.85 | 0.47 / 0.59 | 183 |
| `tts-fr-piper15-siwis-medium` | 0.30 / 0.37 | 0.44 / 0.51 | 0.30 / 0.36 | 183 |
| `tts-zh-kokoro-82m-v1.1-zh-fp32` | 0.96 / 1.56 | 1.14 / 1.73 | 0.87 / 1.44 | 635 |

Medians of 5 runs each, 0 failures (raw `data/devops/bundles/<name>/loadtime-idle-*.json`; re-measured 30 Nov
21:58–23:11 (the 5 KittenTTS / Piper 1.5 bundles on 1 Dec 01:42–01:51) after the runner started calling `malloc_trim(0)` after model load and after the switch to mlq's optext files). "First result" includes
decoding the selftest input: ASR = one utterance (Qwen3-ASR's is 20.8 s of audio and needs 3.4 s to decode, so its
first result is not comparable), TTS = a two-sentence reply.

Findings
1. **Cold vs warm differs by only 0.02–0.26 s** (weights re-read from the NVMe SSD): the cost of a kill-and-reload
   on a healthy box is the load itself, 0.19–1.9 s, not the page cache. Full-cold adds up to another 0.25 s (Python +
   ORT/sherpa libraries).
2. **mlq's "optext" files pay off end to end.** Parakeet v3 i8pw-optext loads in 0.67 s warm / 0.90 s cold and peaks at 686 MiB.
   The sherpa int8 release in the same bundle before measured 1.07 / 1.23 s and 842 MiB, with worse WER. Kokoro int8-optext is
   ready in 0.19 s (0.30 s before). `malloc_trim(0)` after loading cut Parakeet v2 from 879 to 807 MiB and Qwen3-ASR from 2040
   to 1984 MiB, at no cost in load time.
3. Small models (FastConformer-DE, Canary-180M, Piper, Piper 1.5, KittenTTS 2, Kokoro) are ready in 0.19–0.65 s
   (Piper 1.5: 0.27–0.30 s, 163–187 MiB, the smallest TTS);  Kokoro ZH (sherpa, 401 MB) in 0.87–0.96 s;
   Parakeet v2 (release int8) in 1.1–1.3 s; Qwen3-ASR 0.6B (AR decoder, 2 GiB RSS) in 1.65–1.9 s.
4. Do not reload under memory pressure (§7): on a box with 4 GiB free and full swap the same Parakeet reload took 5–56 s.

## 7. Memory pressure and "kill and reload" — and the OOM incident

**Plan.** Emulate the BU's MiniMax M2.x taking most of the RAM with an anonymous-memory hog (`memhog.py`, grows until
MemAvailable = 4 or 2 GiB, re-touches its pages), then restart the speech process "as is" and measure the reload.

**What happened (30 Nov 18:12–18:14, raw `data/devops/mempressure/asr-en-parakeet-tdt-0.6b-v2-int8/`, kernel log).**
With the hog at 18.0 GiB (MemAvailable 4.05 GiB) the kernel had already swapped most of the idle anonymous memory
(SwapFree 3.6 → 0.34 GiB) instead of only dropping page cache. The floor was enforced only while the hog grew; other
teams' unlocked jobs kept allocating, and at 18:13:34 the box went into a **global OOM**. The kernel killed 22 small
user-session processes first (pipewire, wireplumber, dbus, xdg portals, snap helpers — `oom_score_adj` 200), systemd
tore down the login session including tmux (every agent on the box died), and only then the 15 GiB hog. gufo, omni
and the voice runtime survived. Memory-pressure tests are cancelled (`memhog.py`, `mempressure.sh` exit immediately;
TEAM.md memory-safety rules).

**Data collected before the OOM (Parakeet v2 int8 bundle, 4 threads, n = 3 each):**

| condition | model pages resident before start | ready (s) | first result (s) |
|---|---|---|---|
| healthy box, warm (cached) | 100 % | 1.08 (median) | 1.25 |
| healthy box, cold (evicted) | 0 % | 1.28 | 1.45 |
| hog holding 18 GiB, MemAvailable 4 GiB, swap ~full, restart without explicit eviction | 38 % → 0 % | 8.2 / 5.1 / 5.0 | 8.9 / 5.9 / **55.9** |

Under pressure the kernel had dropped 336 of 631 MiB of model pages on its own (no `evict.py`). The reloads were 4–7×
slower to `READY` than a cold load on a healthy box and one took 56 s to the first transcript (thrashing, seconds before
the OOM). The slowdown comes from reclaim and swap while the process allocates its ~0.85 GiB, not from reading the model:
a fully evicted model on a healthy box costs only +0.2 s (§6).

**Consequences for the BU's "kill ASR/TTS when memory is short, reload later":**
1. Cold-load cost is small: re-reading 0.1–0.9 GB of weights from NVMe adds 0.1–0.3 s to a 0.3–1.3 s load (§6).
   Killing an idle speech process therefore costs little, *if the reload happens on a box that has memory again*.
2. Do not reload while the box is still near its limit: reloading into 4 GiB MemAvailable with swap full took 5–56 s
   and contributed to an OOM. Gate the reload on MemAvailable ≥ (bundle peak RSS + a large margin, e.g. 4 GiB).
3. The kernel does not choose "the speech model" under global OOM. It killed desktop/session daemons first and took down
   the user session. The BU's watchdog must act **well before** the kernel: kill speech at a high MemAvailable threshold,
   run speech processes with a high `oom_score_adj` (e.g. 500–1000) so that they die first if the kernel acts anyway,
   or put them in a cgroup with `memory.high`/`memory.max` (systemd `MemoryHigh=`/`MemoryMax=`). Keep swap free, because a
   full swap removes the slack that would let the watchdog act in time.
4. Measure a reload by the time to the first result, not only by load time. The first inference after loading also
   page-faults (the 56 s case).

## 8. Bundle format and ready-to-run bundles

The BU receives one directory per model (`deliverables/speech-models/<task>-<lang>-<model>-<quant>/`, in git) plus its
weights (`/srv/llm/speech-bundles/<name>/`, not in git; a copy of the manifest sits next to the weights).
Details and the full CLI: `deliverables/speech-models/README.md`.

| file | content |
|---|---|
| `manifest.json` (format `iwsim-speech-bundle/1`) | task, language(s), model, quant, source + upstream URL, licence (SPDX, attribution text, per-component, runtime notes), `files[]` with size + sha256 of every weight file, runtime engine + config + pinned package versions, recommended threads, selftest input, measured metrics each with a link to its raw data, build sources |
| `run.py` | 6-line shim to the shared runner `deliverables/speech-models/_runtime/speechbundle.py` (engines: `sherpa-offline-asr` = any sherpa-onnx OfflineRecognizer, `kokoro-onnx`, `sherpa-offline-tts`, `kittenml`, `piper15`; a bundle may name its own Python env in `runtime.python_bin`) |
| `README.md` | generated from the manifest (`make_bundle.py --readme`) |

Stable interface (identical for every bundle of a task):
```sh
P=.venv/bin/python   # any Python >= 3.10 with the manifest's runtime.packages
$P <bundle>/run.py in.wav                       # ASR: text on stdout (any rate/channels -> 16 kHz mono)
$P <bundle>/run.py --long --partials talk.wav   # dictation: Silero-VAD chunks <= max_segment_s; "PARTIAL [t0-t1] text" on stderr
$P <bundle>/run.py --json --stdin < wavs.txt    # stays loaded; {"text","audio_s","decode_s","rtf","segments"} per file
$P <bundle>/run.py -o out.wav "Text."           # TTS: sentence by sentence; --json gives ttfa_s, synth_s, rtf
$P <bundle>/run.py --verify | --info            # sha256 check of the weights | manifest summary
```
Audio longer than `max_segment_s` is always VAD-chunked: one offline decode over minutes of audio grows memory with the length.
`--print-markers` prints `READY` / `TEXT` / `AUDIO` lines for `loadtime.py`.

Assembly and checks:
```sh
scripts/speech/make_bundle.py deliverables/speech-models/<name>    # copy weights per build.sources, hash, README
scripts/speech/make_bundle.py --verify-all                         # re-hash every bundle
deliverables/speech-models/offline_check.sh <name>                 # see §4
flock logs/speech-team/bench.lock scripts/speech/bundle_load.sh <name> idle 5   # cold / full-cold / warm load (§6)
```

### 8.1 Bundles built (16; all `--verify-all` OK, all offline checks PASS; final round 1 Dec 01:51)

| bundle | task | lang | licence | size MiB | cold ready s | warm ready s | cold first result s | peak RSS MiB |
|---|---|---|---|---|---|---|---|---|
| `asr-de-fastconformer-hybrid-large-pc-int8` | asr | de | CC-BY-4.0 | 130.9 | 0.6205 | 0.5473 | 0.6539 | 224.9 |
| `asr-en-parakeet-tdt-0.6b-v2-int8` | asr | en | CC-BY-4.0 | 631.5 | 1.261 | 1.0977 | 1.4354 | 807.2 |
| `asr-multi-canary-180m-flash-int8` | asr | en,de,fr | CC-BY-4.0 | 198.5 | 0.6572 | 0.5917 | 0.8495 | 332.5 |
| `asr-multi-parakeet-tdt-0.6b-v3-i8mm-dictation` | asr | en,de,fr | CC-BY-4.0 | 857.2 | 0.6906 | 0.5743 | 0.822 | 860.6 |
| `asr-multi-parakeet-tdt-0.6b-v3-int8` | asr | en,de,fr | CC-BY-4.0 | 653.3 | 0.8966 | 0.6681 | 1.0346 | 685.6 |
| `asr-multi-qwen3-asr-0.6b-int8` | asr | zh,en,de,fr | Apache-2.0 ⚑ | 943.7 | 1.9076 | 1.6477 | 5.2388 | 1984.1 |
| `tts-de-kittentts2-nano` | tts | de | Apache-2.0 | 18.6 | 0.452 | 0.4438 | 0.7133 | 223.6 |
| `tts-de-piper-thorsten-medium-fp32` | tts | de | CC0-1.0 **deprecated** | 77.4 | 0.5025 | 0.4582 | 0.6048 | 185.0 |
| `tts-de-piper15-thorsten-medium` | tts | de | CC0-1.0 | 60.3 | 0.2977 | 0.2684 | 0.3596 | 163.3 |
| `tts-en-kokoro-82m-v1.0-int8` | tts | en | Apache-2.0 | 114.8 | 0.2085 | 0.1852 | 0.7091 | 264.4 |
| `tts-en-piper15-joe` | tts | en | CC0-1.0 | 60.3 | 0.2949 | 0.2883 | 0.3699 | 187.1 |
| `tts-fr-kittentts2-mini` | tts | fr | Apache-2.0 | 82.9 | 0.6406 | 0.6311 | 1.3693 | 399.6 |
| `tts-fr-kokoro-82m-v1.0-int8` | tts | fr | Apache-2.0 | 114.8 | 0.2163 | 0.1855 | 0.6945 | 260.6 |
| `tts-fr-piper-siwis-medium-fp32` | tts | fr | CC-BY-4.0 **deprecated** | 77.4 | 0.5025 | 0.4671 | 0.6203 | 183.4 |
| `tts-fr-piper15-siwis-medium` | tts | fr | CC-BY-4.0 | 60.3 | 0.3037 | 0.2972 | 0.3719 | 182.6 |
| `tts-zh-kokoro-82m-v1.1-zh-fp32` | tts | zh | Apache-2.0 | 400.8 | 0.9624 | 0.8655 | 1.558 | 634.9 |

**Deprecated (kept for reproducibility, do not ship):** `tts-de-piper-thorsten-medium-fp32` and `tts-fr-piper-siwis-medium-fp32` are the old
Piper checkpoints from the sherpa-onnx release. They were fine-tuned from the research-licensed lessac voice (tts 07 §5). The Piper 1.5 retrains
(`tts-*-piper15-*`, rdh CC0 / hifi_tts_92 CC-BY base) replace them, through the runner's own `piper15` engine, because sherpa cannot handle
their vowel clusters. Their manifests carry `deprecated: true` and their READMEs open with a DO-NOT-SHIP line.

**TTS picks per tts 07:** EN Kokoro int8 (alt. Piper 1.5 joe), DE KittenTTS 2 nano "Anna" (alt. Piper 1.5 thorsten), FR KittenTTS 2 mini
"Camille" (alt. Piper 1.5 siwis), ZH Kokoro v1.1-zh. KittenTTS bundles run in `/srv/llm/envs/kitten2`, because `kittenml` is not in the repo
venv (`runtime.python_bin`; torch is not loaded for de/fr). All DE/FR/EN TTS bundles use espeak-ng (GPL-3.0) for G2P, which needs legal review;
ZH does not.

**Not bundled — Fun-ASR-Nano int8 (asr's ZH pick, CER 4.26): licence not confirmed.** The FunAudioLLM/Fun-ASR GitHub repo has an
Apache-2.0 LICENSE, but its README says that this covers the source code, and that "model weights … follow the license metadata on their model
cards". The weights repo HF FunAudioLLM/Fun-ASR-Nano-2512 has **no LICENSE file**, only `license: apache-2.0` metadata (plus an unexplained
"custom" label). The ONNX export we would ship (github Wasser1462/FunASR-nano-onnx, via modelscope) has no licence at all. Bundle it after
a written confirmation from the licensor. Until then the ZH ASR bundle is Qwen3-ASR-0.6B (Apache-2.0, CER 4.58).

Parakeet v3 uses mlq's re-quantised encoders (04-quantization v2), not the sherpa int8 release (which loses 1.5–2 WER points):
`asr-multi-parakeet-tdt-0.6b-v3-int8` = **i8pw-optext** (default, fp32-level WER EN 5.35 / DE 5.31 / FR 5.86, smallest RSS),
`asr-multi-parakeet-tdt-0.6b-v3-i8mm-dictation` = **i8mm-optext** (1.7× faster decode for long-form, +175 MiB). The optext
encoders and Kokoro's `int8dyn-optextdata.onnx` were saved by ONNX Runtime 1.32.0. The manifests pin it and say how to
regenerate (`runtime.ort_note`). Kokoro loads them with graph optimisations off; sherpa-onnx cannot switch them off, and
mlq measured that re-optimising at load is harmless. Decoder, joiner and tokens are copied from the release (real files,
not symlinks).

⚑ = licence flagged in the manifest (`licence.runtime_note`): Qwen3-ASR ONNX export without its own licence statement;
both Piper voices' MODEL_CARDs say "fine-tuned from lessac (medium)" (lessac = Blizzard research licence; tts' scan lists
another base; to be reconciled). Kokoro EN/FR and Piper use espeak-ng (GPL-3.0) at runtime for G2P, a legal item for
every espeak-based bundle; Kokoro ZH (lexicon + FST, no espeak for Chinese) and the ASR bundles do not use it.
Manifests also carry quality metrics with links (asr phase-2 WER on short-/cmd-de/fr, mlq Kokoro EN TTFA/UTMOS), filled by
`scripts/speech/bundle_metrics.py --write` from the teammates' CSVs; the lead's ranked list (08) decides which bundles ship.
Not bundled yet: the picks still being measured by asr (EN/ZH long-form), tts (DE/FR shortlist) and mlq (own int8 v3).
New bundles take ~5 min each: manifest (copy a similar one) → `make_bundle.py` → `offline_check.sh` → `bundle_load.sh`.

## 9. Stability: load/unload cycles and dictation soak (phase 2)

### 9.1 Load/unload cycles (does kill-and-reload or unload-and-reload leak?)
(§9.1 and §9.2 ran before the switch to the optext Kokoro file and before the runner's post-load `malloc_trim`. They
used the Parakeet v2 bundle and the Kokoro EN bundle of that time, `model_quantized.onnx`.)
`speech_eval/soak/cycle_all.sh` (bench lock, 30 Nov 19:32–19:57, LLM idle, 4 threads). In-process = construct the bundle
engine, run the selftest once, delete it, `gc.collect()` (and, in the `-trim` run, `malloc_trim(0)`), 200 times in one
process. Kill-and-reload = spawn `run.py`, SIGKILL right after the first result, 50 times.
Raw: `data/devops/cycles/<bundle>/cycle-{inproc,inproc-trim,proc}.{csv,json}`.

| bundle | RSS after unload, cycle 1 → 200 (MiB) | same with `malloc_trim` | RSS while loaded (MiB, range) | in-process load s (median) | kill-and-reload: ready median / p90 (s), drift |
|---|---|---|---|---|---|
| Parakeet v2 int8 | 664 → 731 (range 664–873, no trend: slope 0.28 MiB/cycle, noisy) | **64.6 → 64.8** (flat) | 877–997 | 0.84 (first 1.20) | 1.075 / 1.095, +0.1 ms/cycle; MemAvailable and /dev/shm unchanged |
| Kokoro EN int8 | 125 → 180 (range 125–237) | **77.3 → 79.2** | 288–321 | 0.16 (first 0.35) | 0.302 / 0.307, ±0 |

Verdict: **no leak** in either engine. Without `malloc_trim` glibc keeps 0.6–0.8 GiB (Parakeet) of freed heap in the
process after an in-process unload (it is reused by the next load, so it does not accumulate). With `malloc_trim(0)`
after unloading, RSS returns to the bare interpreter + libraries (65–80 MiB) every time. The RSS while loaded varies by
±60 MiB between cycles (arena/fragmentation), without a trend. Kill-and-reload is leak-free by construction, and its
reload time does not drift over 50 cycles.
→ For the BU: to free memory, **kill the process** (or, in-process, unload and then call `malloc_trim(0)`); unloading
alone does not return memory to the system.

### 9.2 Dictation soak: long-form ASR for 65 min with TTS and the LLM decoding
Run `dict_parakeet2_kokoro_65m` (30 Nov 20:04–21:10, bench lock held): `speech_eval/soak/dictation_soak.sh` sends
LibriSpeech test-clean chapters (87 chapters, 18–518 s each, built by `dictation_soak.py prep`) one after another to
**one long-lived ASR bundle process** (`asr-en-parakeet-tdt-0.6b-v2-int8/run.py --stdin --json --long`, 4 threads; a chapter
of A seconds every A/10 s = 10× real time). In parallel a **separate TTS bundle process** (`tts-en-kokoro-82m-v1.0-int8`,
4 threads) speaks one reply from `tts-soak-en.jsonl` every 10 s, and `llm_load.py --mode decode` keeps Flash-Next decoding.
The RSS of each child is sampled every 5 s, `svc.sh health` + kernel log every 60 s.
Raw: `data/devops/soak/dict_parakeet2_kokoro_65m/` (`asr.jsonl`, `tts.jsonl`, `res.csv`, `llm.jsonl`, `summary.json`).

| metric | result |
|---|---|
| ASR work | 167 chapters = **10.8 h of audio** in 65 min, 0 errors, ASR child alive throughout |
| WER (lower-case, punctuation stripped, simple normaliser) | 2.21 % overall; 10-min buckets 1.85–2.69 % (no trend) |
| ASR RTF under LLM load | p50 0.052, p90 0.054; buckets 0.0511–0.0519, slope −0.0002/h → **no drift** |
| decode time per chapter (whole file after "release") | p50 10.3 s, p90 25.6 s, longest chapter (518 s) 26.6 s |
| TTS (Kokoro, sentence by sentence, LLM decoding) | 389 replies, 0 errors; TTFA p50 0.65 s, p90 0.97 s; RTF p50 0.20; TTFA slope +0.05 s/h |
| ASR process RSS | 1.07 GiB after the first chapter → step to 1.82 GiB at ~15 min → flat: max 1.865 GiB, end 1.80 GiB; **slope over the 2nd half +0.4 MiB/h** |
| TTS process RSS | 0.26 → 0.58 GiB (5 min) → 0.69 GiB (~30 min) → flat; 2nd-half slope +0.1 MiB/h |
| Flash-Next during the soak | 440 requests, 0 errors, median 28.46 tok/s (p10 28.15) vs 28.8 quiet (§2) → −1.2 % |
| services / kernel | 66/66 health checks OK, 0 kernel-log lines (amdgpu/amdxdna/OOM), MemAvailable ≥ 16.7 GiB |

Findings
1. **Stable for 10.8 h of dictated audio**: no errors, no latency or accuracy drift, and the LLM loses ~1 %.
2. **Memory grows in steps, then plateaus.** Each engine's RSS jumps when it first meets a larger input (ASR: a
   chapter with long VAD segments at ~15 min; TTS: long replies) and then stays flat. This is ONNX Runtime's arena
   high-water mark, not a leak: 2nd-half slopes are +0.4 / +0.1 MiB/h, and the 200-cycle test shows no leak (§9.1).
   **Budget the plateau, not the post-load RSS**: Parakeet v2 for dictation ≈ 1.9 GiB (vs 0.88 GiB after loading a
   short utterance), Kokoro ≈ 0.7 GiB (vs 0.28 GiB). Capping `max_segment_s` (30 s here) caps the ASR plateau.
3. **Phase-1 "+38 MiB/h" re-check.** In phase 1 the voice-runtime and service processes were flat, and the growth was
   in the speech-loop process that held Parakeet + Kokoro + VAD. Here the same engines, each in its own process, show
   the same pattern: step growth to a plateau within ~30 min, then flat. So the phase-1 growth came from the
   engines' allocators settling, not from voice_runtime, and it is not a leak (the 2 h phase-1 run was still inside
   the settling phase for the TTS replies). A run longer than 65 min was not done.
4. **Dictation latency.** Decoding a whole 4-minute recording after PTT release takes ~10 s (RTF 0.05 under LLM load).
   The bundle's `--long --partials` already decodes per VAD chunk (≤ 30 s). An integration that feeds chunks *while the
   user speaks* leaves only the last chunk at release: ≤ 30 s × RTF 0.052 ≈ 1.6 s worst case, typically less (this
   is an estimate from the measured RTF, not a measured release latency; asr's `longform.py` measures it directly).
