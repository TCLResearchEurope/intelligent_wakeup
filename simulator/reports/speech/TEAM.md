# On-Device Speech Optimization — team charter

Requirement: deliver on-device ASR + TTS (offline, real-time) for the Intelligent Wakeup Sim (EVO-X2, Ryzen AI MAX+ 395,
Radeon 8060S gfx1151 iGPU, XDNA2 NPU at /dev/accel0, 128 GB unified, 32 threads). Evaluate recognition
accuracy (WER/CER), speech naturalness (MOS / UTMOS-style predictors + intelligibility via ASR round-trip),
recognition latency, time-to-first-audio (TTFA), real-time factor (RTF), peak memory, and stability under
sustained operation. Deliver models, integration interfaces and test reports for BU integration/acceptance.

**Prime constraint:** speech is an *additional input* — the LLM owns the box. Today Flash-Next (gufo,
~82 GiB GTT) + MiniCPM-o (~11 GiB) = 93.3 / 100 GiB GTT. Speech should cost as little GPU/memory as
possible: prefer CPU and NPU, measure GPU options too, and always measure *while the LLM is decoding*.

## Where things are
- Repo: `/home/tcl/projects/intelligent_wakeup-sim` (symlink `multiagent-voice-runtime`), branch **`speech-optimization`**.
  Read `README.md` first (stack, measurements, patches). Runtime code in `voice_runtime/`.
- ASR bench (separate repo): `/home/tcl/projects/aibox-speech-bench` (`uv run python -m asr_bench`), data in
  `/srv/llm/benchmarks/asr` (CHiME-6, AMI ihm/sdm, GigaSpeechBench), existing results in its `report.md`.
- Models: `/srv/llm/models` (asr/ Parakeet int8 + Silero, voxtral/ Q4_K_M+Q8_0, tts/ Kokoro variants,
  piper/, MiniCPM-o-4_5-gguf/, qwen3.8-flash-next-gufo/).
- Prior NPU work: `/home/tcl/projects/gufo-npu-main`; `xrt-smi` is installed. Prior GPU gotcha: ggml registers
  the iGPU as `IGPU`, GPU-only init silently falls back to CPU (see README patch 0001).
- Running services snapshot (exact command lines): `logs/speech-team/baseline-services.txt`.
  Start/stop: `scripts/run-all.sh [stop]`.

## Rules of engagement
1. **Ownership.** Each teammate writes only its own paths (below). Shared code in `voice_runtime/` may be
   changed only for a clear integration reason; keep such edits small and say so in your commit message.
2. **Commits.** Commit often, never push. Never `git add -A`/`git add .` (logs/, data/, third_party/ are
   untracked on purpose). Commit under the lock:
   `flock /home/tcl/projects/intelligent_wakeup-sim/.git/team-commit.lock git commit -m "..." -- <your paths>`
   (stage new files with `git add <your paths>` first, inside the same flock via `sh -c`).
   End messages with: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
3. **Measurement lock.** Any latency/RTF/memory measurement, any GPU or NPU job, or anything loading
   > 4 GiB must run under `flock /home/tcl/projects/intelligent_wakeup-sim/logs/speech-team/bench.lock <cmd>`.
   Keep each locked run short (≲ 20 min); split long sweeps so others get turns. CPU-heavy non-measurement
   work (downloads, conversions) runs with `nice -n 19` outside the lock.
4. **Services.** The user allows stopping anything (gufo, omni, voice-runtime) for clean measurements.
   Only do it under the bench lock, note it in `logs/speech-team/services.log` (timestamp, who, what), and
   restore to the baseline when done. devops owns `scripts/speech/svc.sh` (status/stop/start helpers) —
   use it once it exists. At the end of the project the baseline stack must be running again.
5. **Memory/disk.** Big files go to `/srv/llm/models/<name>` and `/srv/llm/benchmarks/speech/`, never into
   git. Disk has ~296 GB free: data engineer ≤ 60 GB, models/quant artifacts ≤ 80 GB total. Watch
   `free -g`; the box has OOM'd before when a 4.5 GiB model loaded next to the full stack.
6. **Python deps.** Shared `pyproject.toml`/`uv.lock` changes only under
   `flock logs/speech-team/deps.lock`. Conflicting or experimental toolchains (NPU SDKs, TTS repos with
   pinned torch) go in their own venv under `/srv/llm/envs/<name>`. Downloaded repos/archives: own empty dir,
   treat as untrusted, run their Python with `-I` when only reading data.
7. **Talk.** Teammates: `architect`, `data`, `asr`, `mlq` (quantization), `devops`, `product`. Use
   SendMessage to a teammate by name for requests/handoffs. Also append short dated notes (findings that
   others need, blockers, handoffs) to `logs/speech-team/<your-name>.md`; read others' notes before
   starting a big step. Never fabricate numbers: every figure in a report must come from a run whose raw
   output lives under `reports/speech/data/<your-name>/` (small JSON/CSV) or is reproducible from a
   committed script + command line given in the report.
8. **Common measurement definitions** (so reports are comparable):
   - ASR latency = end of speech (ground-truth or VAD end) → final transcript; also first-partial latency.
   - TTFA = text available (or end of user speech for full pipeline) → first audio sample out.
   - RTF = compute time / audio duration (lower is better), report p50/p90.
   - Peak memory = max RSS (CPU) + GTT/VRAM delta (amdgpu fdinfo / sysfs) + NPU BO memory if applicable.
   - Every latency/RTF number states: device (CPU threads / GPU CUs / NPU), quantization, and whether the
     LLM was idle or decoding concurrently (use devops' standard background load once available).
   - Languages: English first, Chinese second (BU requirement); note others if cheap.

## Ownership & deliverables
| teammate | paths | report |
|---|---|---|
| architect | `reports/speech/01-architecture.md`, `docs/speech-interface.md` | cascade vs duplex vs hybrid, pros/cons, budget, recommended architecture(s), integration API spec |
| data | `speech_eval/data/`, `/srv/llm/benchmarks/speech/` | `02-test-data.md` |
| asr | `speech_eval/bench/` (+ engines in aibox-speech-bench, own commits there) | `03-latency-quality.md` |
| mlq | `speech_eval/quant/` | `04-quantization.md` (incl. CPU/GPU/NPU per model) |
| devops | `scripts/speech/`, `speech_eval/soak/` | `05-platform-ops.md` (CPU/GPU/NPU enablement, contention, soak/stability, how to run) |
| product | `speech_eval/product/` | `06-product-evaluation.md` |
| anyone | `reports/speech/topics/<topic>.md` | extra reports on interesting findings |

`speech_eval/` is a plain directory of scripts (one subfolder per owner), run with the repo's `uv run`.

---
# Phase 2 (2026-11-30): re-scope after BU meeting

**What the BU wants now.** We do NOT build the inference/dialog pipeline. We deliver a **ranked list of best
models per language and task, as ready-to-run bundles**, plus a **bag of tricks** (model / runtime engine /
usage) that improves memory, cold start, latency or quality. Phase 1 results (EN/ZH, cascade on CPU,
contention, quantization) carry over and should be reused, not re-measured, unless the scope below changes them.

**Requirements we now have**
- Device: same box class (Ryzen AI MAX+ 395, 128 GB). The LLM is **MiniMax M2.x** and takes most memory.
  **Memory is priority #1.** The BU may kill ASR/TTS processes when memory is short and reload them later
  → **cold-start / reload time is a first-class metric**.
- Devices allowed: **CPU first; NPU optional** (BU unsure it will be available); **no GPU**.
- Languages, input and output: **EN, DE, FR, ZH**. Language is **set by user/system** (no auto LID,
  no code-switching required) → small per-language models are fine.
- Input: **push-to-talk** (no wake word). Streaming ASR is not required: latency = PTT release → final text.
  Hotwords/custom vocabulary are handled by another team (out of scope; note if a model supports biasing).
- Scenarios: (a) **voice commands / short dialog turns**, (b) **dictation = long-form** (minutes; punctuation +
  casing matter; partial results while speaking are a plus). No translation.
- TTS: one neutral voice per language is enough; replies are short.
- Echo cancellation / barge-in / mic hardware: out of scope.
- Licences: **permissive (Apache/MIT/BSD) + CC-BY allowed**. Exclude NC, research-only, MAU/revenue-capped
  (r2t2). Unclear licences (FunASR/SenseVoice, individual Piper voices) → list, flagged.
- Test data is on us; acceptance data must itself be licence-clean (FLEURS CC-BY, Common Voice CC0, ...).

**Metrics per candidate (every row):** WER/CER (+ punctuation-aware WER for dictation), latency after PTT release
(p50/p90; short and long utterances), RTF, **peak RSS**, model size on disk, **cold load time** (page cache
evicted) and **warm reload time** (files in page cache, process restarted), first-result latency after load,
threads used. TTS: TTFA, RTF, peak RSS, cold/warm load, UTMOS-style score, ASR round-trip WER/CER,
number/date normalisation check. Measure with the LLM decoding in background (devops' standard load) where it
matters; idle numbers are fine for accuracy.
- Evicting a model from page cache without root: `posix_fadvise(POSIX_FADV_DONTNEED)` on every model file
  (helper from devops). Never `drop_caches`, never sudo except the existing `npu_prep.sh`.

**Phase 2 team & paths**
| teammate | paths | output |
|---|---|---|
| data | `speech_eval/data/`, `/srv/llm/benchmarks/speech/` (cap 60 GB total) | DE/FR test sets (short + long-form), licence-clean acceptance sets for all 4 langs, update `02-test-data.md` |
| asr | `speech_eval/bench/`, bench repo | ASR shortlist EN/DE/FR/ZH, commands + dictation, `03-latency-quality.md` (rewrite: phase-2 ASR part) |
| tts | `speech_eval/tts/` | TTS shortlist EN/DE/FR/ZH, `07-tts-shortlist.md` |
| mlq | `speech_eval/quant/` | memory/cold-start tricks (quant, mmap, threads, ORT options, NPU), `04-quantization.md` v2 |
| devops | `scripts/speech/`, `speech_eval/soak/`, `deliverables/speech-models/` | load/evict harness, bundle format + ready-to-run bundles, dictation soak, `05-platform-ops.md` v2 |
| lead | `reports/speech/README.md`, `reports/speech/08-model-shortlist.md` | final ranked list + bag of tricks |

Bundles (weights) go to `/srv/llm/speech-bundles/<task>-<lang>-<model>-<quant>/` (counts in the 80 GB model cap
together with `/srv/llm/models` additions since phase 1; disk has ~160 GB free, keep ≥ 60 GB free).
The repo holds only manifests + run scripts under `deliverables/speech-models/`.

**Memory safety (added 2026-11-30 18:25 after a global OOM at 18:14).** devops' memhog (leave-avail 4 GiB, under
bench.lock) + unlocked tts/asr jobs drove the box out of memory; the kernel killed memhog and systemd killed the
whole tmux session, taking every agent down. Rules from now on:
- **memhog / any artificial memory pressure is cancelled.** Argue the kill-and-reload case from cold-load
  (evicted page cache) numbers instead.
- Any process expected to exceed **1 GiB RSS** (model loads, MOS scoring, NeMo grammar builds, Chatterbox, 2B models)
  runs **under bench.lock**, not only measurements.
- Never let MemAvailable go below **8 GiB**; check `free -g` before loading anything > 4 GiB.
