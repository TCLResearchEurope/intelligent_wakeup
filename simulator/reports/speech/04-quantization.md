# 04 — Quantization, memory and cold-start tricks (CPU first, NPU optional)

Owner: `mlq` · Status: **v2 (2026-11-30, phase 2)**. Phase-1 (v1) content is kept unchanged as the appendix
(§A), except the NPU memory figure, which v2 corrects (§4).

Phase-2 priorities (TEAM.md): **peak memory first**, then **cold / warm reload time** (the BU may kill ASR/TTS
when MiniMax M2.x needs memory and reload them later), with quality kept. CPU first, NPU optional, no GPU.

Every number comes from a run whose raw output is in `reports/speech/data/mlq/phase2/`
(`load/*.json` = one file per load probe, `load/load_summary.csv` = all of them; ASR accuracy in
`reports/speech/data/mlq/asr_runs.csv` rows `p2-*` / `npu-whisper-derep-*` + `asr/<set>/<run>/summary.json`).
Scripts are in `speech_eval/quant/`, command lines in §7.

## 0. How it was measured

* **Load probe** (`load_probe.py`): each repetition is a **fresh child process** (= a reload after a kill).
  *cold* = every model file evicted from the page cache first (`posix_fadvise(DONTNEED)`, no root; mincore
  residency checked = 0 % in every cold run, disk bytes actually read reported); *warm* = files cached, process
  restarted. Per run: `load_s` (model constructor), `first_s` / `second_s` (first and second inference: ASR = a 10.4 s
  LibriSpeech clip, TTS = one short assistant sentence), `ready_s` = spawn → loaded + 2 inferences,
  **peak** = VmHWM of the process, **steady** = VmRSS at the end split into **anon** (private heap, must be
  swapped/killed to reclaim) and **file** (file-backed pages: shared with the page cache, the kernel can drop and
  re-read them under pressure). Medians of 3 runs, 4 intra-op threads, Python 3.12 + sherpa-onnx 2.0.2 / ORT 1.32.
  A bare `python + numpy + sherpa_onnx + onnxruntime` process is **55 MiB** (`base-none`).
* **Accuracy**: asr's harness (`asr_bench`, segment mode = PTT: the whole utterance is decoded after release),
  idle box, 4 threads, sets `smoke-en` (157 utts), `short-de` / `short-fr` (300 utts each, CV + FLEURS),
  `cmd-<lang>` (~200 commands). Scored with the bench's normaliser at the time of the run (before asr's v4
  rescoring for parenthesised asides): compare rows within this report; asr's `03` has the rescored values.
  At 150–300 utterances, differences below ~0.5 pt WER are noise.
* All runs under `bench.lock` (since 18:23 also every conversion > 1 GiB, with `memguard.sh` keeping
  MemAvailable ≥ 8 GiB + need). Load probes ran on the shared box (LLM stack idle-resident); single machine,
  NVMe SSD: cold-load penalties are what this disk gives and would be larger on eMMC/HDD.

## 1. Bag of tricks (ranked by memory, then reload time)

Δ are against the default way of running the same model (sherpa-onnx / kokoro-onnx Python, release files,
4 threads). "peak" = VmHWM; "file-backed" memory is reclaimable by the kernel without killing the process.

| # | trick | applies to | memory saved | load time saved | quality cost | effort |
|---|---|---|---|---|---|---|
| 1 | **int8 weights instead of fp32** (sherpa/ORT dynamic int8) | every ONNX ASR/TTS model (not Kokoro-ZH sherpa int8, see §A.3.2) | Parakeet v3: peak 2564 → 1120 MiB (−1.4 GiB); v2 2674 → 999; Kokoro 546 → 289 | cold load 2.3 → 1.1 s (Parakeet v3), 0.52 → 0.35 s (Kokoro) | **check per model**: v2 +0.2 pt (noise), v3 release int8 **+1.5–2 pt** → use trick 2 | none (ship int8 file) |
| 2 | **Parakeet v3: re-quantise int8 but keep the 24 depthwise Convs (+ pre-encode) fp32** (`i8pw`, from the fp32 encoder) | Parakeet-TDT-0.6B-v3 (EN/DE/FR) | **−66 MiB vs the release int8** (940 vs 1006 peak), −1.6 GiB vs fp32; with trick 3: **798 MiB** | same as release (RTF 0.024) | **recovers fp32 quality**: EN 5.35 (fp32 5.55, release 7.68), DE 5.31 (5.06 / 7.02), FR 5.86 (5.68 / 7.12) | one `quantize_dynamic(..., nodes_to_exclude=depthwise+pre_encode)` call, 7.5 GiB peak at conversion time. Variant `i8mm` (all Conv fp32): +114 MiB but 1.7× faster decode, same WER |
| 3 | **Save ORT's optimised graph with external, page-aligned weights; load it with optimisations off** (`optimized_model_filepath` + `session.optimized_model_external_initializers_file_name`, ORT_ENABLE_EXTENDED) | any ORT model; works through sherpa-onnx unchanged | Parakeet v3 i8pw 940 → **798 MiB (120 file-backed)**, i8mm 1120 → 1001 (336 file-backed); release int8 1006 → 882; Kokoro int8 289 → 277 (98 MiB file-backed) | Parakeet load 0.93 → **0.62 s** warm, 1.12 → 0.74 s cold (i8pw; i8mm 0.88 → 0.53); Kokoro 0.25 → 0.11 s | none (same graph) | one-time per ORT version and CPU family; keep the matching ORT in the bundle |
| 4 | **Run ASR + TTS in one process** | any pair (shown: Parakeet v3 int8 + Kokoro int8) | 1156 MiB vs 1006 + 289 = 1295 in two processes (−139 MiB); with trick 5 1135 vs 1202 (−67) | cold reload of both 2.47 s vs ~2.7 s sequential | none | process design; both reload together |
| 5 | **glibc: `malloc_trim(0)` after load** (or `GLIBC_TUNABLES=glibc.malloc.mmap_threshold=131072`) | any C/C++ runtime under glibc | Parakeet 1006 → 922 (−84); Qwen3-ASR 1836 → 1767 peak / 1650 steady with the tunable; Kokoro 289 → 280; SenseVoice 381 → 372 | 0 | none | one line / one env var |
| 6 | **C++ sherpa-onnx binary instead of the Python wrapper** | sherpa models | 882 vs 940 MiB after the first result (−58 MiB, the interpreter + numpy) | spawn → first text cold 1.47 vs 1.58 s | none | C/C++ API integration |
| 7 | **Disable ORT pre-packing** (`session.disable_prepacking=1`), best with external data | raw ORT (Kokoro via kokoro-onnx, own runtimes); sherpa does not expose it | Parakeet v3 encoder (bare ORT) peak 1372 → 918 MiB; + external data → **anon 293 MiB, 625 MiB file-backed**; Kokoro fp32 anon 501 → 151 MiB (354 file-backed) | load 0.66 → 0.23 s (encoder, ext + no prepack) | none; decode ~8–10 % slower (0.149 → 0.164 s) | a session option; sherpa would need a patch |
| 8 | **Load on PTT press, unload after the turn** (no resident model) | any model whose cold load + first result < typical utterance | the whole model between turns (e.g. 1.0 GiB Parakeet, 0.28 GiB Kokoro) | — costs: spawn → first text cold **0.93–1.14 s** (Parakeet v3 i8mm-optext / i8pw-optext), 0.45 s Kokoro (optext), so it is hidden behind ≥ 1 s of speech if loading starts at PTT press | none | runtime design; needs tricks 2–3 to be this fast |
| 9 | **Pick 4 threads; don't pin** | all CPU models | RSS independent of threads (Parakeet 1009–1012 MiB for 1–16 threads) | — | decode of 10 s: 0.59 s (1 thr), 0.23 (4), 0.18 (8), 0.21 (16); LLM cost of 4–8 thr RT ASR −0.2…−0.3 %, CCD pinning no gain (devops `05`) | none |
| 10 | Keep model files small / int8 so cold ≈ warm | all | — | cold − warm: +0.1–0.3 s for ≤ 1 GB int8 models; +0.9 s for 2.4 GB fp32 Parakeet; NPU full-cold +0.6 s | — | — |
| ✗ | int4 weight-only (MatMulNBits, block 32) | Parakeet v2/v3 encoders | v3: 933 MiB steady (−73 vs int8) only — Conv + activations dominate | none | v3 9.70 (with int8 Conv) / 5.76 (fp32 Conv, but 1089 MiB) ; 1.8–3× slower | not worth it for 0.6B encoders |
| ✗ | ORT arena off (`enable_cpu_mem_arena=0`) | Kokoro, Parakeet encoder | steady −70 MiB but **peak +196 MiB** (Kokoro 485 vs 289) | 0 | none | don't: peak is what matters |
| ✗ | `use_device_allocator_for_initializers`, `glibc.malloc.arena_max=1` | Kokoro / Parakeet | 0 / +9 MiB | 0 | — | no effect |
| ✗ | fp16 weights on CPU | ORT CPU EP | **worse**: Parakeet v2 fp16 3.95 GiB (CPU EP upcasts), Kokoro fp16 broken (§A) | — | — | don't |
| ✗ | **NPU (FastFlowLM Whisper-turbo)** | Whisper-v3-turbo | **costs 2.0 GiB of unevictable shared memory + 0.29 GiB RSS** (§4) — more than Parakeet on the CPU | cold spawn → first text 4.0 s (CPU Parakeet 0.9–1.1 s) | DE 5.46 / FR 7.40 short; needs a de-repeat guard | not worth it while memory is priority #1 |

**Stacked result** (tricks 2+3+4+5, one process, Parakeet v3 i8mm-optext + Kokoro int8 optext; the i8pw-optext
encoder alone is a further ~200 MiB smaller, not re-run as a pair):
peak **1210 MiB of which 402 MiB file-backed** (anon 808 MiB), spawn → both ready + 2 inferences each
**1.63 s cold / 1.39 s warm**, at fp32-level ASR accuracy (`best-combo-i8mm-kk-*`). The default way
(release int8 Parakeet v3 + Kokoro int8 in one process) is 1156 MiB, all anonymous, 2.47 s cold, and
1.5–2 pt WER worse.

## 2. ASR: quantisation per model and language

### 2.1 Parakeet-TDT-0.6B-v3 (EN/DE/FR, auto language) — what breaks in int8

sherpa-onnx CPU, 4 threads, idle, segment mode. Encoder variants made here from the fp32 encoder
(istupakov/parakeet-tdt-0.6b-v3-onnx, CC-BY-4.0, sherpa metadata copied); decoder/joiner = sherpa int8 release.

| encoder variant | disk | smoke-en WER | short-de | short-fr | RTF (EN) | p50 ms (EN) | peak RSS (load probe) |
|---|---|---|---|---|---|---|---|
| fp32 | 2.4 GB | 5.55 | 5.06 | 5.68 | 0.028 | 127 | 2564 MiB |
| **sherpa release int8** (MatMul + all Conv int8) | 652 MB | **7.68** | **7.02** | **7.12** | 0.024 | 105 | 1006 |
| int8 MatMul + all Conv (made here) | 652 MB | 8.67 | | | 0.036 | 157 | |
| int8 MatMul + all Conv except pre-encode | 665 MB | 8.41 | | | 0.031 | 136 | |
| **int8 MatMul + pointwise Conv; depthwise + pre-encode fp32 (`i8pw`)** | 666 MB | **5.35** | **5.31** | **5.86** | 0.025 | 109 | **940 (798 as optext)** |
| **int8 MatMul only, Conv fp32 (`i8mm`)** | 880 MB | **5.45** | **5.15** | **5.90** | **0.014** | **63** | 1120 (1001 as optext) |
| int8 MatMul only, per-channel | 881 MB | 5.45 | | | 0.015 | 69 | |
| int4 MatMulNBits (b32) + int8 Conv | 461 MB | 9.70 | | | 0.043 | 187 | 936 |
| int4 MatMulNBits (b32), Conv fp32 | 688 MB | 5.76 | | | 0.023 | 99 | 1089 |

* The loss is caused by **int8 on the 24 depthwise convolutions** (0.8 MiB of weights): keeping only them in fp32
  (`i8pw`) recovers fp32 accuracy at release size. **Recommended (memory first): `i8pw` saved as ORT-optimised +
  external data (`i8pw-optext`)**: 798 MiB peak (120 file-backed), 0.62 s load warm / 0.74 s cold, smoke-en 5.35
  (re-checked on the optext file). ConvInteger is slow in ORT, so MatMul-only int8 (`i8mm-optext`, 1001 MiB) decodes
  1.7–2× faster (0.12 vs 0.24 s for a 10 s clip) — the choice for long dictation if 200 MiB more is acceptable.
* Parakeet v2 (EN only) does not have this problem: release int8 5.29, q4 + int8 Conv 5.09 (same set, same day).

### 2.2 Other ASR candidates: memory and reload (int8 release files, 4 threads)

| model (sherpa int8) | langs | disk | load warm / cold s | first result (10 s clip) s | peak MiB | accuracy (source) |
|---|---|---|---|---|---|---|
| Parakeet v2 | EN | 631 MB | 1.04 / 1.19 | 0.23 | 999 | smoke-en 5.29 (here) |
| Parakeet v3 `i8mm-optext` | EN/DE/FR | 856 MB | 0.53 / 0.64 | 0.12 | 1001 | §2.1 |
| Canary-180M-flash | EN/DE/FR/ES | 198 MB | 0.55 / 0.62 | 0.45 | 506 | asr: short-de 7.38, short-fr 8.79 |
| Whisper-small | multi | 358 MB | 0.72 / 0.82 | 1.78 | 1166 | short-de 10.35, short-fr 16.92 (here) |
| Whisper-turbo | multi | 989 MB | 0.87 / 1.10 | 1.63 | 1811 | (asr) |
| Qwen3-ASR-0.6B | ZH/EN/+ | 941 MB | 1.67 / 2.01 | 1.17 | 1836 (1767 with trim) | §A.2.2: ZH 4.31 |
| SenseVoice-Small 2024-07-17 | ZH/EN/JA/KO/YUE | 229 MB | 0.51 / 0.55 | 0.10 | 381 | §A.2.2: ZH 5.89 |
| Paraformer-zh | ZH | 228 MB | 1.43 / 1.49 | 0.10 | 380 | §A.2.2: ZH 7.34 |

Whisper-small fp32 could not be compared (asr removed the fp32 files from `sherpa-p2` to save disk);
phase 1 showed int8 = fp32 for every other sherpa model except Parakeet v3 (§2.1).
Whisper (any size) is the slowest and largest option per WER on the CPU; Qwen3-ASR's 1.8 GiB comes from its
0.6B LLM decoder (no fp32 release to re-quantise from).

### 2.1a Load probes of the Parakeet v3 variants (4 threads)

| variant | peak MiB | anon / file MiB | load warm / cold s | spawn → first text cold s | 10 s clip decode s |
|---|---|---|---|---|---|
| fp32 | 2564 | 2229 / 334 | 1.40 / 2.33 | 2.82 | 0.23 |
| sherpa release int8 | 1006 | 961 / 45 | 1.04 / 1.23 | 1.58 | 0.23 |
| i8pw | 940 | 896 / 44 | 0.93 / 1.12 | 1.46 | 0.24 |
| **i8pw-optext** | **798** | 678 / 120 | **0.62 / 0.74** | 1.14 | 0.24 |
| i8mm | 1120 | 1075 / 45 | 0.88 / 1.11 | 1.32 | 0.12–0.14 |
| i8mm-optext | 1001 | 665 / 336 | 0.53 / 0.64 | 0.93 | 0.12 |
| q4 (MatMulNBits) + int8 Conv | 936 | 891 / 45 | 1.10 / 1.20 | 1.75 | 0.43 |

## 3. TTS: memory and reload

| model | variant | disk | load warm / cold s | first sentence s | peak MiB | note |
|---|---|---|---|---|---|---|
| Kokoro-82M v1.0 (kokoro-onnx) | fp32 | 337 MB | 0.38 / 0.52 | 0.27 | 546 | |
| | **int8 dynamic** | 115 MB | 0.25 / 0.35 | 0.23 | 289 | = fp32 quality (§A.3.1) |
| | **int8 dyn, optext** | 115 MB | **0.11 / 0.14** | 0.22 | **277** (98 file-backed) | trick 3 |
| | int8 dyn, ext data + no prepack | 135 MB | 0.17 | 0.22 | 294 (132 file-backed) | trick 7 |
| Kokoro multi-lang v1.1 (sherpa, ZH zf_001) | fp32 | 407 MB | 1.47 / 1.57 | 0.36 | 719 | int8 is worse and slower (§A.3.2) |
| Piper en_US lessac medium (sherpa) | fp32 | 77 MB | 0.47 / 0.47 | 0.04 | 212 | **lessac licence excluded by tts**; size class of any Piper medium voice |

## 4. NPU: is it worth it now? — **No** (while memory is priority #1)

FastFlowLM 1.0.14, Whisper-v3-turbo Q4_1, `npu_prep.sh hold` active, de-repeat guard on.

| metric | NPU Whisper-turbo | CPU alternative (same language) |
|---|---|---|
| WER short-de / cmd-de | 5.46 / 7.64 | Parakeet v3 i8mm 5.15 (short-de) |
| WER short-fr / cmd-fr | 7.40 / 10.82 | Parakeet v3 i8mm 5.90 |
| WER cmd-en | 10.86 | |
| RTF (short) | 0.146–0.155 | 0.012–0.014 |
| process RSS | 0.29 GiB | 1.0 GiB peak |
| **NPU buffers** | **+2028 MiB Shmem/Unevictable** (the `/dev/accel/accel0` mapping; 720 MiB after server start, 2028 MiB after the first request; freed on exit) | 0 |
| **real memory cost** | **≈ 2.3 GiB, unevictable** (MemAvailable −1.73…−1.94 GiB in `flm_mem.py`, 2 runs) | 1.0 GiB, ⅓ file-backed with optext |
| reload: server up / first text cold | 0.85 s / **4.0 s** (full cold incl. FLM binaries 4.6 s; warm 3.95 s) — the first request uploads the model to the NPU | 0.64 s / 0.93 s |
| second request (10.4 s clip) | 1.44 s | 0.12 s |

* **Correction to v1**: phase 1 reported 0.40–0.45 GiB "RSS incl. NPU buffers" for NPU Whisper (and 1.6 GiB for
  r2t2). NPU buffer objects are shmem pages mapped from `/dev/accel/accel0`; they do not appear in RSS, in PSS
  (`Pss_Shmem` 0) or in the amdxdna DRM fdinfo (no memory keys). The true cost must be read from the size of the
  accel0 mapping in `/proc/<pid>/maps` or the system's `Shmem`/`Unevictable` delta. r2t2 (3.7 GB) was not
  re-measured; expect proportionally more.
* Unevictable means the kernel can neither swap nor drop it: under MiniMax memory pressure the NPU path must be
  killed outright, and a reload takes 4 s before the first transcript.
* Off-loading the CPU is the NPU's only advantage (~0.7 core vs 4 threads for ~0.1 s per utterance), and CPU ASR at
  4 threads already costs the LLM ≤ 0.3 % (devops `05`).
* Licences: FLM runtime MIT; NPU kernels/engines (`.xclbin`, `.so`) free incl. commercial, redistribution **only
  unmodified** with `LICENSE_BINARY.txt`; FLM's Whisper-V3-Turbo-NPU2 weights MIT (HF card). r2t2 stays blocked
  (NetEase Youdao licence, §A.5.3).
* Verdict: **do not ship the NPU path now.** Revisit if (a) FLM gains a model that beats Parakeet v3 per GiB, or
  (b) the BU's constraint becomes CPU time rather than RAM. Every NPU job needs `npu_prep.sh hold` (fclk) anyway.

## 5. Best variant per model and language (for bundles)

| task / lang | model → **variant to bundle** | files | peak RSS | reload cold → first result | accuracy |
|---|---|---|---|---|---|
| ASR EN | Parakeet v2 → sherpa **int8 release** (+ trick 3 optional) | `sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8` | 999 MiB | 1.5 s | smoke-en 5.29 |
| ASR EN/DE/FR (one model) | Parakeet v3 → **`i8pw-optext`** (int8 encoder with depthwise/pre-encode Conv fp32, ORT-optimised, external data) + sherpa int8 decoder/joiner; `i8mm-optext` for faster long-form decode | `/srv/llm/models/mlq-p2/parakeet-v3-i8pw-optext/` (+ `parakeet-v3-i8pw/` = plain ONNX for other ORT versions; `parakeet-v3-i8mm-optext/`) | 798 MiB (i8mm: 1001) | 1.14 s (0.93) | EN 5.35, DE 5.31, FR 5.86 (i8mm 5.45 / 5.15 / 5.90) |
| ASR DE/FR, smallest | Canary-180M-flash int8 release | `sherpa-p2/…canary-180m-flash…-int8` | 506 MiB | ~1.1 s | asr's numbers |
| ASR ZH | SenseVoice-Small 2024-07-17 int8 (fast, 381 MiB) / Qwen3-ASR-0.6B int8 (accurate, 1.8 GiB → use trim) | release | | | §A.2.2 |
| TTS EN (+FR voice ff_siwis) | Kokoro v1.0 → **int8 dynamic, optext** | `/srv/llm/models/mlq-p2/kokoro/int8dyn-optextdata.onnx{,.data}` + `voices-v1.0.bin` (load with `graph_optimization_level=ORT_DISABLE_ALL`) | 277 MiB | 0.45 s | = fp32 (§A.3.1) |
| TTS ZH | Kokoro multi-lang v1.1 → **fp32** | release | 719 MiB | 2.1 s | §A.3.2 |
| TTS DE | tts' pick (Piper thorsten-medium class: ~0.2 GiB, < 0.5 s load, measured shape = Piper row §3) | | | | tts `07` |

Runtime defaults for every bundle: 4 intra-op threads, 1 inter-op, `malloc_trim(0)` after load, ASR + TTS in
the same process when both are resident, optext files generated with the **same ORT version** that ships in the
bundle (sherpa-onnx 2.0.2 loaded files saved by ORT 1.32 fine; regenerate on upgrades with
`ort_variants.py optimize --level extended --ext`; never `--level all` — that bakes in CPU-specific NCHWc layouts).

## 6. Not done / caveats

* All load numbers are idle-box; under MiniMax decode, decode times grow (phase 1: ~2× for Parakeet/Kokoro), load
  time is mostly I/O + graph setup and was not re-measured under load.
* whisper.cpp/ggml mmap: not re-measured; phase 1 showed GGUF/transcribe.cpp 4–33× slower on CPU than sherpa int8
  at the same accuracy, so it is not a candidate (§A.1).
* Qwen3-ASR int4 decoder: no fp32 release to quantise from; not attempted.
* Single runs for accuracy; 3 runs per load probe (spread < 5 % except cold loads on a busy box).

## 7. Reproduce

```sh
cd ~/projects/intelligent_wakeup-sim
# conversions (env /srv/llm/envs/mlq-quant: onnx 1.23, onnxruntime 1.32, onnx_ir); run under bench.lock (7.5 GiB peak)
P=/srv/llm/envs/mlq-quant/bin/python; S=speech_eval/quant/ort_variants.py
$P $S int8 parakeet-v3-fp32/encoder.onnx parakeet-v3-i8mm/encoder.int8.onnx --ops MatMul
$P $S int8 parakeet-v3-fp32/encoder.onnx parakeet-v3-i8pw/encoder.int8.onnx --ops MatMul,Conv --exclude 'pre_encode|depthwise'
$P $S optimize parakeet-v3-i8mm/encoder.int8.onnx parakeet-v3-i8mm-optext/encoder.int8.onnx --level extended --ext
$P $S optimize model_quantized.onnx kokoro/int8dyn-optextdata.onnx --level extended --ext
$P $S extdata IN.onnx OUT.onnx            # 64 KiB-aligned external weights (mmap)
$P $S q4 IN.onnx OUT.onnx --block 32      # MatMulNBits
# load probes (job files speech_eval/quant/variants/load-{a..f}.txt), one bench.lock hold per line:
speech_eval/quant/load_sweep.sh $PWD/speech_eval/quant/variants/load-e.txt
#   e.g. one line: best-combo-i8mm-kk cold 3 4 sherpa-asr:/srv/llm/models/mlq-p2/parakeet-v3-i8mm-optext \
#                  kokoro:/srv/llm/models/mlq-p2/kokoro/int8dyn-optextdata.onnx,opt=disable --trim
speech_eval/quant/cpp_load.sh pk3-int8 <sherpa model dir> 4          # C++ CLI via devops' loadtime.py
python3 speech_eval/quant/flm_load.py --mode cold|warm|fullcold --reps 3 --out x.json   # NPU reload
python3 speech_eval/quant/flm_mem.py --out y.json                                        # NPU memory accounting
# accuracy: speech_eval/quant/sweep_asr.sh $PWD/speech_eval/quant/variants/p2-quant.txt <set> 0 idle  (ONLY=<tag>)
#           FLM_DEREPEAT=1 ONLY=npu-whisper-derep-de speech_eval/quant/sweep_asr.sh .../npu-p2.txt short-de 0 idle
python3 speech_eval/quant/collect.py; python3 speech_eval/quant/load_table.py   # -> CSVs
```
All jobs of this report: `logs/speech-team/mlq/jobs-p2.txt`, `jobs-p2b.txt` (run by `batch.sh`).

---
# Appendix A — phase-1 report (v1, 2026-11-27)

Section numbers below are v1's, prefixed with A (cited as §A.x; plain § references inside the appendix mean its own sections). **Correction:** the NPU "peak RSS (incl. server)" values in §A.1
and §A.5.2 exclude the NPU buffers; see §4 for the real memory cost.


Every number below comes from a run whose raw output is under `reports/speech/data/mlq/`
(`asr_runs.csv`, `tts_runs.csv`, per-run `asr/…/summary.json` and `tts/…/summary.json` + `mos.json` copies,
`kld/*.log`, `duplex/<variant>/`, `llm_load/`). The runs were made with the committed scripts in
`speech_eval/quant/` through asr's harness (`aibox-speech-bench`: `asr_bench`, `tts_bench`), so they are
comparable with `03-latency-quality.md`. Published or vendor figures are never used in the tables.

## A.0. Method

* **Sets.** data's smoke sets: `smoke-en` (157 utts, 13.5 min: LibriSpeech clean/other, FLEURS, Common
  Voice, SLURP; 1926 reference words) and `smoke-zh` (148 utts, 13.5 min: AISHELL-1, FLEURS cmn, CV zh-CN,
  WenetSpeech net/meeting; 2901 reference characters). ZH is scored with asr's v2/v3 normaliser (numerals
  spelled out; `score_v1` keeps the old value). TTS: tts_bench `smoke_en` / `smoke_zh` (20 prompts each,
  incl. numbers, units, names). **At this size, differences below ~0.5 pt WER/CER are noise.**
* **ASR metrics.** Segment mode (oracle cuts): WER (EN) / CER (ZH). RTF = compute ÷ audio. Latency p50/p90 =
  end of utterance → final text (the whole utterance is available at end of speech).
* **TTS metrics.** TTFA (text → first sample; whole sentence, and chunked), RTF, ASR round trip (EN
  Parakeet-v2 int8, ZH Paraformer-zh int8), UTMOS22 (English-trained: for ZH read it only as a ranking) and
  DNSMOS overall.
* **Memory.** Peak RSS of the process tree (incl. worker/FLM server), GPU memory delta from DRM fdinfo.
  FastFlowLM's NPU buffers are host memory and are counted in its RSS (the amdxdna fdinfo sampler read 0).
* **Conditions.** `idle` = full stack resident (Flash-Next + MiniCPM-o + voice runtime), no LLM decode.
  `llm-decode` = devops' `scripts/speech/llm_load.py` (Flash-Next continuous decode, gufo `HSA_CU_MASK=0:0-23`)
  started 10 s before the measurement (`speech_eval/quant/with_llm.sh`); the LLM's own tok/s during the
  run is in `llm_load/`. CPU thread counts are given per row. NPU runs had devops' `npu_prep.sh hold`
  (GPU fclk pinned 2000 MHz, NPU pmode performance, runtime PM on).
* **Engines.** `speech_eval/quant/asr_run.py` = the asr_bench CLI plus two engines: `tcpp` (any
  transcribe.cpp GGUF, ggml backend cpu|rocm, worker under the nix toolchain) and `flm` (FastFlowLM 1.0.14 on
  the NPU, `flm serve -a <tag>` as a child, OpenAI `/v1/audio/transcriptions`). sherpa-onnx variants use asr's
  `sherpa` engine, Voxtral asr's `voxtral` engine with generated configs.
* All runs are single runs. Re-runs of the same variant agreed within 0.002 RTF when the box was quiet
  (Parakeet int8: 0.0198 / 0.0186); the first Parakeet int8 run (RTF 0.042) was disturbed by other jobs and is
  not used.

## A.1. Recommendation per architecture, component and device

LLM-decode costs: Flash-Next decoded at **25.9–28.4 tok/s** (median) while any CPU or NPU speech job in this
report ran, the same as without speech load in this session (26.4 during a light MiniCPM-o run; devops'
mask-23 reference 24.3–26.7). Voxtral on the GPU cut it to **12.9 tok/s** (§6).

| architecture / slot | component | **recommended variant** | device | size | RSS / GPU | accuracy vs best precision | speed |
|---|---|---|---|---|---|---|---|
| cascade, EN ASR | Parakeet-TDT-0.6B-v2 | **sherpa-onnx int8**, 4–8 threads | CPU | 631 MB | 1.07 GiB / 0 | WER 5.35 vs 5.09 fp32 (+5 errors in 1926) | RTF 0.019, p50 82 ms (8 thr); 0.035 / 156 ms under llm-decode |
| cascade, ZH ASR (fast) | Paraformer-zh / SenseVoice-Small (2024-07-17) | **int8** | CPU | 232 / 230 MB | 0.37 / 0.40 GiB | CER 7.34 vs 7.31 / 5.89 vs 5.86 fp32 | RTF 0.007–0.009, p50 35–44 ms |
| cascade, EN+ZH ASR (accurate) | Qwen3-ASR-0.6B | **sherpa-onnx int8** | CPU | 954 MB | 2.26 GiB | ZH CER 4.31 (GGUF F16 4.34); EN 6.33 (GGUF Q8_0 5.14) | RTF 0.085, p50 447 ms |
| cascade, ASR off the CPU/GPU | r2t2-1.7B (Qwen3-ASR-1.7B fine-tune) | FLM build (Q8_0/Q4_1) — **licence blocker** | NPU | 3.7 GB | 1.62 GiB / 0 GTT, ~0.6 core | EN 4.36, ZH 5.83 (best measured) | RTF 0.11–0.13, p50 0.56–0.60 s; 0.16–0.18 / 0.82–0.87 s under llm-decode |
| cascade, ASR off the CPU/GPU (permissive) | Whisper-large-v3-turbo | FLM Q4_1 + **client-side de-repeat** | NPU | 0.62 GB | 0.43 GiB / 0 | EN 5.14 (30.5 without fix), ZH 17.7 | RTF 0.20, p50 0.89 s |
| text/cascade streaming ASR | Voxtral Mini 4B Realtime | **Q4_0** (from F16), keep on GPU only if Flash-Next may lose half its tok/s | GPU | 2.5 GB | 4.23 GiB GTT | EN 12.56 / ZH 17.3, within noise of Q8_0/F16 | RTF 0.28 (alone), 0.48 under llm-decode |
| cascade, EN TTS | Kokoro-82M v1.0 (kokoro-onnx) | **int8 dynamic** (`model_quantized.onnx`), 4 threads | CPU | 89 MB | 0.55 GiB | round-trip WER 8.79 = fp32; UTMOS 4.47 = fp32 | TTFA p50 0.37 s, RTF 0.10; 0.83 s / 0.23 under llm-decode |
| cascade, ZH TTS | Kokoro multi-lang v1.1 (sherpa) | **fp32** (int8 is slower and worse) | CPU | 0.33 GB | 0.82 GiB | CER 9.26 (int8 9.81), UTMOS 2.93 (int8 2.19) | TTFA p50 0.51 s, RTF 0.13 |
| duplex / hybrid | MiniCPM-o 4.5 LLM | **Q4_K_M** (keep) ; IQ4_XS if 0.6 GiB matters | GPU | 5.0 GB | 11.1 GiB GPU | lower quants: KLD vs Q8_0 not better (§4.2) | step p50 90 / 177 ms idle / llm-decode |
| duplex / hybrid | MiniCPM-o TTS LM | F16 (keep) | GPU | 1.16 GB | — | Q8_0 saves only 0.28 GiB, had more slow steps | |
| VAD | Silero v5 | fp32 (2 MB) | CPU | | | nothing to gain | |

Default per device:
* **CPU**: sherpa-onnx int8 for every ASR model (Parakeet, Paraformer, SenseVoice, Zipformer, Qwen3-ASR);
  Kokoro EN int8-dynamic; Kokoro ZH and MeloTTS fp32. 4 threads is the knee for both ASR and TTS (§2.1, §3.1).
  GGUF/transcribe.cpp is not a CPU option (4–33× slower than sherpa int8 at the same accuracy).
* **GPU**: only what is already there (MiniCPM-o Q4_K_M; Voxtral Q4_0 if the text mode stays). A small CU
  slice is not viable for Voxtral (§6).
* **NPU**: FastFlowLM is the only working stack; ASR only (no TTS/VAD). r2t2 is the best ASR measured here
  on any device but needs a licence; Whisper-turbo works with the de-repeat guard (EN 5.1 %, ZH weak on
  conversational speech).

## A.2. ASR

### A.2.1 Parakeet-TDT-0.6B-v2 (EN; cascade + hybrid router transcript)

smoke-en, segment mode. Quiet-box runs (`idle-r2`, 02:10–02:14) unless noted.

| variant | runtime / device | disk | WER % | RTF | p50 / p90 ms | peak RSS |
|---|---|---|---|---|---|---|
| **int8** | sherpa-onnx CPU 8 thr | 631 MB | 5.35 | 0.019 | 82 / 158 | 1.07 GiB |
| int8 | sherpa-onnx CPU 4 thr | | 5.35 | 0.024 | 105 / 202 | 1.07 GiB |
| int8 | sherpa-onnx CPU 2 thr | | 5.35 | 0.034 | 147 / 304 | 1.07 GiB |
| int8 | sherpa-onnx CPU 16 thr | | 5.35 | 0.025 | 115 / 213 | 1.12 GiB |
| fp16 | sherpa-onnx CPU 8 thr | 1.2 GB | 5.09 | 0.021 | 93 / 176 | **3.95 GiB** |
| fp32 | sherpa-onnx CPU 8 thr | 2.4 GB | 5.09 | 0.021 | 95 / 171 | 2.67 GiB |
| fp32 | sherpa-onnx CPU 4 thr | | 5.09 | 0.030 | 131 / 259 | 2.67 GiB |
| GGUF F16 | transcribe.cpp CPU 8 thr (12:4x, idle) | 1.2 GB | 4.72 | 0.651 | 2675 / 6204 | 1.82 GiB |
| GGUF Q8_0 | transcribe.cpp CPU 8 thr | 696 MB | 4.57 | 0.160 | 649 / 1511 | 1.35 GiB |
| GGUF Q4_K_M | transcribe.cpp CPU 8 thr | 454 MB | 5.14 | 0.235 | 967 / 2218 | 1.04 GiB |
| int8, **llm-decode** | sherpa-onnx CPU 8 thr | | 5.35 | 0.035 | 156 / 319 | 1.08 GiB |
| fp32, **llm-decode** | sherpa-onnx CPU 8 thr | | 5.09 | 0.034 | 152 / 287 | 2.68 GiB |

* int8 vs fp32: +0.26 pt WER (103 vs 98 errors) — within noise; 1.6 GiB less RAM; same speed (int8 slightly
  faster at 8 threads). fp16 has no benefit on CPU: ONNX Runtime's CPU EP upcasts, RSS 3.95 GiB.
* Threads: 4 → 8 cuts p50 105 → 82 ms; 16 is slower than 8 (SMT siblings / contention). 4 threads is the
  sensible default next to the LLM; 8 if latency matters more than cores.
* LLM decoding nearly doubles ASR latency (p50 82 → 156 ms) — shared DRAM bandwidth — while Flash-Next kept
  26.2 tok/s. Still ~6 % of real time.
* transcribe.cpp's Parakeet is 8–33× slower on CPU (cause not profiled) although its decoding scored slightly
  better (Q8_0 4.57) → not a CPU option.

### A.2.2 Chinese / bilingual ASR (architect's shortlist)

smoke-zh, CPU 8 threads, idle, segment mode. EN column = smoke-en WER where run.

| model | variant | runtime | disk | ZH CER % | EN WER % | RTF (ZH) | p50 / p90 ms | peak RSS |
|---|---|---|---|---|---|---|---|---|
| Paraformer-zh 2025-10-07 | **int8** | sherpa | 232 MB | 7.34 | – | 0.0065 | 35 / 56 | 0.37 GiB |
| | fp32 | sherpa | 825 MB | 7.31 | – | 0.0087 | 46 / 72 | 1.12 GiB |
| SenseVoice-Small 2024-07-17 | **int8** | sherpa | 230 MB | 5.89 | 8.36 | 0.0085 | 44 / 76 | 0.40 GiB |
| | fp32 | sherpa | 895 MB | 5.86 | 7.74 | 0.0113 | 59 / 97 | 1.45 GiB |
| SenseVoice-Small (handy-computer GGUF) | F16 | transcribe.cpp | 470 MB | 5.86 | – | 0.286 | 1531 / 2819 | 0.74 GiB |
| | Q8_0 | transcribe.cpp | 253 MB | 5.83 | 7.63 | 0.071 | 409 / 696 | 0.54 GiB |
| | Q4_K_M | transcribe.cpp | 146 MB | 6.14 | – | 0.105 | 588 / 1027 | 0.44 GiB |
| Streaming Zipformer bilingual zh-en 2023-02-20 (segment-fed) | **int8** | sherpa online | 190 MB | 8.45 | – | 0.029 | 148 / 295 | 0.31 GiB |
| | fp32 | sherpa online | 357 MB | 8.31 | – | 0.039 | 207 / 388 | 0.50 GiB |
| Qwen3-ASR-0.6B | **int8** | sherpa | 954 MB | 4.31 | 6.33 | 0.085 | 447 / 774 | 2.25 GiB |
| | GGUF F16 | transcribe.cpp | 1.5 GB | 4.34 | 5.24 | 0.956 | 5091 / 9027 | 2.26 GiB |
| | GGUF Q8_0 | transcribe.cpp | 812 MB | 4.62 | 5.14 | 0.360 | 1952 / 3450 | 1.58 GiB |
| | GGUF Q4_K_M | transcribe.cpp | 563 MB | 4.48 | 5.66 | 0.451 | 2441 / 4274 | 1.34 GiB |

Under llm-decode (int8, 8 threads, smoke-zh): Paraformer CER 7.34, RTF 0.014, p50 74 ms; SenseVoice 5.89,
0.017, 96 ms; Qwen3-ASR-0.6B 4.31, 0.142, 739 ms. Flash-Next during these: 26.1–28.3 tok/s.

* int8 vs fp32 in sherpa-onnx: ZH Δ ≤ 0.14 pt CER (noise), 1.6–3.6× less RAM, ~25 % faster.
  The one larger gap is SenseVoice on English (+0.6 pt WER); fine for a ZH-first slot.
* Qwen3-ASR-0.6B: the sherpa int8 build loses ~1 pt WER on EN vs the GGUF builds (6.33 vs 5.14–5.24) but
  not on ZH; GGUF is 4–11× slower on CPU. GGUF Q8_0 vs F16 and Q4_K_M are all within noise on ZH.
* SenseVoice note: `sherpa-onnx-sense-voice-…-2025-09-09` is the Cantonese (WSYue) fine-tune (EN WER 24.7 %
  int8 / 24.1 % fp32 here); use the 2024-07-17 release.

### A.2.3 Voxtral Mini 4B Realtime (text / cascade streaming slot)

iGPU (ROCm, no CU mask), idle, voice-runtime and omni stopped to free GTT; segment mode with the runtime's
streaming settings (80 ms decode interval, 480 ms delay) — compare variants with each other, not with the
offline models above (see `03` for Voxtral's streaming latency).

| variant | disk | GPU mem | EN WER % | ZH CER % | RTF (EN) | p50 / p90 ms (EN) |
|---|---|---|---|---|---|---|
| F16 | 8.3 GB | 10.45 GiB | 12.25 | 19.79 | 0.694 | 3012 / 5906 |
| Q8_0 | 4.5 GB | 6.29 GiB | 12.51 | 18.99 | 0.389 | 1656 / 3405 |
| Q6_K | 3.5 GB | 5.29 GiB | 12.56 | 19.89 | 0.350 | 1499 / 3045 |
| Q5_K_M | 3.1 GB | 4.94 GiB | 11.73 | 20.89 | 0.321 | 1372 / 2797 |
| Q5_0 (made here) | 2.9 GB | 4.74 GiB | 12.62 | 20.41 | 0.309 | 1317 / 2689 |
| Q4_K_M (current) | 2.7 GB | 4.52 GiB | 13.66 | 20.34 | 0.299 | 1276 / 2595 |
| **Q4_0** (made here) | 2.4 GB | **4.23 GiB** | 12.56 | **17.30** | **0.278** | 1185 / 2409 |

* Accuracy differences across all quants (11.7–13.7 EN, 17.3–20.9 ZH) are not monotone in precision →
  noise at this set size; no quant is measurably worse than F16. Q4_0 is the smallest and fastest
  (ggml's Q4_0 kernels are the simplest) → recommended, saves 0.3 GiB GTT vs Q4_K_M. Confirm on a larger
  set before switching the live config.
* transcribe-quantize has no Q3/IQ presets; Q4_0/Q5_0 were made from the F16 file
  (`transcribe-quantize F16.gguf OUT.gguf --quant Q4_0`).
* CPU backend: *see §2.4*.

### A.2.4 Voxtral on the CPU

`LIMIT=60 speech_eval/quant/voxtral_gpu.sh variants/voxtral-cpu.txt smoke-en` — result: see
`reports/speech/data/mlq/asr_runs.csv` rows `vx-*-cpu` (*filled in §8 if finished*).

## A.3. TTS

### A.3.1 Kokoro-82M v1.0, EN (cascade)

tts_bench smoke_en, voice af_heart, kokoro-onnx (espeak-ng G2P).

| variant | disk | threads | cond. | TTFA p50 / p90 s | chunked TTFA p50 | RTF p50 | round-trip WER % | UTMOS | DNSMOS | RSS |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | 311 MB | 2 | idle | 0.69 / 1.15 | 0.55 | 0.189 | 9.21 | 4.47 | 3.39 | 0.77 GiB |
| fp32 | | 4 | idle | 0.44 / 0.71 | 0.35 | 0.121 | 8.79 | 4.47 | 3.39 | 0.77 GiB |
| fp32 | | 8 | idle | 0.33 / 0.55 | 0.25 | 0.088 | 8.79 | 4.47 | 3.39 | 0.77 GiB |
| int8 dynamic | 89 MB | 2 | idle | 0.54 / 0.94 | 0.43 | 0.149 | 8.79 | 4.47 | 3.37 | 0.55 GiB |
| **int8 dynamic** | | **4** | idle | 0.37 / 0.63 | 0.29 | 0.101 | 8.79 | 4.47 | 3.37 | 0.55 GiB |
| int8 dynamic | | 8 | idle | 0.29 / 0.52 | 0.24 | 0.080 | 8.79 | 4.47 | 3.37 | 0.55 GiB |
| uint8 | 170 MB | 4 | idle | 0.38 / 0.64 | 0.31 | 0.105 | 8.79 | 4.47 | 3.39 | 0.63 GiB |
| q4 (MatMulNBits) | 292 MB | 4 | idle | 0.44 / 0.73 | 0.35 | 0.120 | 9.21 | 4.49 | 3.40 | 0.75 GiB |
| fp32 | | 4 | **llm-decode** | 1.00 / 1.65 | 0.79 | 0.274 | 8.79 | | | 0.77 GiB |
| **int8 dynamic** | | 4 | **llm-decode** | 0.83 / 1.47 | 0.68 | 0.234 | 8.79 | | | 0.55 GiB |
| fp16 | 156 MB | 4 | idle | failed: empty audio for one prompt; ORT CPU has no fp16 kernels anyway | | | | | | |
| q8f16 | 86 MB | | | onnxruntime segfault on run → dropped | | | | | | |

Files: onnx-community/Kokoro-82M-v1.0-ONNX `onnx/model_*.onnx` (same graph as kokoro-onnx's
`kokoro-v1.0.onnx`), in `/srv/llm/models/tts/kokoro-v1.0-variants/`. The round-trip errors are the same 4
prompts for every variant (date, phone number, time, currency → text normalisation, not quantization).
→ **int8 dynamic, 4 threads**: same quality, −29 % RSS, 71 % smaller, ~17 % faster than fp32. LLM decoding
more than doubles Kokoro's TTFA (0.37 → 0.83 s) while Flash-Next kept 28.4 tok/s: DRAM bandwidth is the
shared resource, so TTS on the CPU is not free for latency.

### A.3.2 Chinese TTS (smoke_zh, 4 threads, idle)

| model | variant | disk | TTFA p50 / p90 s | RTF | round-trip CER % | UTMOS* | DNSMOS | RSS |
|---|---|---|---|---|---|---|---|---|
| Kokoro multi-lang v1.1 (sherpa, zf_001) | **fp32** | 0.33 GB | 0.51 / 0.99 | 0.131 | 9.26 | 2.93 | 3.17 | 0.82 GiB |
| | int8 | 0.11 GB | 1.73 / 3.44 | 0.450 | 9.81 | 2.19 | 3.16 | 0.64 GiB |
| MeloTTS zh_en (VITS, sherpa) | fp32 | 0.16 GB | 0.38 / 0.53 | 0.094 | 19.4 | 2.69 | 3.14 | 0.43 GiB |
| | int8 | 53.5 MB | *see §8* | | | | | |

\*UTMOS22 is trained on English; use it only to rank ZH variants. Kokoro ZH int8 (sherpa release) is 3.4×
slower than fp32 on this CPU and scores clearly lower → keep fp32. Note:
`/srv/llm/models/tts/sherpa/vits-melo-tts-zh_en/model.int8.onnx` is a 133-byte git-LFS pointer; tts_bench
skips such stubs, so any "Melo int8" from that dir actually ran fp32. The real file is in
`/srv/llm/models/melotts/vits-melo-tts-zh_en-int8/`.

## A.4. Duplex / hybrid: MiniCPM-o 4.5

### A.4.1 Components and what can be quantized

| part | file | size | quantizable with stock tools? |
|---|---|---|---|
| LLM (Qwen3-8B arch) | MiniCPM-o-4_5-Q4_K_M.gguf | 5.03 GB | yes (llama-quantize; openbmb ships Q4_0…Q8_0, F16) |
| audio encoder (Whisper arch) | audio-F16 | 0.66 GB | no — llama-quantize: "unknown model architecture: 'whisper'" |
| TTS LM (llama arch) | tts-F16 | 1.16 GB | yes: Q8_0 with `--tensor-type head_code=f16` (6562-col head not divisible by 32) → 0.48 GB |
| token2wav (flow matching + HiFi-GAN) | 5 custom ggufs | 0.92 GB | no tool |
| vision (SigLIP) | vision-F16 | 1.10 GB | not quantized; the server always loads it (paths derived from `-m`, no flag) → skipping it needs a server patch (≤1.1 GB saving, not measured) |

### A.4.2 LLM quality proxy: KL divergence vs openbmb Q8_0 (CPU, 16 × 512 tokens of EN+ZH FLEURS text)

| variant | source | file | mean KLD | median KLD | 99 % KLD | same top-1 % |
|---|---|---|---|---|---|---|
| Q8_0 vs itself | openbmb | 8.71 GB | 0.000001 | 0.000000 | 0.00004 | 100.0 |
| Q4_K_M | openbmb | 5.03 GB | 0.594 | 0.042 | 7.55 | 76.6 |
| IQ4_XS | requantized here from Q8_0 | 4.59 GB | 0.312 | 0.052 | 4.11 | 78.2 |
| Q3_K_M | requantized here from Q8_0 | 4.12 GB | 0.451 | 0.122 | 3.94 | 71.7 |

The self-check proves the pipeline is deterministic. The heavy tails (99 % KLD 4–7.5 nats, mean ≫ median)
are unusual for 4-bit quants of an 8B model; *§8 adds openbmb's Q4_0 / Q5_K_M / Q6_K and a Q4_K_M made here
from Q8_0, to tell whether openbmb's k-quants come from a different checkpoint than their Q8_0.* Raw-text
KLD is only a proxy for conversational quality.

### A.4.3 Duplex step time and GPU memory per variant

`speech_eval/quant/duplex_sweep.sh logs/cases/multi …`: omni stopped, the variant started on :9060 from a
symlinked model dir (`minicpm_variant.sh`), duplex_probe with the runtime's session settings (sliding window
basic, tts 40/200, listen_prob_scale 1.25, no video), 61 one-second steps, once idle and once while Flash-Next
decodes. GPU memory = the server's DRM fdinfo after the runs (models are loaded at the first session).

| LLM variant | GPU mem | Δ vs Q4_K_M | step p50 / p90 / max ms, idle | step p50 / p90 / max ms, llm-decode | steps > 1 s | Flash-Next tok/s meanwhile |
|---|---|---|---|---|---|---|
| Q8_0 | 12.80 GiB | +1.65 | 116 / 286 / 717 | **OOM**: GTT exhausted with gufo resident (cudaMalloc 437 MiB failed) | – | – |
| Q6_K | 12.59 GiB | +1.45 | 106 / 137 / 493 | 188 / 202 / 669 | 0 | 25.9 |
| Q5_K_M | 11.86 GiB | +0.72 | 94 / 142 / 534 | 160 / 551 / 1384 | 4 | 26.1 |
| **Q4_K_M** (baseline) | 11.14 GiB | 0 | 90 / 120 / 270 | 177 / 187 / 387 | 0 | 26.4 |
| Q4_K_M + TTS Q8_0 | 10.86 GiB | −0.28 | 97 / 316 / 422 | 180 / 703 / 1737 | 3 | 26.2 |
| Q4_0 | 10.92 GiB | −0.22 | 86 / 131 / 365 | 146 / 234 / 787 | 0 | 25.5 |
| IQ4_XS (from Q8_0) | 10.57 GiB | −0.57 | 82 / 89 / 124 | 128 / 143 / 186 | 0 | 27.0 |
| Q3_K_M (from Q8_0) | 10.39 GiB | −0.75 | 87 / 161 / 238 | 142 / 188 / 856 | 0 | 26.9 |

* Every variant keeps up with real time (1 s budget) in p50/p90; the step time depends mostly on whether the
  model is speaking in that step, and the replies differ per run (temperature 0.7: 2.8–22.6 s of speech), so
  differences of tens of ms between variants are not significant (single runs).
* Memory: going from Q4_K_M down saves 0.2–0.75 GiB of the ~11 GiB; Q8_0 does not fit next to Flash-Next.
* KLD (§4.2) gives no reason to prefer a lower quant. **Keep Q4_K_M**; IQ4_XS is the option if ~0.6 GiB GTT is
  needed (same speed, KLD not worse than Q4_K_M on this proxy). The TTS-LM Q8_0 saved only 0.28 GiB and its
  run had the worst tail (3 steps > 1 s) → not recommended.

## A.5. NPU (XDNA2, RyzenAI-npu5, aie2p, 8 usable columns)

### A.5.1 What runs on this NPU under Linux today

| stack | status (kernel 7.0 in-tree amdxdna, XRT 2.25 noble debs, NPU fw 1.1.2.65) |
|---|---|
| **FastFlowLM 1.0.14** (2026-11-25) | **Works, no root needed**: portable tarball in `/srv/llm/envs/flm/1.0.14`, `flm validate` OK, memlock 15.9 GB sufficient. Speech models: `whisper-v3:turbo` (Q4_1, 0.62 GB) and `r2t2:1.7b` (3.7 GB). No TTS, VAD, Parakeet, Paraformer. Prebuilt per-model NPU engines: we cannot convert our own models into it. |
| ONNX Runtime Vitis AI EP / Ryzen AI SW (Quark INT8/BF16) | **Blocked**: ORT docs list the Ryzen AI EP for Windows only; the Linux 1.6.1 package needs a download behind an AMD Early-Access login (not scriptable, not available here). Without it no ONNX model (Parakeet, Silero, Kokoro, Zipformer) can be compiled for this NPU. |
| IREE-AMD-AIE | No binary releases (GitHub API: 0 releases, last push 2026-09-07). Needs a source build of IREE + plugin; op coverage is matmul/conv level. Not attempted. |
| mlir-aie / IRON | Wheels 1.4.5 / 1.4.6.dev available; kernel-level programming (what gufo-npu-main used for Flash-Next GEMMs). Porting a speech model means writing its kernels by hand — out of scope. |

Safety: every NPU run had devops' `scripts/speech/npu_prep.sh hold`; no hang, including runs concurrent with
Flash-Next decoding.

### A.5.2 Measured: ASR on the NPU (FastFlowLM)

| model | set | cond. | WER/CER % | RTF | p50 / p90 ms | peak RSS (incl. server) | CPU | Flash-Next tok/s |
|---|---|---|---|---|---|---|---|---|
| r2t2:1.7b | smoke-en | idle | **4.36** | 0.127 | 561 / 1153 | 1.62 GiB | 0.60 core | – |
| r2t2:1.7b | smoke-en | llm-decode | 4.36 | 0.181 | 815 / 1638 | 1.66 GiB | 0.83 core | 25.9 |
| r2t2:1.7b | smoke-zh | idle | **5.83** | 0.111 | 605 / 964 | 1.62 GiB | 0.64 core | – |
| r2t2:1.7b | smoke-zh | llm-decode | 5.83 | 0.160 | 869 / 1395 | 1.63 GiB | 0.90 core | 25.9 |
| whisper-v3:turbo Q4_1 | smoke-en | idle, as-is | 30.53 | 0.203 | 898 / 1275 | 0.40 GiB | 0.68 core | – |
| whisper-v3:turbo Q4_1 | smoke-en | idle, **de-repeat** | **5.14** | 0.203 | 894 / 1302 | 0.43 GiB | 0.69 core | – |
| whisper-v3:turbo Q4_1 | smoke-zh | idle, as-is | 17.99 | 0.205 | 1081 / 1488 | 0.44 GiB | 0.67 core | – |
| whisper-v3:turbo Q4_1 | smoke-zh | idle, trim + de-repeat | 17.68 | 0.206 | 1085 / 1499 | 0.45 GiB | 0.66 core | – |

* No GTT and well under one CPU core; the LLM kept 25.9 tok/s. LLM decoding still slows the NPU ASR by ~45 %
  (RTF 0.127 → 0.181): DRAM bandwidth is shared.
* r2t2 is the most accurate ASR measured on any device in this report (EN 4.36 vs Parakeet 5.09–5.35; ZH 5.83
  vs Qwen3-ASR-0.6B 4.31 / SenseVoice 5.89). Batch only: FLM 1.0.14 streams from a file but exposes no live
  microphone streaming.

**Whisper end-of-utterance loops (team-lead's mitigation attempt).** As-is, 2 of 157 EN utterances (and 1 of
148 ZH) end in a repetition loop that carries almost all the insertions (279 + 211 of 502 EN; 210 ZH):
`"…dignified entrance into the literary world-the world-the world-…"`, `"…as she wishes-i-i-i-i-…"`,
`"嗯,嗯,嗯,现在,很注重,就是爱国主义教育,嗯,嗯,嗯,…"`. Tried, each on smoke-en:

| mitigation | EN WER % |
|---|---|
| none | 30.53 |
| `language=en` | 30.48 |
| 1 s trailing silence pad | 30.48 |
| Silero trailing trim (cut 0.2 s after last speech) | 19.83 (fixes one of the two loops) |
| **client-side de-repeat** (drop a ≥3× repeated 1–8-word n-gram run at the end, keep one) | **5.14** |
| trim + de-repeat | 5.40 |

FLM's API offers `language`, `prompt`, `response_format` but no temperature fallback / compression-ratio /
max-token controls, so the guard has to be client-side (`derepeat()` in `speech_eval/quant/engines_mlq.py`;
it would also collapse a genuine "okay okay okay"). The remaining ZH error is not loops: 409 of the 513
character errors are on WenetSpeech meeting/net (31 % CER there vs ~1 % on AISHELL), plus 9 utterances
output in Traditional script — model weakness on conversational Mandarin, not quantization.

### A.5.3 Licences on the NPU path

* FastFlowLM CLI/runtime: MIT. NPU kernel binaries (`.xclbin`, engine `.so`): free for any use incl.
  commercial; redistribution only **unmodified** with `LICENSE_BINARY.txt` → shipping them next to
  `libiwsim_speech` (dlopen / linked .so) is fine; static embedding or modification is not.
* r2t2 weights: NetEase Youdao Model License — royalty-free **only** below 100 M MAU **and** RMB 1 bn annual
  revenue (incl. affiliates); above that a written licence from Youdao is required before any use → a blocker
  for TCL without a deal. Whisper weights: MIT.

## A.6. iGPU with a CU mask (placement alternative)

Voxtral Q4_K_M, smoke-en, while Flash-Next decodes (gufo on CUs 0-23), voice-runtime's own Voxtral stopped.

| Voxtral CUs | Voxtral RTF | p50 / p90 ms | Flash-Next tok/s (median) |
|---|---|---|---|
| all (no mask) | 0.476 | 2193 / 4067 | **12.9** |
| 24-39 (16 CUs, disjoint from gufo) | 0.727 | 3105 / 6267 | 18.2 |
| 36-39 (4 CUs) | **1.94** (first 31 utts; stopped — slower than real time) | 11321 / 16329 | 23.1 |
| (reference) CPU/NPU speech jobs | – | – | 25.9–28.4 |

A GPU model that has to run in real time costs Flash-Next 30–50 % of its decode rate even on disjoint CUs
(shared DRAM bandwidth and scheduler), and a few reserved CUs are too slow for a 4B model. A CU slice is only
plausible for small models (an encoder of ≤0.6B); the measured CPU/NPU options already cost the LLM nothing
measurable. → **Keep speech off the GPU** except the duplex model that is already there.

## A.7. Reproduce

```sh
cd ~/projects/intelligent_wakeup-sim
speech_eval/quant/fetch.sh parakeet kokoro voxtral minicpm zh     # variants -> /srv/llm/models/<model>/...
FLM_MODEL_PATH=/srv/llm/models/flm /srv/llm/envs/flm/1.0.14/flm pull r2t2:1.7b   # and whisper-v3:turbo
speech_eval/quant/make_configs.sh                                 # Voxtral variant configs (git-ignored)
speech_eval/quant/minicpm_variant.sh Q4_K_M [q8_0]                # MiniCPM-o variant dirs (symlinks)
speech_eval/quant/batch.sh <jobfile>                              # one command per line, lock holds ≤18 min
#  job lines used (logs/speech-team/mlq/jobs-{1,2}.txt), e.g.
#   ONLY=pk-int8-sherpa-t8 speech_eval/quant/sweep_asr.sh $PWD/speech_eval/quant/variants/parakeet-cpu.txt smoke-en 0 idle
#   FLM_DEREPEAT=1 ONLY=npu-whisper-derep speech_eval/quant/sweep_asr.sh $PWD/speech_eval/quant/variants/npu.txt smoke-en 0 idle
#   speech_eval/quant/voxtral_gpu.sh $PWD/speech_eval/quant/variants/voxtral-a.txt smoke-en smoke-zh
#   speech_eval/quant/duplex_sweep.sh $PWD/logs/cases/multi Q4_K_M Q4_0 IQ4_XS-fromQ8
#   speech_eval/quant/with_llm.sh <name> env ONLY=kk-int8dyn-t4 speech_eval/quant/sweep_tts.sh $PWD/speech_eval/quant/variants/tts.txt llm-decode
#   nice -n 19 speech_eval/quant/kld_minicpm.sh base | <variant.gguf>...
python3 speech_eval/quant/collect.py                              # -> reports/speech/data/mlq/{asr,tts}_runs.csv
```
Quantization: `third_party/transcribe.cpp/build-tools/bin/transcribe-quantize <F16.gguf> <out.gguf> --quant Q4_0`
(build: `cmake -DTRANSCRIBE_BUILD_TOOLS=ON`, target `transcribe-quantize`);
`third_party/llama.cpp-omni/build-hip/bin/llama-quantize --allow-requantize MiniCPM-o-4_5-Q8_0.gguf out.gguf IQ4_XS`
and `llama-quantize --tensor-type head_code=f16 tts/MiniCPM-o-4_5-tts-F16.gguf out.gguf Q8_0`.
Artifacts kept in `/srv/llm/models/` (see §9).

## A.8. Late results

*Filled from the last queued jobs (Voxtral CPU, Melo int8, KLD of openbmb Q4_0/Q5_K_M/Q6_K and of a
Q4_K_M made here).*

## A.9. Disk

*Filled after clean-up.*
