
## P2.4 Parakeet v3: which int8 file
| variant (encoder) | source | short-en | short-de | short-fr | PTT p50 cmd-de ms | peak RSS MiB (short) | files MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| sherpa-onnx int8 release (`pk3`) | k2-fsa | 5.96 | 7.02 | 7.12 | 119 | 1287–1299 | 640 |
| mlq `i8mm` (MatMul-only int8) | `/srv/llm/models/mlq-p2/parakeet-v3-i8mm` | **4.60** | **5.15** | 5.90 | **66** | 1132–1229 | 856 |
| mlq `i8pw-optext` (int8 except depthwise/pre-encode; ORT-optimised external data) | `/srv/llm/models/mlq-p2/parakeet-v3-i8pw-optext` | 4.62 | 5.31 | **5.86** | 117 | **857–926** | 652 |
All three on the same harness/scoring (4 threads, idle). mlq's root cause and conversion recipe: `04-quantization.md` v2.
Choice: `i8pw-optext` when memory rules (−0.3 GiB), `i8mm` when latency/RTF rules (≈1.8× faster decode); accuracy
is the same within noise. The release file must not ship.

## P2.5 Threads, LLM load (cmd sets = PTT commands) and cold/warm reload
4 threads is the knee: 2 → 4 threads cuts latency ~30 %, 4 → 8 only another 0–25 % at 2.5–3× the CPU; the LLM-decoder
ZH models (Fun-ASR-Nano, Qwen3-ASR) do not get faster beyond 4 threads at all. Under the LLM decode load every model's
decode time roughly doubles (CPU and iGPU share the ~85 W package budget); the LLM kept 27.6–28.6 tok/s with the
4-thread ASR runs and 26.0 tok/s with 8-thread ZH runs (`reports/speech/data/asr/load/20261130-*-p2-group.json`).
Cohere Transcribe (2B, Apache-2.0) is the most accurate model on cmd-de/fr/en (3.53 / 5.38 / 7.16) but needs 3.4 GiB
RSS and 250–320 ms at 8 threads; it was run on the cmd sets only (memory priority → reference, not a pick).
{{EXTRA}}
Load table: files MiB = everything in the model dir except test wavs/docs (Zipformer-FR also ships its fp32 files; it
loads the int8 ones). Clip: 4.5 s FLEURS utterance in the model's language; 3 cold + 3 warm repetitions, median.


## P2.6 Not recommended / excluded
- Whisper (MIT) on CPU via sherpa int8: slower and less accurate than Parakeet in EN/DE (table above); Whisper-base is
  not usable in DE/FR (23–35 % WER). Whisper on NPU (FastFlowLM) is accurate (DE 5.46) but costs ~2.3 GiB unevictable
  RAM and ~4 s cold reload *(mlq)* → not while memory is priority #1.
- Omnilingual-ASR 300M CTC v2 (Apache): DE 17.8 / FR 23.3 %, no punctuation.
- Moonshine base EN (MIT): 12.8 % short-en; non-EN Moonshine models are under a community licence (excluded).
- Kroko streaming Zipformers (CC-BY-SA, share-alike → flagged): small (68 MB, 0.2 GiB) but 8.4–11.7 %, and 1.2 s to load.
- Zipformer-FR 2023 (Apache): 13.9 %, upper-case without punctuation.
- r2t2 (NPU, Qwen3-ASR-1.7B fine-tune): revenue-capped licence → excluded. FunASR-licensed models (SenseVoice,
  Paraformer) listed but flagged; FastConformer "blend" en-de-es-fr is under NGC Terms of Use (flagged).
- Canary-1B-v2: no sherpa-onnx/CPU-ready export found; not tested. Vosk small DE/FR (Apache) need a Kaldi decoder
  (not in sherpa-onnx Python) — downloaded, not run (published CV-FR WER ≈ 24 %).
- Biasing/hotwords (out of scope): Parakeet/FastConformer transducers support sherpa's hotword contexts; LLM-decoder
  models (Qwen3-ASR, Fun-ASR-Nano) accept prompts; not measured.

## P2.7 Method & exact commands
```sh
# accuracy + PTT latency (segment mode), one bench.lock hold per model or group (-g); -t threads; -c llm-decode
speech_eval/bench/p2_sweep.sh [-g] [-t 4] [-c idle|llm-decode] "cmd-de short-de" pk3-i8pw canary180 fc-de-pc
#  = cd ../aibox-speech-bench && ASR_DATA=/srv/llm/benchmarks/speech uv run python -m asr_bench run -e sherpa \
#      --model DIR --lang de -s short-de --threads 4 --tag p2-<key>-t4 --condition idle
# dictation (VAD chunks; or --strategy fixed:30)
uv run python ../intelligent_wakeup-sim/speech_eval/bench/longform.py -s long-de --limit 6 --lang de --threads 4 \
   --strategy vad --min-sil 1.0 --max-seg 20 --model DIR [--kind nemo_transducer]
# cold / warm reload (fresh process; cold = model files evicted with posix_fadvise DONTNEED, verified with mincore)
uv run python ../intelligent_wakeup-sim/speech_eval/bench/loadprobe.py --model DIR --clip WAV --threads 4 --reps 3 --tag KEY
# collect + tables
uv run python ../intelligent_wakeup-sim/speech_eval/bench/p2_collect.py      # rescoring from hyp.jsonl, copies raw data
python3 speech_eval/bench/p2_tables.py [--extra]
```
Model keys → directories: `speech_eval/bench/p2_sweep.sh` (`model()`). Models live in `/srv/llm/models/asr/sherpa`,
`/srv/llm/models/asr/sherpa-p2` (phase-2 downloads) and `/srv/llm/models/mlq-p2` (mlq's re-quantised Parakeet v3).

---

# Phase 1 (2026-11-26, EN/ZH cascade) — unchanged below
