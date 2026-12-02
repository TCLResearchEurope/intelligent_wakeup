# 08 — Model shortlist and bag of tricks (EN, DE, FR, ZH)

Owner: lead. Status: **phase 2 final, 2026-12-01**. This is the BU-facing summary. Every number is taken from the
team reports and their raw data:
- 03 (ASR): `reports/speech/03-latency-quality.md`
- 04 (quantization and load tricks): `04-quantization.md`
- 05 (platform, bundles, soak): `05-platform-ops.md`
- 07 (TTS): `07-tts-shortlist.md`

Test data is described in `02-test-data.md`.

## Scope (from the BU)
- **What we deliver:** a ranked model list plus a bag of tricks, as ready-to-run bundles. We are not building the
  inference or dialog pipeline.
- **Hardware:** Ryzen AI MAX+ 395 box. The LLM is MiniMax M2.x and owns the memory. **Memory comes first.** Speech
  models may be killed and reloaded later, so reload time is a key metric.
- **Devices:** CPU first, NPU optional, no GPU.
- **Languages:** EN, DE, FR, ZH. The user or the system sets the language.
- **Input:** push-to-talk.
- **Scenarios:** short commands and dictation (long-form, with punctuation and casing).
- **TTS:** one neutral voice per language, short replies.
- **Licences:** permissive or CC-BY.

All numbers below were measured on the CPU with 4 threads and the LLM idle, unless stated otherwise.

**ASR columns (§1):**
- **PTT latency:** time from push-to-talk release to the final text.
- **Cold → first text:** the model files are evicted from page cache, then a fresh process is started and timed until it
  returns its first transcript.

**TTS columns (§2):**
- **TTFA:** time to first audio. It is the synthesis time of the first sentence of the reply.
- **RSS:** process memory after speaking one short reply.

## 1. ASR picks

| lang | scenario | **pick** | WER/CER | PTT latency p50 | peak RSS | cold → first text | low-memory alternative |
|---|---|---|---|---|---|---|---|
| EN | commands | **Parakeet-TDT-0.6B v3, mlq `i8pw-optext`** | 4.6 short / 8.2 cmd | 106–173 ms | 0.69–0.86 GiB | 0.96 s | Canary-180M-flash int8: 5.7 / 9.1, 0.5–0.6 GiB, 0.85 s |
| EN | dictation | Parakeet v3 `i8mm-optext` | long-en 1.6 (PC-WER 6.4) | 0.11 s after release | 0.86 GiB (allow 1.9 GiB for hour-long dictation, see §5) | – | Canary-180M |
| DE | commands | **Parakeet v3 `i8pw-optext`** (same model) | 5.3 / 3.8 | 117–180 ms | as EN | as EN | FastConformer-hybrid-large-pc DE int8 (CC-BY): 7.0 / 4.3, **45–66 ms**, 0.35–0.5 GiB, 0.64 s |
| DE | dictation | Parakeet v3 | long-de 8.5 (PC 12.0)¹ | 0.09 s | | | FastConformer DE |
| FR | commands | **Parakeet v3 `i8pw-optext`** (same model) | 5.9 / 6.2 | 117–178 ms | as EN | as EN | Canary-180M: 8.8 / 8.1 |
| FR | dictation | Parakeet v3 `i8mm` | long-fr 7.2 (PC 10.6)¹ | 0.20 s | | | Canary-180M |
| ZH | commands | **Fun-ASR-Nano int8**² ≈ Qwen3-ASR-0.6B int8 (Apache) | CER 4.3 / 8.6 (Qwen3: 4.6 / 9.1) | 254–462 ms | 1.6–1.8 GiB (Qwen3 1.7–2.6) | 2.96 s (Qwen3 2.45 s) | SenseVoice-Small int8: 6.1 / 11.2, 48 ms, 0.4 GiB, 0.63 s, **FunASR licence, flagged** |
| ZH | dictation | Fun-ASR-Nano | long-zh 4.6 (PC 6.5)³ | 0.46 s | | | none clean |

¹ The long-de and long-fr references are edited parliament transcripts, so absolute WER is too high. Use these sets for
ranking only.
² Fun-ASR-Nano is **not bundled**. Its GitHub repo's Apache-2.0 covers code only. The weights repo has only an
`apache-2.0` metadata tag plus a "custom" label. The ONNX export has no licence at all. Get written confirmation
from the licensor before shipping it. Until then the ZH ASR bundle is Qwen3-ASR-0.6B (Apache-2.0, CER 4.6).
³ long-zh is joined FLEURS sentences from several speakers, not real single-speaker dictation.

**Commands set (cmd):** Common Voice short sentences stand in for commands. No licence-clean set of real commands exists.

**Main points:**
- One 0.65 GB model covers EN, DE and FR.
- Chinese is the expensive language: about 2 GiB of RAM and about 3 s to reload. The small, fast Chinese model has an
  unclear licence.

## 2. TTS picks

| lang | **pick** | round-trip WER/CER | UTMOS | TTFA p50 | RSS (reply) | low-memory / fastest alternative |
|---|---|---|---|---|---|---|
| EN | **Kokoro-82M v1.0 int8**, af_heart | 7.1 | 4.47 | 296 ms | 0.26 GiB, ready 0.19 s (bundle) | Piper 1.5 en_US-joe (CC0): 8.9, 35 ms, 0.20 GiB |
| DE | **KittenTTS 2 nano**, Anna (Apache) | 13.6 (CER 9.4) | 3.94 | 146 ms | 0.33 GiB | Piper 1.5 de_DE-thorsten (CC0): 17.7, 28 ms, 0.22 GiB |
| FR | **KittenTTS 2 mini**, Camille (Apache) | 9.2 (CER 7.0) | 4.17 | 402 ms | 0.4–0.6 GiB | Piper 1.5 fr_FR-siwis (CC-BY): 10.9, 28 ms, 0.21 GiB; Kitten nano FR 9.4, 0.33 GiB |
| ZH | **Kokoro v1.1-zh**, zf_001, **+ WeTextProcessing TN** | CER 14.8 | – | 372 ms | 0.70 GiB | MeloTTS zh_en (MIT, data undisclosed): 12.8, 222 ms, 0.38 GiB |

**What the quality scores are:** nobody has listened to the audio yet. UTMOS and the ASR round trip are proxies.
UTMOS is trained on English, so for DE, FR and ZH read it as a ranking only.

**With the LLM decoding in the background:** TTFA about doubles. Kokoro EN goes 0.30 → 0.59 s, Kokoro ZH 0.37 → 0.84 s.
Piper stays under 80 ms.

**Text normalisation is the cheapest quality gain:**

| lang | normaliser | effect | cost |
|---|---|---|---|
| ZH | WeTextProcessing | CER on the TN set 26.4 → 15.6 % | 4 ms |
| EN | NeMo TN | WER 32.3 → 25.1 % | – |
| DE, FR | rule-based (num2words + regex) | −4 to −10 WER points | under 2 ms |

## 3. Bag of tricks (measured)

| # | trick | applies to | gain | cost |
|---|---|---|---|---|
| 1 | **Re-quantise Parakeet v3 with the depthwise convs kept in fp32** (`i8pw`). The public sherpa int8 release is lossy. | Parakeet v3 | +1.5–2 WER points back (DE 7.0 → 5.3) | none; the files are 0.8 MiB larger |
| 2 | **Save the ORT-optimised model with external weights**, then load it with optimisations off | all ORT models | −140 MiB (Parakeet), load 0.93 → 0.62 s; Kokoro load 0.25 → 0.11 s | regenerate when the ORT version changes (pinned in the manifest) |
| 3 | **`malloc_trim(0)` after load and after unload** | all | −70–85 MiB after load. After unload, RSS goes from about 800 to 65 MiB | none |
| 4 | **Run ASR and TTS in one process** | all | −139 MiB | shared fate: one crash takes down both |
| 5 | **Load on PTT press** | all | cold start (about 1 s ASR, 0.2–0.45 s TTS) is hidden behind the user's speech | Chinese models (about 3 s) do not fit inside a short command |
| 6 | **4 threads** | all | RSS does not depend on thread count; 8 threads is at most 25 % faster for 2.5–3× the CPU | – |
| 7 | **Text normaliser in front of TTS** | TTS | see §2 | – |
| 8 | **Dictation chunking: VAD with 1.0 s minimum silence and 20 s maximum chunk** | ASR dictation | 0.3 s silence adds stray full stops (DE PC-WER 17.5 vs 12.4); fixed 20 s windows are about 10× worse | partials arrive one chunk behind speech (0.35–1.1 s) |
| 9 | **C++ sherpa binary instead of Python** | sherpa models | −58 MiB | integration work |
| 10 | **Kill speech early and gate reloads on MemAvailable** | BU integration | see §5 | – |

Rejected, because each was worse or did nothing:
- int4 (MatMulNBits)
- fp16 on the CPU
- ORT arena off
- `use_device_allocator_for_initializers`
- Whisper on the CPU
- Chatterbox (6.7 GiB, RTF over 3)

## 4. NPU verdict: not recommended while memory comes first

- **Memory:** FastFlowLM Whisper-turbo really costs **about 2.3 GiB of unevictable RAM**. RSS is only 0.29 GiB, plus
  2 GiB of NPU buffers mapped through `/dev/accel0`. The phase-1 figure of 0.43 GiB was wrong.
- **Reload:** about 4 s cold.
- **Accuracy:** at or below Parakeet v3 on the CPU (DE 5.5, FR 7.4, cmd-en 10.9). It also needs a guard against
  repetition loops.
- **When to revisit:** if the CPU, not RAM, becomes the bottleneck, for example long dictation while the LLM is
  saturated.

## 5. Memory budget and operating advice for the BU

| stack | peak RSS | ready after cold spawn |
|---|---|---|
| EN/DE/FR ASR (Parakeet v3) + Kokoro TTS, one process, tricks 2–4 | **about 1.2 GiB** | 1.6 s |
| Separate bundles: EN/DE/FR ASR | 0.69 GiB | 0.67–0.90 s |
| Separate bundles: Kokoro EN or FR | 0.26 GiB | 0.19 s |
| ZH ASR (Fun-ASR-Nano or Qwen3-ASR) + Kokoro ZH | about 2.4–2.7 GiB | about 3 s |
| Hour-long dictation (Parakeet) | allow **1.9 GiB** for the ASR process | – |

Dictation note: allocator high-water marks grow and then plateau (devops' 65-minute soak). There is no leak.

**Stability and leaks:**
- 2 h cascade soak: 0 errors.
- 65 min dictation soak: 10.8 h of audio, 0 errors, no drift.
- 200 load/unload cycles and 50 kill-and-reload cycles per engine: no leak.

**Cost to the LLM:**

| speech load | LLM slowdown |
|---|---|
| Real-time ASR + TTS | −0.4 to −1.2 % |
| Back-to-back ASR at 4 threads | up to −4 % |

The LLM was Flash-Next. MiniMax M2.x was not on the box.

**Kill and reload:**
- Cold vs warm reload differs by only 0.02–0.35 s on NVMe, so killing an idle speech process is cheap.
- Do it **before** memory runs out. In our OOM incident (05 §7) the kernel killed the user session and tmux before it
  killed the large process.
- Under real memory pressure, reload took 5–8 s, and the first result took up to 56 s.

**Recommendations:**
- Give speech processes a high `oom_score_adj`, or a cgroup memory limit.
- Reload only if MemAvailable is at least about 2× the bundle's peak.

## 6. Deliverables

Ready-to-run bundles live in `deliverables/speech-models/`; the weights are in `/srv/llm/speech-bundles/`.

Each bundle has:
- `manifest.json`: licence and attribution, sha256, pinned runtime, metrics with links to the raw data;
- `run.py`: ASR `wav → text` (`--long --partials` for dictation), TTS `text → wav`;
- a README.

Every bundle passes `--verify-all` and an offline check (strace: 0 network sockets). The bundles were measured with
the LLM idle and 4 threads; full details are in 05 §8.1.

| task | lang | bundle | licence | disk MiB | cold / warm ready s | peak RSS MiB |
|---|---|---|---|---|---|---|
| ASR | en, de, fr | asr-multi-parakeet-tdt-0.6b-v3-int8 (i8pw-optext) **pick** | CC-BY-4.0 | 653 | 0.90 / 0.67 | 686 |
| ASR dictation | en, de, fr | asr-multi-parakeet-tdt-0.6b-v3-i8mm-dictation | CC-BY-4.0 | 857 | 0.69 / 0.57 | 861 |
| ASR | en | asr-en-parakeet-tdt-0.6b-v2-int8 | CC-BY-4.0 | 632 | 1.26 / 1.10 | 807 |
| ASR low-mem | en, de, fr | asr-multi-canary-180m-flash-int8 | CC-BY-4.0 | 199 | 0.66 / 0.59 | 333 |
| ASR low-mem | de | asr-de-fastconformer-hybrid-large-pc-int8 | CC-BY-4.0 | 131 | 0.62 / 0.55 | 225 |
| ASR | zh (+en, de, fr) | asr-multi-qwen3-asr-0.6b-int8 **ZH pick until Fun-ASR licence is confirmed** | Apache-2.0 ⚑ | 944 | 1.91 / 1.65 | 1984 |
| TTS | en | tts-en-kokoro-82m-v1.0-int8 **pick** | Apache-2.0 | 115 | 0.21 / 0.19 | 264 |
| TTS | de | tts-de-kittentts2-nano **pick** | Apache-2.0 | 19 | 0.45 / 0.44 | 224 |
| TTS | fr | tts-fr-kittentts2-mini **pick** | Apache-2.0 | 83 | 0.64 / 0.63 | 400 |
| TTS | zh | tts-zh-kokoro-82m-v1.1-zh-fp32 **pick** | Apache-2.0 | 401 | 0.96 / 0.87 | 635 |
| TTS | fr | tts-fr-kokoro-82m-v1.0-int8 | Apache-2.0 | 115 | 0.22 / 0.19 | 261 |
| TTS low-mem | en | tts-en-piper15-joe | CC0-1.0 | 60 | 0.29 / 0.29 | 187 |
| TTS low-mem | de | tts-de-piper15-thorsten-medium | CC0-1.0 | 60 | 0.30 / 0.27 | 163 |
| TTS low-mem | fr | tts-fr-piper15-siwis-medium | CC-BY-4.0 | 60 | 0.30 / 0.30 | 183 |

- ⚑ The Qwen3-ASR ONNX export carries no licence statement of its own.
- espeak-ng (GPL-3.0) is used by every EN, DE and FR TTS bundle.
- Two old sherpa Piper bundles (`tts-*-piper-*-fp32`) are kept but marked **deprecated / do not ship**: they are
  fine-tuned from lessac, which has a research licence.
- KittenTTS bundles run from `/srv/llm/envs/kitten2` (`runtime.python_bin` in the manifest).

## 7. Open issues for the BU

1. **Legal review:**
   - espeak-ng (GPL-3.0) is a runtime dependency of the EN, DE and FR TTS picks. No small, clean, good DE/FR voice
     without espeak exists today.
   - Fun-ASR-Nano (best ZH ASR): the weights licence is unconfirmed (see ² in §1), so it is not bundled.
   - Licence flags on SenseVoice/Paraformer (FunASR licence), the multilingual FastConformer (NGC terms), KittenTTS 2
     (undisclosed training data) and MeloTTS/Matcha (data provenance).
   - The old sherpa Piper voices are fine-tuned from lessac (research licence). Use the Piper 1.5 retrains.
2. **A human listening test** of the TTS picks, especially DE and FR, where nobody has reviewed the texts or the audio
   as a native speaker.
3. **Real acceptance data:** recordings of BU staff giving commands and dictating in all four languages. Our cmd sets are
   a proxy, and long-zh is not real dictation.
4. **Re-measure with MiniMax M2.x** on the target image: LLM slowdown and memory headroom.
5. **Hotwords** belong to another team. Parakeet and FastConformer have no built-in biasing in sherpa; Whisper and
   Qwen3-ASR take prompts.
