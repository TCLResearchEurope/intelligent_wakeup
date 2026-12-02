# iwsim-speechd — speech integration interface (proposal)

Owner: `architect` · Status: proposal v1 (2026-11-26). Companion to `reports/speech/01-architecture.md`.

`iwsim-speechd` is the component handed to the BU: a C library **`libiwsim_speech`** (C ABI, C++
implementation) plus a thin local server (**`iwsim-speechd`**) exposing the same functions over a
WebSocket. It does speech in/out only; the LLM, tools and memory stay with the caller (today:
`voice_runtime/text_session.py` + Flash-Next). The design mirrors what the prototype already does
(`asr.py`, `stt_voxtral.py`, `tts.py`, `text_session.py`) so the runtime can switch to it 1:1.

## 1. Scope and principles

- **Engines behind one API**: VAD (Silero, TEN), end-of-turn (Smart Turn), ASR (sherpa-onnx offline/online
  models, transcribe.cpp Voxtral, llama.cpp/gufo Qwen3-ASR), TTS (Kokoro, MeloTTS/VITS, CosyVoice,
  Qwen3-TTS). Engine choice, device and quantization are configuration, not API.
- **Streaming everywhere**: audio in by small chunks, events out (partials, finals, VAD); text in by deltas,
  audio out by chunks.
- **Cancellation is first class**: every TTS utterance and ASR stream can be cancelled in O(chunk) time;
  barge-in is one call.
- **Bounded resources**: per-engine thread caps, memory caps checked at load, CPU-first defaults; GPU/NPU
  opt-in. The LLM owns the box.
- **No hidden I/O**: no network, no telemetry; logging and metrics via caller-supplied callbacks.
- **Offline, deterministic packaging**: models referenced by path + SHA-256 in a manifest.

## 2. Concepts

| object | meaning |
|---|---|
| `as_engine` | loaded model set + thread pools, created once from config; thread-safe; shareable by sessions |
| `as_asr_stream` | one microphone stream: VAD + end-of-turn + recognizer state; single producer |
| `as_tts_stream` | one speaking channel: queue of text pieces → audio chunks; supports `cancel` |
| utterance id | `uint64`, monotonically increasing per stream; ties partials/finals/TTS marks together |
| time base | sample index of the input stream (16 kHz) for ASR events, plus `CLOCK_MONOTONIC` ns for latency metrics |

## 3. C API (header sketch, `iwsim_speech.h`)

```c
#define AS_API_VERSION 1
typedef struct as_engine as_engine;
typedef struct as_asr_stream as_asr_stream;
typedef struct as_tts_stream as_tts_stream;

typedef enum { AS_OK = 0, AS_E_INVALID_ARG, AS_E_CONFIG, AS_E_MODEL_LOAD, AS_E_DEVICE_UNAVAILABLE,
               AS_E_OUT_OF_MEMORY, AS_E_BUSY, AS_E_CANCELLED, AS_E_TIMEOUT, AS_E_INTERNAL } as_status;

/* Engine: config is TOML text or a path ("@/etc/iwsim/speech.toml"). */
as_status as_engine_create(const char *config, as_engine **out);
as_status as_engine_info(as_engine *, char *json_buf, size_t cap);   /* engines, devices, mem, versions */
void      as_engine_destroy(as_engine *);
const char *as_last_error(void);                                       /* thread-local message */

/* ---------- ASR ---------- */
typedef enum { AS_EV_SPEECH_START = 1, AS_EV_SPEECH_END, AS_EV_PARTIAL, AS_EV_FINAL,
               AS_EV_TURN_END, AS_EV_BARGE_IN, AS_EV_BACKCHANNEL, AS_EV_ERROR } as_asr_event_type;

typedef struct {
  as_asr_event_type type;
  uint64_t utt_id;
  int64_t  start_sample, end_sample;   /* input-stream sample indices (16 kHz) */
  const char *text;                    /* UTF-8, valid during callback only; NULL for VAD events */
  const char *lang;                    /* "en", "zh", ... if the engine detects it */
  float    confidence;                 /* <0 if unknown */
  float    turn_prob;                  /* AS_EV_TURN_END: end-of-turn model probability */
  int      stable;                     /* PARTIAL: 1 if prefix will not be revised */
  const char *words_json;              /* optional word timings, NULL if unsupported */
} as_asr_event;

typedef void (*as_asr_cb)(const as_asr_event *, void *user);

as_status as_asr_open(as_engine *, const char *overrides_json, as_asr_cb, void *user, as_asr_stream **);
as_status as_asr_push(as_asr_stream *, const float *pcm, size_t n, int sample_rate); /* any SR, mono */
as_status as_asr_push_i16(as_asr_stream *, const int16_t *pcm, size_t n, int sample_rate);
/* Far-end reference for echo cancellation: the audio actually sent to the speaker (TTS output after mixing),
   timestamped with the playback clock. Required for barge-in on a loudspeaker (no-AEC = self-interruption). */
as_status as_asr_push_reference(as_asr_stream *, const float *pcm, size_t n, int sample_rate, int64_t play_time_ns);
as_status as_asr_set_context(as_asr_stream *, const char *hotwords_or_prompt);    /* biasing, optional */
as_status as_asr_flush(as_asr_stream *);   /* force end of utterance now (push-to-talk release) */
as_status as_asr_reset(as_asr_stream *);   /* drop state, keep models */
void      as_asr_close(as_asr_stream *);

/* ---------- TTS ---------- */
typedef struct {
  uint64_t utt_id;          /* caller-chosen id of the text piece */
  const float *pcm; size_t n; int sample_rate;   /* chunk, valid during callback */
  int is_first, is_last;    /* first chunk of utt_id -> TTFA mark; last -> done */
  int64_t text_offset;      /* char offset reached (for captions / truncating history on barge-in) */
} as_tts_chunk;
typedef void (*as_tts_cb)(const as_tts_chunk *, as_status, void *user);

as_status as_tts_open(as_engine *, const char *overrides_json /* voice, speed, lang */,
                      as_tts_cb, void *user, as_tts_stream **);
as_status as_tts_push_text(as_tts_stream *, uint64_t utt_id, const char *utf8_delta); /* LLM deltas */
as_status as_tts_end_text(as_tts_stream *, uint64_t utt_id);  /* no more text for utt_id: flush */
as_status as_tts_say(as_tts_stream *, uint64_t utt_id, const char *full_text); /* = push + end */
as_status as_tts_cancel(as_tts_stream *, uint64_t utt_id /* 0 = all */, int64_t *spoken_text_offset);
void      as_tts_close(as_tts_stream *);

/* ---------- metrics / logging ---------- */
typedef void (*as_metric_cb)(const char *name, double value, const char *labels_json, void *user);
typedef void (*as_log_cb)(int level, const char *msg, void *user);
void as_set_metric_cb(as_engine *, as_metric_cb, void *user);
void as_set_log_cb(as_engine *, as_log_cb, void *user);
```

Notes:
- Text normalization for speech (units, symbols, markdown — today `tts.clean_for_speech`) and sentence /
  clause chunking (today `SentenceChunker`: sentence end, soft break at 30/60 chars, hard break at 160)
  move *inside* `as_tts_push_text`, per language (ZH chunking on `。！？，；`). The caller just forwards
  LLM deltas.
- Fillers ("One moment.", "稍等一下") are pre-synthesized at `as_tts_open` and played by
  `as_tts_say` from cache with ~0 latency.
- `as_tts_cancel` returns how much text was actually spoken so the caller can truncate the assistant turn in
  the LLM history (what the user heard), as duplex systems do.

## 4. Event semantics (ASR)

```
audio ─► [AEC (optional, caller or engine)] ─► VAD ─► SPEECH_START ─► PARTIAL* ─► SPEECH_END ─► FINAL ─► TURN_END?
```

- `SPEECH_START` fires on the VAD onset (with the configured pre-roll kept, today 0.4 s). It is *not* the barge-in
  signal any more: end-to-end tests showed raw VAD onset cancels answers on backchannels ("mm-hmm") and echo.
- `BARGE_IN` fires while TTS is playing once the interruption is *confirmed*: speech longer than
  `bargein.min_speech_ms` (default 300) **and** (first recognized word, or backchannel classifier says "not a
  backchannel"). The caller then calls `as_tts_cancel(…, 0)` and abandons the in-flight LLM generation.
  `BACKCHANNEL` fires instead for short non-lexical acknowledgements; the caller keeps speaking and does not create a
  user turn. The previous behaviour (cancel on onset) is `bargein.mode = "onset"`.
- `PARTIAL` only from engines that can produce them (streaming Zipformer/Paraformer, Voxtral); offline
  engines (Parakeet, SenseVoice) may emit periodic re-decodes if `asr.partial_interval_ms > 0`.
- `SPEECH_END` = VAD hangover elapsed (`vad.min_silence_ms`). `FINAL` follows with the utterance text.
- `TURN_END` = end-of-turn model (Smart Turn) says the user has finished, or `turn.max_silence_ms` elapsed, or the
  utterance hit `turn.max_turn_ms` (babble guard: e2e tests saw VAD merge 20 s of bystanders' speech into one turn).
  Callers that want lowest latency start the LLM on `TURN_END` and may *speculatively* start on `FINAL`
  (cancel if speech resumes). Without a turn model, `TURN_END` immediately follows `FINAL`.
- Ordering guarantee per stream: events delivered in order on one callback thread; `utt_id`s never reused.

### 4a. LLM pre-warm hook

`libiwsim_speech` does not call the LLM, but it tells the caller when to warm it. The caller registers
`as_set_prewarm_cb(engine, cb, user)`. The callback fires (a) on `as_asr_open` (session open), and (b) on `SPEECH_START`
when no turn is in progress. The caller then sends the LLM a `max_tokens` 0/1 request with the exact prefix of the next
turn (system prompt + tools + memories + history), so prefill overlaps the user's speech and the real request hits the
prompt cache. Rules: skip when the LLM is busy (gufo serves one request at a time); cancel the pre-warm as soon as
`TURN_END` arrives or a tool call needs the LLM. Expose `prewarm.enabled` and `prewarm.min_interval_ms` (default 5000)
in config. Metric: `llm.prewarm_hit` (caller-reported).

```c
typedef enum { AS_PREWARM_SESSION_OPEN = 1, AS_PREWARM_SPEECH_START } as_prewarm_reason;
typedef void (*as_prewarm_cb)(as_prewarm_reason, uint64_t utt_id, void *user);
void as_set_prewarm_cb(as_engine *, as_prewarm_cb, void *user);
```

## 5. Configuration (`speech.toml`)

```toml
[engine]
threads_total = 8            # hard cap across all CPU pools (LLM keeps the rest)
memory_cap_mb = 2048         # load fails with AS_E_OUT_OF_MEMORY if the manifest sum exceeds it
gpu_allowed = false          # GPU engines refuse to load unless true
npu_allowed = false
log_level = "info"

[vad]
engine = "silero"            # silero | ten
threshold = 0.6
min_silence_ms = 250         # lowered from 600 once [turn] is enabled
pre_roll_ms = 400

[turn]
engine = "smart-turn-v3"     # "" = disabled
threshold = 0.5
max_silence_ms = 1200
max_turn_ms = 15000

[aec]
engine = "webrtc-aec3"       # webrtc-aec3 | none (device HAL does it); needs as_asr_push_reference
tail_ms = 250

[bargein]
mode = "confirmed"           # confirmed | onset | off
min_speech_ms = 300
backchannel_filter = true

[gate]                       # optional: who may start a turn
wake_word = ""               # e.g. a keyword-spotting model; "" = always listening
speaker_verify = false       # enrolled-speaker gating against bystander speech

[asr]
engine = "sherpa-offline"    # sherpa-offline | sherpa-online | voxtral | qwen3-asr
model = { en = "/opt/iwsim/models/parakeet-tdt-0.6b-v2", zh = "/opt/iwsim/models/qwen3-asr-0.6b-int8" }  # manifest dirs: files + sha256 + license
device = "cpu"               # cpu | gpu | npu
quant = "int8"
threads = 4
language = "auto"            # auto | en | zh | ...
partial_interval_ms = 0

[tts]
engine = "kokoro"            # kokoro | vits | cosyvoice | qwen3-tts
model = "/opt/iwsim/models/kokoro-v1.0"
device = "cpu"
threads = 4
voice = { en = "af_heart", zh = "kokoro-v1.1-zh:zf_001" }   # per-language model:voice
speed = 1.0
first_chunk_chars = 30
fillers = ["One moment.", "稍等一下。"]
```

Per-stream overrides (`overrides_json`) may change language, voice, speed, hotwords, partial interval; not
model or device.

## 6. Threading model

- Each engine owns its worker pool(s) sized by config; the sum is capped by `engine.threads_total`.
  Pools pin to a configurable CPU set (default: the last N cores) to keep LLM host threads undisturbed.
- `as_asr_push` is non-blocking: copies into a ring buffer (default 30 s); VAD runs on the caller thread
  (cheap, 512-sample windows), recognition on the ASR pool. If the ring overflows → `AS_E_BUSY` and an
  `ERROR` event (`asr_overrun`) — the caller must not block audio capture.
- Callbacks run on one dedicated callback thread per stream; they must not call `as_*_close` on their own
  stream (use a flag). Re-entrant `as_tts_cancel` from an ASR callback is allowed (barge-in path).
- GPU engines serialize device work through one queue; NPU engines likewise. GPU work should honour the
  same `HSA_CU_MASK` partition policy as today's omni/Voxtral processes when enabled.

## 7. Error model

- All calls return `as_status`; details via thread-local `as_last_error()` and the log callback.
- Load-time errors (`AS_E_CONFIG`, `AS_E_MODEL_LOAD`, checksum mismatch, `AS_E_DEVICE_UNAVAILABLE`,
  `AS_E_OUT_OF_MEMORY`) are fatal for that engine; `as_engine_create` may succeed in **degraded** mode if
  `engine.fallback_device = "cpu"` is set (reported in `as_engine_info`). No silent device fallback otherwise
  (lesson from the ggml IGPU bug: a GPU model silently ran on CPU at 30× the cost).
- Runtime errors are events (`AS_EV_ERROR`, TTS callback with status) and never abort the process; a stream
  whose engine fails is closed by the caller and re-opened.
- Watchdog: per-call deadline (`asr.decode_timeout_ms`, `tts.chunk_timeout_ms`) → `AS_E_TIMEOUT`.

## 8. Metrics hooks (names match the team's measurement definitions, TEAM.md §8)

| metric | unit | when |
|---|---|---|
| `asr.first_partial_latency_ms` | ms | speech start → first partial |
| `asr.final_latency_ms` | ms | `SPEECH_END` sample time → `FINAL` emitted |
| `asr.turn_latency_ms` | ms | VAD end of speech → `TURN_END` |
| `asr.rtf` | ratio | per utterance compute / audio |
| `tts.ttfa_ms` | ms | first text of utt_id pushed → first chunk emitted |
| `tts.rtf` | ratio | per utterance |
| `tts.cancel_latency_ms` | ms | `as_tts_cancel` → last chunk emitted |
| `engine.rss_mb`, `engine.gtt_mb`, `engine.npu_bo_mb` | MB | 1 Hz sampler (optional) |
| `asr.overruns`, `tts.underruns` | count | on occurrence |

Labels: engine, model, device, quant, threads, lang. The prototype's per-turn latency log
(`scripts/latency_report.py`) maps onto these.

## 9. Local server (`iwsim-speechd`)

One process hosting one `as_engine`; WebSocket on `127.0.0.1` (or a Unix socket) so Python/JS callers and
other boxes' processes share the loaded models.

- `GET /v1/info` → `as_engine_info` JSON; `GET /metrics` → Prometheus text.
- `WS /v1/asr` — client sends `{"type":"start","sample_rate":16000,"format":"pcm_s16le","lang":"auto"}` then
  binary audio frames (20–100 ms); server sends JSON events
  `{"type":"speech_start"|"partial"|"final"|"speech_end"|"turn_end"|"error", "utt_id", "start_ms", "end_ms",
  "text", "lang", "stable"}`. Client may send `{"type":"flush"}`, `{"type":"reset"}`.
- `WS /v1/tts` — client sends `{"type":"text","utt_id":7,"delta":"..."}`, `{"type":"end","utt_id":7}`,
  `{"type":"cancel","utt_id":0}`; server sends binary PCM frames (s16le 24 kHz, 8-byte header: utt_id) plus
  JSON `{"type":"first_audio"|"done"|"cancelled","utt_id","spoken_chars"}`.
- Optional compatibility routes: OpenAI-style `/v1/audio/transcriptions` and `/v1/audio/speech` (as gufo
  serves) for batch use.
- Concurrency: N sessions per engine (config `server.max_sessions`, default 1 like the prototype's single
  voice session lock); extra connections get `busy`.

## 10. Mapping from the prototype

| prototype | iwsim-speechd |
|---|---|
| `StreamingAsr.feed_vad` / `feed` (Silero + Parakeet) | `as_asr_push` + `SPEECH_START` / `FINAL` events |
| `VoxtralStt` committed/tentative text | `PARTIAL` (`stable` prefix = committed) / `FINAL` |
| `text_session` `user_speech_started` → cancel speaker + `audio_flush` | `SPEECH_START` → `as_tts_cancel(0)` |
| `SentenceChunker` + `clean_for_speech` + `KokoroTts.synth` | `as_tts_push_text` / `as_tts_end_text` |
| tool filler cache | `tts.fillers` + `as_tts_say` |
| `AsrConfig.threads`, `VoxtralConfig.hsa_cu_mask` | `[asr] threads`, device policy |

The duplex front-end (MiniCPM-o) is **not** part of `libiwsim_speech`: it is an LLM-class model served by
llama-omni-server; if the BU wants the hybrid mode, `iwsim-speechd` still supplies its CPU ASR side channel.

## 10a. Process hygiene (packaging)

`iwsim-speechd` closes all inherited file descriptors except stdio at start, opens every fd with `O_CLOEXEC`, and
never holds advisory locks across a fork (lesson: `reports/speech/topics/lock-fd-incident.md`). One systemd unit per
box; NPU prerequisites (fclk pin, pmode, runtime PM — `scripts/speech/npu_prep.sh hold`) run in an `ExecStartPre`
before any NPU engine loads. Autoregressive engines (Whisper, Qwen3-ASR, Qwen3-TTS) get a repetition guard and an
output-length cap proportional to input length (`reports/speech/topics/whisper-npu-loops.md`).

## 11. Open items

- AEC: measured as mandatory (loudspeaker without AEC self-interrupts; −42 dB residual echo works). Decide with the BU
  whether the device HAL provides it or `libiwsim_speech` ships WebRTC AEC3 (API already takes the far-end reference).
- Per-language ASR routing: EN → Parakeet, ZH → Qwen3-ASR-0.6B, selected by device locale or by a fast LID pass;
  `[asr] model` becomes a per-language table.
- Text normalization (dates, units, currency, EN/ZH code-switch) inside TTS: measured CER 24–41 % on the TN set without it.
- Language switching per turn (auto LID from ASR → TTS voice) policy.
- Final engine set and defaults follow `reports/speech/01-architecture.md` once measurements land.
