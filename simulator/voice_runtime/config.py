"""Runtime configuration (defaults + optional TOML override, see config.example.toml)."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

# Duplex system prompt tail. llama-omni-server splices a system_prompt starting with "<|"
# verbatim after the voice-reference audio. Tested: without the "defer live facts" rule the
# model invents answers before tool results arrive; with it, it says "let me check" and then
# speaks the injected [Tool result] unprompted.
DEFAULT_SYSTEM_PROMPT = (
    "<|audio_end|>\n"
    "You are a friendly voice assistant. Answer small talk and common general knowledge yourself, "
    "right away. A helper with live tools (weather, time, search, calendar, video generation, an "
    "expert model) works for you in the background. You cannot know live facts yourself: for "
    "live information (weather, time, news), for actions, and for hard questions (math, code, "
    "precise facts and numbers), briefly say you will check or that you are on it, then wait. "
    "Tool results appear as [Tool result] messages; when one arrives, tell the user the answer "
    "naturally in one or two short sentences. Always answer in the user's language."
    "<|im_end|>\n"
)

# Injected when the router decided no tool is needed but the front-end is still silent
# (it may be waiting for a tool result that will never come).
NO_TOOL_NUDGE = (
    "<|im_start|>system\n[Note] No tool is needed for this; answer the user yourself now."
    "<|im_end|>\n"
)


@dataclass
class OmniConfig:
    url: str = "ws://127.0.0.1:9060/backend"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    use_tts: bool = True
    # Without a sliding window the session ends when n_ctx (8192) fills: ~10 min audio-only,
    # under 2 min with a camera frame every second.
    sliding_window_mode: str = "basic"
    sliding_window_high_water: int = 6000
    sliding_window_low_water: int = 4500
    # Duplex TTS audio tokens per 1 s step (~25 = 1 s of speech). Upstream caps every chunk at
    # 26, which drops words whenever a step's text needs more than ~1 s of speech: measured
    # word recall (ASR of the speech vs the model's text) 0.60 at 26/26, 0.91 at 40/200, with
    # duplex steps still p90 ~0.6 s.
    tts_max_tokens_per_chunk: int = 40
    tts_final_max_tokens: int = 200
    # >1 biases the duplex model toward <|listen|> (logit += (scale-1)*2): less eager to jump in.
    listen_prob_scale: float = 1.25


@dataclass
class AsrConfig:
    model_dir: str = "/srv/llm/models/asr/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
    vad_model: str = "/srv/llm/models/asr/silero_vad.onnx"
    load_recognizer: bool = True       # false = VAD only (duplex/text modes then cannot transcribe)
    threads: int = 8
    vad_threshold: float = 0.6    # Silero speech probability; higher = ignores more noise
    min_silence_s: float = 0.6    # end-of-utterance silence; lower = faster routing, more splits
    min_speech_s: float = 0.4     # shorter blips are ignored


@dataclass
class VoxtralConfig:
    """Voxtral Mini 4B Realtime (streaming STT) via transcribe.cpp; used by the text mode."""
    enabled: bool = True
    model: str = "/srv/llm/models/voxtral/Voxtral-Mini-4B-Realtime-2602-Q4_K_M.gguf"  # WER-neutral per card; Q8_0 = +1.9 GB GTT
    library: str = "third_party/transcribe.cpp/build-hip/src/libtranscribe.so"
    gufo_dir: str = "~/projects/gufo"      # nix toolchain the library was built with
    hsa_cu_mask: str = ""                  # e.g. "0:24-39" to share CUs like the voice model
    # Decode every N ms of new audio. Library default 1000 ms; measured end-of-speech ->
    # full transcript: 1000 ms +1.51 s, 320 +0.94 s, 160 +0.69 s, 80 +0.56 s (GPU 32%->42%).
    min_decode_interval_ms: int = 80
    delay_tokens: int = 6                  # x 80 ms = transcription delay (Mistral recommends 480 ms)


@dataclass
class TextModeConfig:
    system_prompt: str = (
        "You are a helpful assistant in a live voice chat. The user's words come from speech "
        "recognition and may contain errors. Answer briefly and directly, in the user's language. "
        "You have tools for live information (weather, time, ...). Whenever an answer needs live "
        "or current data, CALL the tool right away instead of saying you will check; never guess "
        "or invent such data.")
    max_tokens: int = 600
    temperature: float = 0.3
    # appended in cascade mode (replies are read aloud by the TTS)
    spoken_suffix: str = (
        " Your replies are spoken aloud by a text-to-speech voice: answer in one to three short, "
        "natural sentences, with no lists, headings, markdown, emoji or URLs.")
    use_tools: bool = True                 # same tools/MCP as the router; results fed back


@dataclass
class TtsConfig:
    """Kokoro-82M on CPU (kokoro-onnx), used by the cascade mode."""
    enabled: bool = True
    model: str = "/srv/llm/models/tts/kokoro-onnx/kokoro-v1.0.onnx"
    voices: str = "/srv/llm/models/tts/kokoro-onnx/voices-v1.0.bin"
    voice: str = "af_heart"
    lang: str = "en-us"
    speed: float = 1.0
    # Spoken (pre-synthesized, so instantly) when the LLM starts a tool call before saying
    # anything: covers the tool + second LLM round. Empty string disables.
    tool_filler: str = "One moment."
    # Chinese: pieces containing CJK are spoken with this voice (misaki ZH G2P); the filler
    # is chosen by the language of the user's utterance.
    voice_zh: str = "zf_xiaoxiao"
    threads: int = 4               # ONNX Runtime intra-op threads (0 = all cores)
    tool_filler_zh: str = "请稍等。"


@dataclass
class MemoryConfig:
    """Long-term memory (Mem0 + fastembed CPU embeddings + embedded Qdrant)."""
    enabled: bool = True
    dir: str = "data/memory"
    user_id: str = "default"
    embed_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embed_dims: int = 384
    # With few memories, put all of them in every prompt (a few hundred tokens): vector search
    # with a small embedder misses short facts (measured: "where I live" did not reach the
    # "lives in Krakow" fact). Above inline_max, fall back to search.
    inline_max: int = 30
    top_k: int = 8                 # memories recalled per turn once search is used
    min_score: float = 0.0
    idle_s: float = 15.0           # write queued turns after this much quiet
    duplex_prompt_k: int = 15      # memories put into MiniCPM-o's system prompt at session start


@dataclass
class LlmConfig:
    base_url: str = "http://127.0.0.1:8080/v1"
    model: str = "qwen3.8-flash-next"
    api_key: str = ""
    timeout_s: float = 120.0


@dataclass
class McpServerConfig:
    name: str = ""
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)


@dataclass
class ToolsConfig:
    weather: bool = True           # open-meteo.com (public API, sends only the city name)
    expert: bool = True            # ask_expert -> router LLM, longer reasoning
    video_url: str = ""            # gufo `serve video` base URL, e.g. http://127.0.0.1:8090/v1
    history_turns: int = 12        # transcript turns the router sees


@dataclass
class PttConfig:
    """Push-to-talk mode: per-language ASR/TTS bundles (deliverables/speech-models) that are started on each
    press and exit after the turn. Values are bundle directory names under bundles_dir."""
    bundles_dir: str = "deliverables/speech-models"
    threads: int = 4
    asr: dict = field(default_factory=lambda: {
        "en": "asr-multi-parakeet-tdt-0.6b-v3-int8", "de": "asr-multi-parakeet-tdt-0.6b-v3-int8",
        "fr": "asr-multi-parakeet-tdt-0.6b-v3-int8", "zh": "asr-multi-qwen3-asr-0.6b-int8"})
    tts: dict = field(default_factory=lambda: {
        "en": "tts-en-kokoro-82m-v1.0-int8", "de": "tts-de-kittentts2-nano",
        "fr": "tts-fr-kittentts2-mini", "zh": "tts-zh-kokoro-82m-v1.1-zh-fp32"})


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    db: str = "data/iwsim.db"     # sessions + transcripts


@dataclass
class Config:
    omni: OmniConfig = field(default_factory=OmniConfig)
    asr: AsrConfig = field(default_factory=AsrConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    voxtral: VoxtralConfig = field(default_factory=VoxtralConfig)
    text_mode: TextModeConfig = field(default_factory=TextModeConfig)
    tts: TtsConfig = field(default_factory=TtsConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    ptt: PttConfig = field(default_factory=PttConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    mcp_servers: list[McpServerConfig] = field(default_factory=list)


def _apply(obj, data: dict) -> None:
    known = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        if key not in known:
            raise ValueError(f"unknown config key {type(obj).__name__}.{key}")
        cur = getattr(obj, key)
        if is_dataclass(cur) and isinstance(value, dict):
            _apply(cur, value)
        else:
            setattr(obj, key, value)


def load_config(path: str | Path | None) -> Config:
    cfg = Config()
    if path:
        data = tomllib.loads(Path(path).read_text())
        servers = data.pop("mcp_servers", [])
        _apply(cfg, data)
        cfg.mcp_servers = [McpServerConfig(**s) for s in servers]
    return cfg
