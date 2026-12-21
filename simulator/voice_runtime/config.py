"""
This code was developed by TCL Research Europe.

Runtime configuration (defaults + optional TOML override, see config.example.toml)."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path


@dataclass
class ChatConfig:
    """The reply path: system prompt, sampling, tools (push-to-talk and typed chat)."""

    system_prompt: str = (
        "You are a helpful assistant in a live voice chat. The user's words come from speech "
        "recognition and may contain errors. Answer briefly and directly. "
        "You have tools for live information (weather, time, ...). Whenever an answer needs live "
        "or current data, CALL the tool right away instead of saying you will check; never guess "
        "or invent such data."
    )
    max_tokens: int = 600
    temperature: float = 0.3
    # appended for spoken replies (read aloud by the TTS)
    spoken_suffix: str = (
        " Your replies are spoken aloud by a text-to-speech voice: answer in one to three short, "
        "natural sentences, with no lists, headings, markdown, emoji or URLs."
    )
    use_tools: bool = True  # built-in tools + MCP; results fed back into the same turn
    # Spoken (by the TTS bundle) when the LLM starts a tool call before saying anything.
    # "" disables.
    tool_filler: str = "One moment."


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
    top_k: int = 8  # memories recalled per turn once search is used
    min_score: float = 0.0
    idle_s: float = 15.0  # write queued turns after this much quiet


@dataclass
class LlmConfig:
    """OpenAI-compatible endpoint (k8s: llama.cpp server, Service iwsim-llm)."""

    base_url: str = "http://127.0.0.1:8080/v1"
    model: str = "gemma-4-26b-a4b-it"
    label: str = "Gemma 4 26B-A4B"  # shown in the UI
    api_key: str = ""
    timeout_s: float = 120.0


@dataclass
class McpServerConfig:
    """One MCP server started over stdio; its tools are added to the tool registry.

    Attributes:
        name: Server name, used as the prefix of its tool names (`name__tool`).
        command: Executable that starts the server.
        args: Command-line arguments passed to `command`.
        env: Extra environment variables for the server process.
    """

    name: str = ""
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)


@dataclass
class ToolsConfig:
    """Built-in tools offered to the LLM.

    Attributes:
        weather: Enable the weather tool (open-meteo.com).
        expert: Enable the ask_expert tool, which sends the question to the LLM again.
    """

    weather: bool = True  # open-meteo.com (public API, sends only the city name)
    # ask_expert sends the question to the same LLM again: only useful with a bigger expert model
    # behind base_url
    expert: bool = False


@dataclass
class PttConfig:
    """Push-to-talk: the speech bundles (deliverables/speech-models) start on the first press and
    stay loaded between spoken turns. English only: Parakeet-TDT 0.6B v3 for ASR, Kokoro-82M for
    TTS.
    """

    bundles_dir: str = "deliverables/speech-models"
    threads: int = 4
    asr: str = "asr-multi-parakeet-tdt-0.6b-v3-int8"
    tts: str = "tts-en-kokoro-82m-v1.0-int8"


@dataclass
class ServerConfig:
    """Web server and session database.

    Attributes:
        host: Address the server binds to.
        port: Port the server listens on.
        db: Path of the SQLite database holding sessions and transcripts.
    """

    host: str = "127.0.0.1"
    port: int = 8765
    db: str = "data/iwsim.db"  # sessions + transcripts


@dataclass
class Config:
    """Full runtime configuration, one section per component.

    Attributes:
        chat: Reply path settings (prompt, sampling, tools).
        llm: OpenAI-compatible LLM endpoint.
        tools: Built-in tool switches.
        memory: Long-term memory settings.
        ptt: Push-to-talk speech bundles.
        server: Web server and session database.
        mcp_servers: MCP servers whose tools are offered to the LLM.
    """

    chat: ChatConfig = field(default_factory=ChatConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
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
    """Build the configuration from defaults, overridden by an optional TOML file.

    Args:
        path: TOML file to read; None or empty uses the defaults only.

    Returns:
        The resulting configuration.

    Raises:
        ValueError: If the file contains an unknown config key.
    """
    cfg = Config()
    if path:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        servers = data.pop("mcp_servers", [])
        _apply(cfg, data)
        cfg.mcp_servers = [McpServerConfig(**s) for s in servers]
    return cfg
