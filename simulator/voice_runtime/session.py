"""One voice session: mic audio -> (duplex model, ASR); ASR -> router; router -> injection."""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import numpy as np

from .asr import StreamingAsr
from .config import NO_TOOL_NUDGE, Config
from .memory import MemoryService
from .store import SessionStore
from .omni import OmniDuplex
from .router import Router
from .tools import ToolRegistry

log = logging.getLogger(__name__)

SR = 16000
EventSink = Callable[[dict[str, Any]], Awaitable[None] | None]
AudioSink = Callable[[np.ndarray], Awaitable[None] | None]


async def _call(cb, arg) -> None:
    res = cb(arg)
    if asyncio.iscoroutine(res):
        await res


class VoiceSession:
    def __init__(self, cfg: Config, registry: ToolRegistry, llm: httpx.AsyncClient,
                 asr: StreamingAsr, on_event: EventSink, on_audio: AudioSink,
                 store: SessionStore | None = None, session_id: str = "",
                 memory: MemoryService | None = None):
        self.cfg = cfg
        self.store, self.session_id, self.memory = store, session_id, memory
        self._turn_user = ""            # current user turn (persisted reply = text until the next)
        self._turn_reply = ""
        self.on_event = on_event
        self.on_audio = on_audio
        self.asr = asr
        self.t0 = time.perf_counter()
        self.omni = OmniDuplex(cfg.omni, self._on_omni)
        self.router = Router(cfg, llm, registry, self.omni.inject, self._emit_nowait, memory=memory)
        if store and session_id:        # resumed session: the router sees the earlier transcript
            for m in store.history(session_id):
                self.router.history.append(("User" if m["role"] == "user" else "Assistant", m["content"]))
        self._buf = np.zeros(0, np.float32)
        self._frame: bytes | None = None
        self._reply: dict[str, str] = {}
        self._send_lock = asyncio.Lock()
        self._last_spoke = 0.0          # perf_counter of the last assistant text delta
        self._last_utterance = 0.0      # perf_counter of the last finished user utterance

    # ------------------------------------------------------------ events
    def _stamp(self, ev: dict[str, Any]) -> dict[str, Any]:
        ev.setdefault("t", round(time.perf_counter() - self.t0, 2))
        return ev

    def _emit_nowait(self, ev: dict[str, Any]) -> None:
        if ev.get("type") == "tool_result" and self.store:
            self.store.add(self.session_id, "tool", ev.get("result", ""),
                           **{k: ev[k] for k in ("name", "args", "result", "ok", "ms") if k in ev})
        if ev.get("type") == "router_decision" and not ev.get("tool_calls"):
            asyncio.ensure_future(self._nudge_if_silent(self._last_utterance))
        res = self.on_event(self._stamp(ev))
        if asyncio.iscoroutine(res):
            asyncio.ensure_future(res)

    async def _emit(self, ev: dict[str, Any]) -> None:
        await _call(self.on_event, self._stamp(ev))

    async def _nudge_if_silent(self, utterance_at: float, grace_s: float = 1.5) -> None:
        # Give the front-end a natural chance to answer first: wait until grace_s after the
        # end of the utterance (at least 0.3 s after the router's decision).
        await asyncio.sleep(max(0.3, utterance_at + grace_s - time.perf_counter()))
        if self._last_utterance != utterance_at:     # a newer utterance is being routed
            return
        if self._last_spoke < utterance_at:          # nothing said since the user finished
            self.omni.inject(NO_TOOL_NUDGE)
            await self._emit({"type": "nudge", "reason": "no tool, front-end silent"})

    async def _on_omni(self, kind: str, data: dict[str, Any]) -> None:
        if kind == "audio":
            await _call(self.on_audio, data["pcm"])
        elif kind == "text":
            rid = data["response_id"]
            self._reply[rid] = self._reply.get(rid, "") + data["text"]
            self._last_spoke = time.perf_counter()
            await self._emit({"type": "assistant_delta", "text": data["text"]})
        elif kind in ("done", "listen"):
            # A spoken reply spans several 1 s steps (one response_id each); flush the text we
            # have into the router transcript whenever a step ends.
            text = "".join(self._reply.values())
            self._reply.clear()
            if text.strip():
                self.router.add_assistant(text)
                self._turn_reply += text
                await self._emit({"type": "assistant_text", "text": text})
        elif kind == "injected":
            await self._emit({"type": "injected", "step": data["step"], "text": data["text"]})
        elif kind == "closed":
            await self._emit({"type": "omni_closed", "detail": str(data)[:300]})

    # ------------------------------------------------------------ io
    def _begin_user_turn(self, text: str, typed: bool = False) -> None:
        """Persist the previous turn (user + what was said until now), start a new one."""
        self._end_turn()
        self._turn_user, self._turn_reply = text, ""
        if self.store:
            self.store.add(self.session_id, "user", text, typed=typed)
        if self.memory:
            self.memory.touch()

    def _end_turn(self) -> None:
        reply = self._turn_reply.strip()
        if self.store and reply:
            self.store.add(self.session_id, "assistant", reply)
        if self.memory and self._turn_user:
            # queue for the idle writer; duplex turns have no clear end, so no busy marking
            self.memory.turn_finished(self._turn_user, reply)
        self._turn_reply = ""

    async def _duplex_prompt(self) -> str:
        """System prompt + recalled memories + (on resume) the last turns, spliced before the
        closing <|im_end|> of the duplex system turn."""
        extra = []
        if self.memory:
            mems = [m["memory"] for m in (await self.memory.all())[: self.cfg.memory.duplex_prompt_k]]
            if mems:
                extra.append("What you remember about the user from earlier conversations:\n"
                             + "\n".join(f"- {m}" for m in mems))
        if self.store and self.session_id:
            hist = self.store.history(self.session_id, max_turns=4)
            if hist:
                extra.append("Earlier in this conversation:\n" + "\n".join(
                    f"{'User' if m['role'] == 'user' else 'You'}: {m['content'][:300]}" for m in hist))
        base = self.cfg.omni.system_prompt
        if not extra:
            return base
        tail = "<|im_end|>\n"
        body = base[: -len(tail)] if base.endswith(tail) else base
        return body + "\n\n" + "\n\n".join(extra) + tail

    async def start(self) -> None:
        self.omni.cfg = dataclasses.replace(self.cfg.omni, system_prompt=await self._duplex_prompt())
        await self.omni.connect()
        await self._emit({"type": "ready", "session_id": self.omni.session_id})

    def set_frame(self, jpeg: bytes | None) -> None:
        """Latest camera frame; sent with the next audio chunk (at most one per second)."""
        self._frame = jpeg

    async def push_audio(self, pcm16k: np.ndarray) -> None:
        """Feed mic audio (16 kHz mono float32, any length) at real-time pace."""
        self._buf = np.concatenate([self._buf, pcm16k.astype(np.float32)])
        started, utterances = await self.asr.feed(pcm16k)
        if started:
            await self._emit({"type": "user_speech_started"})
            if self.memory:
                self.memory.touch()
        for u in utterances:
            self._last_utterance = time.perf_counter()
            self._begin_user_turn(u)
            await self._emit({"type": "user_text", "text": u})
            self.router.on_user_utterance(u)
        async with self._send_lock:
            while len(self._buf) >= SR:
                chunk, self._buf = self._buf[:SR], self._buf[SR:]
                frame, self._frame = self._frame, None
                await self.omni.send_chunk(chunk, frame)

    async def submit_text(self, text: str) -> None:
        """Typed input: a ChatML user turn injected with the next 1 s chunk (tested: MiniCPM-o
        answers in that same step), plus the usual routing for tools."""
        text = text.strip()
        if not text:
            return
        self._last_utterance = time.perf_counter()
        self._begin_user_turn(text, typed=True)
        await self._emit({"type": "user_text", "text": text, "typed": True})
        self.omni.inject(f"<|im_start|>user\n{text}<|im_end|>\n")
        self.router.on_user_utterance(text)

    async def close(self) -> None:
        self._end_turn()
        await self.omni.close()
