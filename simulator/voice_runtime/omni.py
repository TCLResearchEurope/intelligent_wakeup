"""Client for llama-omni-server's full-duplex /backend WebSocket (MiniCPM-o 4.5).

Protocol (tools/server/protocol.cpp): session.init -> session.created, then one
input.append per second of 16 kHz audio (base64 float32 PCM, optional JPEG frame, optional
`text` = our patch: prefilled verbatim before that unit). Events: response.output.delta with
kind text|audio(base64 float32 PCM, 24 kHz)|listen, response.done, session.closed, error.

Quirk: the first `force_listen_count` (3) steps emit no events at all, so never wait for a
step's reply before sending the next chunk -- pace from the audio source instead.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np
import websockets

from .config import OmniConfig

log = logging.getLogger(__name__)
OUT_SR = 24000
FORCE_LISTEN_STEPS = 3      # llama-omni-server's force_listen_count default

EventCb = Callable[[str, dict[str, Any]], Awaitable[None] | None]


class OmniDuplex:
    def __init__(self, cfg: OmniConfig, on_event: EventCb):
        self.cfg = cfg
        self.on_event = on_event
        self._ws: websockets.ClientConnection | None = None
        self._reader: asyncio.Task | None = None
        self._pending_text: list[str] = []
        self.session_id = ""
        self.steps_sent = 0

    async def connect(self) -> None:
        # ping_interval=None: the server's handler thread does not answer pings while busy.
        self._ws = await websockets.connect(self.cfg.url, max_size=64 << 20, ping_interval=None)
        payload: dict[str, Any] = {
            "mode": "full_duplex",
            "use_tts": self.cfg.use_tts,
            "config": {
                "sliding_window_mode": self.cfg.sliding_window_mode,
                "sliding_window_high_water": self.cfg.sliding_window_high_water,
                "sliding_window_low_water": self.cfg.sliding_window_low_water,
                "tts_max_tokens_per_chunk": self.cfg.tts_max_tokens_per_chunk,
                "tts_final_max_tokens": self.cfg.tts_final_max_tokens,
                "listen_prob_scale": self.cfg.listen_prob_scale,
            },
        }
        if self.cfg.system_prompt:
            payload["system_prompt"] = self.cfg.system_prompt
        await self._ws.send(json.dumps({"type": "session.init", "payload": payload}))
        ev = json.loads(await self._ws.recv())
        if ev.get("type") != "session.created":
            raise RuntimeError(f"omni session.init failed: {ev}")
        self.session_id = ev.get("session_id", "")
        self._reader = asyncio.create_task(self._read_loop())
        log.info("omni session %s created", self.session_id)

    def inject(self, text: str) -> None:
        """Queue text to be prefilled with the next audio chunk (ChatML special tokens OK)."""
        self._pending_text.append(text)

    async def send_chunk(self, pcm16k: np.ndarray, jpeg: bytes | None = None) -> None:
        assert self._ws is not None
        inp: dict[str, Any] = {
            "audio_base64": base64.b64encode(pcm16k.astype("<f4").tobytes()).decode()
        }
        if jpeg:
            inp["video_frames"] = [base64.b64encode(jpeg).decode()]
        # The server forces the first FORCE_LISTEN_STEPS steps to <|listen|>; text injected
        # there is never answered, so hold it until the model can actually respond.
        if self._pending_text and self.steps_sent >= FORCE_LISTEN_STEPS:
            inp["text"] = "".join(self._pending_text)
            self._pending_text.clear()
            await self._emit("injected", {"text": inp["text"], "step": self.steps_sent + 1})
        await self._ws.send(json.dumps({"type": "input.append", "input": inp}))
        self.steps_sent += 1

    async def close(self) -> None:
        if self._reader:
            self._reader.cancel()
        if self._ws:
            await self._ws.close()

    async def _emit(self, kind: str, data: dict[str, Any]) -> None:
        res = self.on_event(kind, data)
        if asyncio.iscoroutine(res):
            await res

    async def _read_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                ev = json.loads(raw)
                typ = ev.get("type")
                rid = ev.get("response_id", "")
                if typ == "response.output.delta":
                    kind = ev.get("kind")
                    if kind == "text":
                        await self._emit("text", {"text": ev.get("text", ""), "response_id": rid})
                    elif kind == "audio":
                        pcm = np.frombuffer(base64.b64decode(ev.get("audio", "")), dtype="<f4")
                        await self._emit("audio", {"pcm": pcm, "response_id": rid})
                    elif kind == "listen":
                        await self._emit("listen", {"response_id": rid})
                elif typ == "response.done":
                    await self._emit("done", {"text": ev.get("text", ev.get("full_text", "")),
                                              "response_id": rid})
                elif typ in ("error", "session.closed"):
                    await self._emit("closed", ev)
                    return
        except websockets.ConnectionClosed as e:
            await self._emit("closed", {"reason": str(e)})
