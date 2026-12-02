"""Client for the Voxtral Realtime STT worker process (see stt_worker.py)."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import struct
from pathlib import Path

import numpy as np

from .config import VoxtralConfig

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent


class VoxtralStt:
    """One long-lived worker; one continuous stream per voice session (reset() between)."""

    def __init__(self, cfg: VoxtralConfig):
        self.cfg = cfg
        self.proc: asyncio.subprocess.Process | None = None
        self.committed = ""
        self.tentative = ""
        self.fed_ms = 0            # audio the worker has processed (decoded up to ~fed - delay)
        self.ready_info: dict = {}
        self._reader: asyncio.Task | None = None
        self._ready = asyncio.Event()
        self._changed = asyncio.Event()
        self._write_lock = asyncio.Lock()
        self._final: asyncio.Future | None = None
        self.on_text = None        # optional callback(event) for every transcript update (benchmarks)

    async def start(self) -> None:
        env = dict(os.environ,
                   TRANSCRIBE_LIBRARY=str(ROOT / self.cfg.library),
                   PYTHONPATH=str(ROOT / "third_party/transcribe.cpp/bindings/python/src"),
                   PYTHONUNBUFFERED="1")
        if self.cfg.hsa_cu_mask:
            env["HSA_CU_MASK"] = self.cfg.hsa_cu_mask
        cmd = ["nix", "develop", os.path.expanduser(self.cfg.gufo_dir), "-c",
               "python3", str(Path(__file__).with_name("stt_worker.py")), self.cfg.model,
               str(self.cfg.min_decode_interval_ms), str(self.cfg.delay_tokens)]
        self.proc = await asyncio.create_subprocess_exec(
            *cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, env=env, cwd=str(ROOT), limit=1 << 20)
        self._reader = asyncio.create_task(self._read())
        await asyncio.wait_for(self._ready.wait(), timeout=300)
        log.info("voxtral worker ready: %s", self.ready_info)

    async def _read(self) -> None:
        assert self.proc and self.proc.stdout
        async for line in self.proc.stdout:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue          # stray output from the nix shell
            typ = ev.get("type")
            if typ == "ready":
                self.ready_info = ev
                self._ready.set()
            elif typ == "text":
                self.committed, self.tentative = ev["committed"], ev["tentative"]
                self.fed_ms = ev["fed_ms"]
                self._changed.set()
                if self.on_text:
                    self.on_text(ev)
            elif typ == "progress":
                self.fed_ms = ev["fed_ms"]
                self._changed.set()
            elif typ == "final":
                self.committed, self.tentative = ev["committed"], ""
                if self._final and not self._final.done():
                    self._final.set_result(ev["committed"])
            elif typ == "error":
                log.error("voxtral worker: %s", ev["error"])
        log.error("voxtral worker exited")

    async def _send(self, kind: bytes, payload: bytes = b"") -> None:
        assert self.proc and self.proc.stdin
        async with self._write_lock:
            self.proc.stdin.write(kind + struct.pack("<I", len(payload)) + payload)
            await self.proc.stdin.drain()

    async def feed(self, pcm16k: np.ndarray) -> None:
        await self._send(b"A", (np.clip(pcm16k, -1, 1) * 32767).astype("<i2").tobytes())

    async def reset(self) -> None:
        self.committed = self.tentative = ""
        self.fed_ms = 0
        await self._send(b"R")

    async def finalize(self, timeout: float = 60) -> str:
        """End of input: decode the delayed tail and return the full transcript.
        The stream is finished afterwards; call reset() before feeding more audio."""
        self._final = asyncio.get_running_loop().create_future()
        await self._send(b"F")
        return await asyncio.wait_for(self._final, timeout)

    def covers_ms(self) -> int:
        """Audio position (ms) whose words have appeared (at least as tentative text).
        Measured at delay 480 ms / interval 80 ms: a word ending at T appears ~0.75-0.8 s
        after T and is committed ~1.0 s after T, so allow the delay plus 320 ms."""
        return self.fed_ms - self.cfg.delay_tokens * 80 - max(320, self.cfg.min_decode_interval_ms)

    def text(self) -> str:
        return self.committed + self.tentative

    async def wait_change(self, timeout: float) -> bool:
        self._changed.clear()
        try:
            await asyncio.wait_for(self._changed.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False

    async def close(self) -> None:
        if self.proc and self.proc.returncode is None:
            try:
                await self._send(b"Q")
                await asyncio.wait_for(self.proc.wait(), 5)
            except Exception:
                self.proc.kill()
