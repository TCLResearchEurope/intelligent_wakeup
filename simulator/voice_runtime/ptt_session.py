"""
This code was developed by TCL Research Europe.

Push-to-talk mode: ASR and TTS models are loaded on demand, per turn.

English only: ASR = Parakeet-TDT 0.6B v3 bundle, TTS = Kokoro-82M EN bundle
(deliverables/speech-models).

Press   -> the ASR and TTS bundles (`run.py --stdin`) start as separate processes and load while the
           user speaks; the mic audio is buffered.
Release -> the buffered audio goes to the ASR process; the text takes the normal reply path
           (ChatSession: LLM, tools, memory, history); each finished sentence is spoken by the TTS
           process.

Keep-warm policy: after a spoken turn both processes stay loaded until the next input, so the next
press reuses them (no load); a typed message unloads them (it needs no speech model); the client's
Release button (`ptt_release`) unloads them on demand. The client is told the current state with
`ptt_models` events (loaded bundles + their RSS).

Every stage is timed from the press and sent as one `ptt_timings` event after the turn:
speaking, asr_load, tts_load, asr_decode, llm_wait, llm_prefill, llm_decode, tools, tts_first,
tts_synth.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from .config import Config
from .memory import MemoryService
from .store import SessionStore
from .chat_session import AudioSink, ChatSession, EventSink
from .tools import ToolRegistry

log = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[1]
SR = 16000
OUT_SR = 24000  # the browser plays assistant audio at 24 kHz


def _status_mb(pid: int, key: str) -> float | None:
    """VmRSS (current) or VmHWM (peak) of a running process, MiB."""
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith(key + ":"):
                    return round(int(ln.split()[1]) / 1024, 1)
    except OSError:
        pass
    return None


def _mem_available_gib() -> float | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    return round(int(ln.split()[1]) / 2**20, 2)
    except OSError:
        pass
    return None


def _peak_mb(pid: int) -> float | None:
    return _status_mb(pid, "VmHWM")


class BundleProc:
    """One speech bundle as a child process: `run.py --stdin --json --print-markers`."""

    def __init__(self, name: str, role: str, cfg: Config):
        self.name, self.role = name, role
        self.dir = (REPO / cfg.ptt.bundles_dir / name).resolve()
        self.threads = cfg.ptt.threads
        self.proc: asyncio.subprocess.Process | None = None
        self.ready = asyncio.Event()
        self.t_spawn = self.t_ready = self.t_exit = None
        self.peak_mb: float | None = None
        self.errors: list[str] = []
        self.outdir: str | None = None
        self._err_task: asyncio.Task | None = None
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        """Spawn the bundle process and start watching its stderr for READY and errors.

        A TTS bundle gets a fresh temporary output directory for its WAV files.
        """
        man = json.loads((self.dir / "manifest.json").read_text())
        py = man["runtime"].get("python_bin") or sys.executable
        args = [
            py,
            str(self.dir / "run.py"),
            "--stdin",
            "--json",
            "--print-markers",
            "--threads",
            str(self.threads),
        ]
        if self.role == "tts":
            self.outdir = tempfile.mkdtemp(prefix="ptt-tts-")
            args += ["-o", self.outdir]
        self.t_spawn = time.perf_counter()
        self.proc = await asyncio.create_subprocess_exec(
            *args,
            cwd=str(REPO),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            close_fds=True,
        )
        self._err_task = asyncio.create_task(self._read_err())

    async def _read_err(self) -> None:
        assert self.proc and self.proc.stderr
        async for raw in self.proc.stderr:
            ln = raw.decode(errors="replace").strip()
            if ln.startswith("READY"):
                self.t_ready = time.perf_counter()
                self.ready.set()
            elif ln.startswith("ERROR") or "Error" in ln or "Traceback" in ln:
                self.errors.append(ln)
                log.warning("%s: %s", self.name, ln)
        self.ready.set()  # exited (or crashed) before / after READY

    async def ask(self, line: str) -> dict[str, Any]:
        """Send one request line to the process once it is ready and read its JSON reply.

        Args:
            line: Request text; newlines are replaced by spaces so it stays a single line.

        Returns:
            The decoded JSON reply line.

        Raises:
            RuntimeError: If the process failed to start or exited without replying.
        """
        await self.ready.wait()
        if self.t_ready is None or not self.proc or self.proc.returncode is not None:
            raise RuntimeError(
                f"{self.name} did not start: {' | '.join(self.errors[-3:]) or 'exited'}"
            )
        async with self._lock:
            assert self.proc.stdin and self.proc.stdout
            self.proc.stdin.write((line.replace("\n", " ").strip() + "\n").encode())
            await self.proc.stdin.drain()
            out = await self.proc.stdout.readline()
        if not out:
            raise RuntimeError(f"{self.name} exited: {' | '.join(self.errors[-3:])}")
        return json.loads(out)

    @property
    def alive(self) -> bool:
        """Whether the process was started, is still running and has not been closed."""
        return bool(self.proc) and self.proc.returncode is None and self.t_exit is None

    def rss_mb(self) -> float | None:
        """Return the process's current resident memory.

        Returns:
            VmRSS in MiB, or None if the process is not alive or it cannot be read.
        """
        return _status_mb(self.proc.pid, "VmRSS") if self.alive and self.proc else None

    async def close(self) -> None:
        """Stop the process and clean up; a no-op if it never started or is already closed.

        Records the peak memory, closes stdin and waits up to 10 s before killing it, then
        removes the TTS output directory.
        """
        if not self.proc or self.t_exit is not None:
            return
        if self.proc.returncode is None:
            self.peak_mb = _peak_mb(self.proc.pid)
            try:
                assert self.proc.stdin
                self.proc.stdin.close()
            except Exception:
                pass
            try:
                await asyncio.wait_for(self.proc.wait(), timeout=10)
            except asyncio.TimeoutError:
                self.proc.kill()
                await self.proc.wait()
        self.t_exit = time.perf_counter()
        if self._err_task:
            await asyncio.gather(self._err_task, return_exceptions=True)
        if self.outdir:
            shutil.rmtree(self.outdir, ignore_errors=True)


class BundleTts:
    """ChatSession's TTS interface (`await synth(text) -> float32 PCM at 24 kHz`) on a TTS bundle
    process."""

    def __init__(self, proc: BundleProc):
        self.proc = proc

    async def synth(self, text: str) -> np.ndarray:
        """Synthesize text with the bundle and load the resulting WAV.

        Args:
            text: Text to speak.

        Returns:
            Mono float32 PCM in [-1, 1), resampled to 24 kHz if the bundle uses another rate.
        """
        info = await self.proc.ask(text)
        with wave.open(info["out"]) as w:
            sr, raw = w.getframerate(), w.readframes(w.getnframes())
        pcm = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
        if sr != OUT_SR and len(pcm):
            pcm = np.interp(
                np.arange(0, len(pcm), sr / OUT_SR), np.arange(len(pcm)), pcm
            ).astype(np.float32)
        return pcm


LANG = "en"


class PttSession(ChatSession):
    """Push-to-talk chat session: speech bundles are loaded per press and kept warm between turns.

    Args:
        cfg: Runtime configuration (bundle directory, thread count, etc.).
        llm: HTTP client for the LLM server.
        registry: Tools available to the LLM.
        on_event: Sink for JSON events sent to the client.
        on_audio: Sink for synthesized reply audio.
        store: Session store for persisting the conversation, if any.
        session_id: Id of the session to resume; empty for a new one.
        memory: Long-term memory service, if any.
    """

    def __init__(
        self,
        cfg: Config,
        llm: httpx.AsyncClient,
        registry: ToolRegistry,
        on_event: EventSink,
        on_audio: AudioSink,
        store: SessionStore | None = None,
        session_id: str = "",
        memory: MemoryService | None = None,
    ):
        # spoken=True selects the spoken-reply system prompt; the TTS bundle is attached per turn
        super().__init__(
            cfg,
            llm,
            registry,
            on_event,
            spoken=True,
            on_audio=on_audio,
            store=store,
            session_id=session_id,
            memory=memory,
        )
        self._held = False
        self._buf: list[np.ndarray] = []
        self._turn: dict[str, Any] | None = None
        self._procs: set[BundleProc] = set()
        self._warm: dict[
            str, Any
        ] | None = None  # {"asr", "tts"} kept loaded after a spoken turn

    async def start(self) -> None:
        """Tell the client the push-to-talk session is ready and which languages it supports."""
        await self._emit({"type": "ready", "mode": "ptt", "langs": [LANG]})

    async def push_audio(self, pcm16k: np.ndarray) -> None:
        """Buffer a mic audio frame while the talk button is held; drop it otherwise.

        Args:
            pcm16k: Mic audio frame at 16 kHz.
        """
        if self._held:
            self._buf.append(pcm16k.copy())

    async def control(self, data: dict[str, Any]) -> None:
        """Handle a client control message: `ptt_down`, `ptt_up` or `ptt_release`.

        Args:
            data: The control message; its "type" selects the action, other types are ignored.
        """
        if data.get("type") == "ptt_down":
            await self._down()
        elif data.get("type") == "ptt_up":
            await self._up()
        elif data.get("type") == "ptt_release":
            self._spawn(self._unload_after_turn("released by user"))

    async def submit_text(self, text: str) -> None:
        """Typed input needs no speech model: unload the kept ones (after a reply still being
        spoken)."""
        if text.strip() and self._warm:
            self._spawn(self._unload_after_turn("typed message"))
        await super().submit_text(text)

    def _spawn(self, coro) -> None:
        t = asyncio.create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    async def _unload_after_turn(self, reason: str) -> None:
        async with self._turn_lock:  # never pull a model out from under a running reply
            if not self._held:
                await self._unload(reason)

    # ------------------------------------------------------------------ loaded-model state
    async def _models_event(self, reason: str = "") -> None:
        w = self._warm
        if w and all(p is None or p.alive for p in (w["asr"], w["tts"])):
            procs = [p for p in (w["asr"], w["tts"]) if p]
            await self._emit(
                {
                    "type": "ptt_models",
                    "loaded": True,
                    "lang": LANG,
                    "reason": reason,
                    "models": [
                        {
                            "role": p.role,
                            "bundle": p.name,
                            "rss_mb": p.rss_mb(),
                            "ready": p.t_ready is not None,
                        }
                        for p in procs
                    ],
                }
            )
        else:
            await self._emit(
                {"type": "ptt_models", "loaded": False, "reason": reason, "models": []}
            )

    async def _unload(self, reason: str) -> None:
        w, self._warm = self._warm, None
        if not w:
            return
        t0 = time.perf_counter()
        avail0 = _mem_available_gib()
        unloaded = []
        for p in (w["asr"], w["tts"]):
            if p:
                rss, t1 = p.rss_mb(), time.perf_counter()
                await p.close()
                self._procs.discard(p)
                unloaded.append(
                    {
                        "role": p.role,
                        "bundle": p.name,
                        "rss_mb": rss,
                        "start_ms": round((t1 - t0) * 1000),
                        "end_ms": round((time.perf_counter() - t0) * 1000),
                        "loaded_s": round(time.perf_counter() - p.t_spawn, 1)
                        if p.t_spawn
                        else None,
                    }
                )
        avail1 = _mem_available_gib()
        await self._emit(
            {
                "type": "ptt_models",
                "loaded": False,
                "reason": reason,
                "models": [],
                "unloaded": unloaded,
                "total_ms": round((time.perf_counter() - t0) * 1000),
                "freed_mb": round(sum(u["rss_mb"] or 0 for u in unloaded), 1),
                "mem_available_gib": [avail0, avail1],
            }
        )

    # ------------------------------------------------------------------ press / release
    async def _down(self) -> None:
        if self._held:
            return
        lang = LANG
        self._held, self._buf = True, []
        t_press = time.perf_counter()
        w = self._warm
        if w and all(p is None or p.alive for p in (w["asr"], w["tts"])):
            # kept loaded since the last spoken turn: nothing to load
            self._turn = {
                "lang": lang,
                "t_press": t_press,
                "asr": w["asr"],
                "tts": w["tts"],
                "reused": True,
            }
            await self._emit(
                {
                    "type": "ptt_state",
                    "state": "listening",
                    "lang": lang,
                    "reused": True,
                    "asr": w["asr"].name,
                    "tts": w["tts"].name if w["tts"] else None,
                }
            )
            return
        if w:
            await self._unload("reload")
        asr = BundleProc(self.cfg.ptt.asr, "asr", self.cfg)
        tts = (
            BundleProc(self.cfg.ptt.tts, "tts", self.cfg) if self.cfg.ptt.tts else None
        )
        self._turn = {
            "lang": lang,
            "t_press": t_press,
            "asr": asr,
            "tts": tts,
            "reused": False,
        }
        self._warm = {"asr": asr, "tts": tts}
        procs = [p for p in (asr, tts) if p]
        self._procs.update(procs)
        try:
            await asyncio.gather(*(p.start() for p in procs))
        except Exception as e:
            await self._emit(
                {
                    "type": "error",
                    "error": f"push-to-talk: could not start bundles: {e}",
                }
            )
            self._held = False
            await self._unload("start failed")
            return
        await self._emit(
            {
                "type": "ptt_state",
                "state": "listening",
                "lang": lang,
                "asr": asr.name,
                "tts": tts.name if tts else None,
            }
        )
        await self._models_event("loading")
        for p in procs:
            t = asyncio.create_task(self._announce_ready(p, t_press))
            self._tasks.add(t)
            t.add_done_callback(self._tasks.discard)

    async def _announce_ready(self, p: BundleProc, t_press: float) -> None:
        await p.ready.wait()
        if p.t_ready is not None:
            await self._emit(
                {
                    "type": "ptt_stage",
                    "stage": f"{p.role}_load",
                    "bundle": p.name,
                    "ms": round((p.t_ready - t_press) * 1000),
                }
            )
            await self._models_event("loaded")
        else:
            await self._emit(
                {
                    "type": "error",
                    "error": f"{p.name} failed to load: {' | '.join(p.errors[-2:])}",
                }
            )

    async def _up(self) -> None:
        if not self._held or not self._turn:
            return
        self._held = False
        turn, self._turn = self._turn, None
        turn["t_release"] = time.perf_counter()
        pcm = np.concatenate(self._buf) if self._buf else np.zeros(0, np.float32)
        self._buf = []
        await self._emit(
            {
                "type": "ptt_state",
                "state": "released",
                "audio_s": round(len(pcm) / SR, 2),
            }
        )
        t = asyncio.create_task(self._run_turn(turn, pcm))
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    # ------------------------------------------------------------------ one turn
    async def _run_turn(self, turn: dict[str, Any], pcm: np.ndarray) -> None:
        asr: BundleProc = turn["asr"]
        tts: BundleProc | None = turn["tts"]
        t_release = turn["t_release"]
        wav_path = None
        try:
            if len(pcm) < 0.3 * SR:
                await self._emit({"type": "ptt_state", "state": "too_short"})
                return
            fd, wav_path = tempfile.mkstemp(prefix="ptt-", suffix=".wav")
            os.close(fd)
            with wave.Wave_write(wav_path) as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SR)
                w.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())
            try:
                res = await asr.ask(wav_path)
            except Exception as e:
                await self._emit({"type": "error", "error": f"ASR: {e}"})
                return
            t_text = time.perf_counter()
            text = (res.get("text") or "").strip()
            if not text:
                await self._emit({"type": "ptt_state", "state": "no_speech"})
                return
            await self._emit(
                {
                    "type": "user_text",
                    "text": text,
                    "ptt": True,
                    "lang": turn["lang"],
                    "stt_ms": round((t_text - t_release) * 1000),
                }
            )
            async with self._turn_lock:
                self.tts = BundleTts(tts) if tts and tts.t_ready is not None else None
                try:
                    await self._reply(text, t_release, t_text)
                finally:
                    self.tts = None
                marks = dict(self.marks)
            await self._emit(self._timings(turn, t_text, marks, res))
            await self._models_event("kept loaded")
        finally:
            # the processes stay loaded (self._warm) until the next input or Release
            if wav_path:
                Path(wav_path).unlink(missing_ok=True)

    def _timings(
        self,
        turn: dict[str, Any],
        t_text: float,
        m: dict[str, Any],
        res: dict[str, Any],
    ) -> dict[str, Any]:
        t0 = turn["t_press"]
        asr: BundleProc = turn["asr"]
        tts: BundleProc | None = turn["tts"]

        def ms(x: float | None) -> int | None:
            return None if x is None else round((x - t0) * 1000)

        reused = turn.get("reused", False)
        stages = [
            {"name": "speaking", "start": 0, "end": ms(turn["t_release"])},
            {
                "name": "asr_load",
                "start": 0,
                "end": 0 if reused else ms(asr.t_ready),
                "detail": asr.name,
                "reused": reused,
            },
            {
                "name": "tts_load",
                "start": 0,
                "end": (0 if reused else ms(tts.t_ready)) if tts else None,
                "detail": tts.name if tts else "",
                "reused": reused,
            },
            {"name": "asr_decode", "start": ms(turn["t_release"]), "end": ms(t_text)},
            {"name": "llm_wait", "start": ms(t_text), "end": ms(m.get("t_req"))},
        ]
        rounds = m.get("rounds") or []
        for i, r in enumerate(
            rounds
        ):  # each LLM round; tool execution sits between rounds
            u = r.get("usage") or {}
            sfx = f" {i + 1}" if len(rounds) > 1 else ""
            stages.append(
                {
                    "name": "llm_prefill",
                    "label": "LLM prefill" + sfx,
                    "start": ms(r.get("t_req")),
                    "end": ms(r.get("t_first")),
                    "tokens": u.get("prompt_tokens"),
                    "cached": u.get("cached_tokens"),
                    "tps": u.get("prompt_tokens_per_second"),
                }
            )
            stages.append(
                {
                    "name": "llm_decode",
                    "label": "LLM decode" + sfx,
                    "start": ms(r.get("t_first")),
                    "end": ms(r.get("t_end")),
                    "tokens": u.get("completion_tokens"),
                    "tps": u.get("completion_tokens_per_second"),
                    "tool_calls": r.get("tool_calls"),
                }
            )
            if i + 1 < len(rounds):
                stages.append(
                    {
                        "name": "tools",
                        "label": "Tools",
                        "start": ms(r.get("t_end")),
                        "end": ms(rounds[i + 1].get("t_req")),
                    }
                )
        stages += [
            {
                "name": "tts_first",
                "start": ms(m.get("tts_first_start")),
                "end": ms(m.get("tts_first_end")),
            },
            {
                "name": "tts_synth",
                "start": ms(m.get("tts_first_start")),
                "end": ms(m.get("tts_last_end")),
                "pieces": m.get("tts_pieces"),
            },
        ]
        rel = round((turn["t_release"] - t0) * 1000)
        first_audio = ms(m.get("tts_first_end"))
        return {
            "type": "ptt_timings",
            "lang": turn["lang"],
            "stages": stages,
            "reused": reused,
            "asr_bundle": asr.name,
            "tts_bundle": tts.name if tts else None,
            "asr_peak_mb": _peak_mb(asr.proc.pid)
            if asr.alive and asr.proc
            else asr.peak_mb,
            "tts_peak_mb": (
                _peak_mb(tts.proc.pid) if tts.alive and tts.proc else tts.peak_mb
            )
            if tts
            else None,
            "audio_s": res.get("audio_s"),
            "release_ms": rel,
            "release_to_text_ms": ms(t_text) - rel,
            "release_to_first_token_ms": (ms(m.get("t_first")) - rel)
            if m.get("t_first")
            else None,
            "release_to_first_audio_ms": (first_audio - rel)
            if first_audio is not None
            else None,
        }

    async def close(self) -> None:
        self._held = False
        self._warm = None
        for p in list(self._procs):
            await p.close()
        self._procs.clear()
        await super().close()
