"""Voice interface: serves the browser client and bridges its WebSocket to a VoiceSession.

WebSocket /ws protocol
  client -> server  binary: Int16 LE PCM, 16 kHz mono mic audio (any frame size, real-time)
                    text:   {"type": "frame", "jpeg": "<base64>"}   latest camera frame
  server -> client  binary: Int16 LE PCM, 24 kHz mono assistant speech
                    text:   JSON events (user_text, assistant_delta, assistant_text,
                            router_decision, tool_result, injected, nudge, ready, ...)

llama-omni-server holds one duplex session, so only one client can talk at a time.

    uv run voice-runtime --config config.toml      # then open http://127.0.0.1:8765
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import os
import time
import wave
from pathlib import Path

import httpx
import numpy as np
from aiohttp import WSMsgType, web

from .asr import StreamingAsr
from .config import Config, load_config
from .llm_switch import H3_TOOL, ModelSwitcher, VideoJobs, h3_available, video_handoff
from .memory import MemoryService
from .ptt_session import PttSession
from .session import VoiceSession
from .store import SessionStore
from .stt_voxtral import VoxtralStt
from .sysmon import SysMon
from .text_session import TextSession
from .tts import KokoroTts
from .tools import McpTools, ToolRegistry, builtin_tools

log = logging.getLogger(__name__)
WEB = Path(__file__).parent / "web"
SESSIONS = Path("logs/sessions")


class SessionRecorder:
    """logs/sessions/<stamp>.jsonl (all events + mic level every 5 s), <stamp>-mic.wav, -bot.wav."""

    def __init__(self, peer: str):
        SESSIONS.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.base = SESSIONS / stamp
        self.events = open(f"{self.base}.jsonl", "w", buffering=1)
        self.mic = wave.open(f"{self.base}-mic.wav", "wb")
        self.mic.setnchannels(1); self.mic.setsampwidth(2); self.mic.setframerate(16000)
        self.bot = wave.open(f"{self.base}-bot.wav", "wb")
        self.bot.setnchannels(1); self.bot.setsampwidth(2); self.bot.setframerate(24000)
        self.t0 = time.perf_counter()
        self._win: list[np.ndarray] = []
        self._win_n = 0
        self.event({"type": "connected", "peer": peer})
        log.info("recording session to %s.*", self.base)

    def event(self, ev: dict) -> None:
        if ev.get("type") == "assistant_delta":
            return
        ev = {"wall": round(time.perf_counter() - self.t0, 2), **ev}
        self.events.write(json.dumps(ev, ensure_ascii=False) + "\n")

    def mic_audio(self, i16: bytes) -> None:
        self.mic.writeframes(i16)
        x = np.frombuffer(i16, "<i2").astype(np.float32) / 32768
        self._win.append(x); self._win_n += len(x)
        if self._win_n >= 5 * 16000:
            w = np.concatenate(self._win)
            rms = float(np.sqrt(np.mean(w ** 2)))
            peak = float(np.max(np.abs(w)))
            self.event({"type": "mic_level", "rms": round(rms, 4), "peak": round(peak, 3),
                        "zeros": round(float(np.mean(w == 0)), 3)})
            self._win, self._win_n = [], 0

    def bot_audio(self, i16: bytes) -> None:
        self.bot.writeframes(i16)

    def close(self) -> None:
        self.event({"type": "disconnected"})
        self.events.close(); self.mic.close(); self.bot.close()


class NullRecorder:
    """asr_only (benchmark) connections: nothing is written to logs/sessions."""
    def event(self, ev: dict) -> None: pass
    def mic_audio(self, i16: bytes) -> None: pass
    def bot_audio(self, i16: bytes) -> None: pass
    def close(self) -> None: pass


class AsrOnlySession:
    """asr_only + duplex: the duplex mode's user transcript path (Silero VAD + Parakeet, the
    same StreamingAsr.feed call VoiceSession makes) without starting the duplex model."""

    def __init__(self, asr: StreamingAsr, on_event):
        self.asr, self.on_event = asr, on_event
        self.t0 = time.perf_counter()

    async def start(self) -> None:
        self.asr.reset()
        await self.on_event({"type": "ready", "mode": "asr_only"})

    async def push_audio(self, pcm: np.ndarray) -> None:
        now = time.perf_counter()
        started, segs = self.asr.feed_vad(pcm)
        if started:
            await self.on_event({"type": "user_speech_started"})
        for st, en, samples in segs:
            text = await asyncio.to_thread(self.asr._decode, samples)
            if text:
                t_end = now - (self.asr.samples_seen - en) / 16000
                await self.on_event({"type": "user_text", "text": text, "start_s": round(st / 16000, 3),
                                     "end_s": round(en / 16000, 3),
                                     "stt_ms": round((time.perf_counter() - t_end) * 1000)})

    async def submit_text(self, text: str) -> None:
        pass

    async def close(self) -> None:
        pass


class App:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.lock = asyncio.Lock()
        self.llm: httpx.AsyncClient | None = None
        self.mcp = McpTools()
        self.registry = ToolRegistry()
        self.asr: StreamingAsr | None = None
        self.stt: VoxtralStt | None = None
        self.tts: KokoroTts | None = None
        self._stt_start: asyncio.Task | None = None
        self.store = SessionStore(cfg.server.db)
        self.sysmon = SysMon()
        self.memory: MemoryService | None = None
        self.switcher = ModelSwitcher()
        self.videos = VideoJobs()

    async def startup(self, _app: web.Application) -> None:
        self.sysmon.start()
        self.llm = httpx.AsyncClient(base_url=self.cfg.llm.base_url, timeout=self.cfg.llm.timeout_s,
                                     headers={"Authorization": f"Bearer {self.cfg.llm.api_key}"}
                                     if self.cfg.llm.api_key else None)
        for t in builtin_tools(self.cfg, self.llm):
            self.registry.add(t)
        for t in await self.mcp.start(self.cfg.mcp_servers):
            self.registry.add(t)
        self.asr = await asyncio.to_thread(StreamingAsr, self.cfg.asr)
        log.info("tools: %s", ", ".join(self.registry.tools))
        if self.cfg.tts.enabled:
            self.tts = await asyncio.to_thread(KokoroTts, self.cfg.tts)
        if self.cfg.memory.enabled:
            self.memory = MemoryService(self.cfg)
            self.memory.can_write = lambda: self.switcher.active == "qwen" and self.switcher.phase == "ready"
            await self.memory.start()
        if self.cfg.voxtral.enabled:      # loads in the background (~20 s); text mode awaits it
            self.stt = VoxtralStt(self.cfg.voxtral)
            self._stt_start = asyncio.create_task(self.stt.start())

    async def cleanup(self, _app: web.Application) -> None:
        if self.memory:
            await self.memory.close()          # writes any queued turns
        if self.stt:
            await self.stt.close()
        await self.mcp.close()
        if self.llm:
            await self.llm.aclose()

    async def index(self, _req: web.Request) -> web.FileResponse:
        return web.FileResponse(WEB / "index.html")

    # Replay of a recorded demo session (speech-replay.html + timeline.json + audio/), if IWSIM_REPLAY_DIR is set
    async def replay(self, req: web.Request) -> web.StreamResponse:
        root = Path(os.environ.get("IWSIM_REPLAY_DIR", "")).resolve()
        rel = req.match_info.get("path", "") or "speech-replay.html"
        p = (root / rel).resolve()
        if not os.environ.get("IWSIM_REPLAY_DIR") or root not in p.parents or not p.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(p)

    async def api_ui(self, _req: web.Request) -> web.Response:
        modes = [m for m in os.environ.get("IWSIM_MODES", "").split(",") if m]
        return web.json_response({"modes": modes, "replay": bool(os.environ.get("IWSIM_REPLAY_DIR")),
                                  "checks": Path(os.environ.get("IWSIM_CHECK_REPORT", "data/checks/boot-check.json")).is_file()})

    async def replay_redirect(self, _req: web.Request) -> web.Response:
        raise web.HTTPFound("/replay/")

    # Result of the container's boot checks (docker/iwsim_check.py writes it)
    async def api_checks(self, _req: web.Request) -> web.Response:
        p = Path(os.environ.get("IWSIM_CHECK_REPORT", "data/checks/boot-check.json"))
        if "html" in _req.query and p.with_suffix(".html").is_file():
            return web.FileResponse(p.with_suffix(".html"))
        if not p.is_file():
            return web.json_response({"error": "no boot check report"}, status=404)
        return web.Response(text=p.read_text(), content_type="application/json")

    async def ws(self, req: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(max_msg_size=8 << 20)
        await ws.prepare(req)
        try:   # one session at a time; give a just-closed one a moment to shut down
            await asyncio.wait_for(self.lock.acquire(), timeout=5)
        except asyncio.TimeoutError:
            await ws.send_json({"type": "error", "error": "another session is active"})
            await ws.close()
            return ws
        self.lock.release()
        mode = req.query.get("mode", "duplex")
        # asr_only=1 (asr_bench e2e): transcribe only -- no LLM reply, no stored session,
        # no memory writes, no session recording
        asr_only = req.query.get("asr_only") == "1"
        info = self.store.get(req.query.get("session", "")) if req.query.get("session") and not asr_only else None
        resumed = info is not None
        if not info:
            info = {"id": "", "title": "ASR benchmark"} if asr_only else self.store.create(mode)
        sid = info["id"]
        async with self.lock:
            assert self.asr is not None and self.llm is not None
            self.asr.reset()
            rec = NullRecorder() if asr_only else SessionRecorder(req.remote or "?")
            rec.event({"type": "mode", "mode": mode})
            await ws.send_json({"type": "session", "id": sid, "title": info["title"], "resumed": resumed})

            async def on_event(ev: dict) -> None:
                rec.event(ev)
                if not ws.closed:
                    await ws.send_str(json.dumps(ev, ensure_ascii=False))

            async def on_audio(pcm: np.ndarray) -> None:
                i16 = (np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()
                rec.bot_audio(i16)
                if not ws.closed:
                    await ws.send_bytes(i16)

            if mode == "ptt" and not asr_only:
                # push-to-talk: ASR/TTS bundles start on each press and exit after the turn
                session = PttSession(self.cfg, self.llm, self.registry, self.asr, on_event, on_audio,
                                     store=self.store, session_id=sid, memory=self.memory)
            elif mode in ("text", "cascade"):
                if not self.stt or not self._stt_start:
                    await on_event({"type": "error", "error": "Voxtral STT is disabled in config"})
                    rec.close(); await ws.close(); return ws
                if not self._stt_start.done():
                    await on_event({"type": "status", "text": "loading Voxtral…"})
                try:
                    await self._stt_start
                except Exception as e:
                    await on_event({"type": "error", "error": f"Voxtral STT failed to start: {e}"})
                    rec.close(); await ws.close(); return ws
                speak = mode == "cascade" and self.tts is not None
                session = TextSession(self.cfg, self.llm, self.registry, self.asr, self.stt, on_event,
                                      store=None if asr_only else self.store, session_id=sid,
                                      memory=None if asr_only else self.memory,
                                      tts=self.tts if speak and not asr_only else None,
                                      on_audio=on_audio if speak and not asr_only else None,
                                      asr_only=asr_only)
            elif asr_only:
                session = AsrOnlySession(self.asr, on_event)
            else:
                session = VoiceSession(self.cfg, self.registry, self.llm, self.asr, on_event, on_audio,
                                       store=self.store, session_id=sid, memory=self.memory)
            video_prefs: dict = {}
            if isinstance(session, TextSession) and not asr_only and h3_available():
                # "make me a video": Qwen calls make_video -> unload Qwen, H3 renders, reload Qwen with this chat
                async def _make_video(args: dict, _s=session) -> str:
                    return await video_handoff(self.switcher, self.videos, str(args.get("prompt", "")),
                                               video_prefs, _s._emit)
                session.extra_tools["make_video"] = (H3_TOOL, _make_video)
            try:
                await session.start()
                await on_event({"type": "tools", "names": list(self.registry.tools) + list(getattr(session, "extra_tools", {}))})
                async for msg in ws:
                    if msg.type == WSMsgType.BINARY:
                        rec.mic_audio(msg.data)
                        pcm = np.frombuffer(msg.data, "<i2").astype(np.float32) / 32768
                        await session.push_audio(pcm)
                    elif msg.type == WSMsgType.TEXT:
                        data = json.loads(msg.data)
                        if data.get("type") == "frame" and data.get("jpeg") and mode not in ("text", "cascade"):
                            session.set_frame(base64.b64decode(data["jpeg"]))
                        elif data.get("type") == "client_info":
                            rec.event(data)
                        elif data.get("type") in ("ptt_down", "ptt_up", "ptt_release") and isinstance(session, PttSession):
                            await session.control(data)
                        elif data.get("type") == "video_prefs":
                            video_prefs.update({k: data[k] for k in ("seconds", "size", "preset") if k in data})
                        elif data.get("type") == "user_text" and isinstance(data.get("text"), str):
                            await session.submit_text(data["text"][:4000])
            except Exception as e:
                log.exception("session failed")
                await on_event({"type": "error", "error": str(e)})
            finally:
                await session.close()
                if isinstance(session, VoiceSession):
                    await session.router.drain()
                rec.close()
                if self.memory and not asr_only:                    # session over: write its turns in the background
                    asyncio.create_task(self.memory.flush())
        return ws


    # ------------------------------------------------------------ REST: sessions + memory
    async def api_sessions(self, _req: web.Request) -> web.Response:
        return web.json_response(self.store.list())

    async def api_session(self, req: web.Request) -> web.Response:
        sid = req.match_info["sid"]
        info = self.store.get(sid)
        if not info:
            raise web.HTTPNotFound()
        if req.method == "DELETE":
            self.store.delete(sid)
            return web.json_response({"ok": True})
        if req.method == "PATCH":
            self.store.rename(sid, (await req.json()).get("title", ""))
            return web.json_response(self.store.get(sid))
        return web.json_response({**info, "messages": self.store.messages(sid)})

    async def api_system(self, _req: web.Request) -> web.Response:
        return web.json_response(list(self.sysmon.history))

    async def api_system_stream(self, req: web.Request) -> web.StreamResponse:
        """Server-Sent Events: one metrics sample per second."""
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        await resp.prepare(req)
        q: asyncio.Queue = asyncio.Queue()
        self.sysmon.subscribers.add(q)
        try:
            while True:
                s = await q.get()
                await resp.write(f"data: {json.dumps(s)}\n\n".encode())
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            self.sysmon.subscribers.discard(q)
        return resp

    # ------------------------------------------------------------ REST: model switch + H3 video
    async def api_llm(self, _req: web.Request) -> web.Response:
        await self.switcher.detect()
        return web.json_response(self.switcher.snapshot())

    async def api_llm_switch(self, req: web.Request) -> web.Response:
        target = (await req.json()).get("target", "")
        if target not in ("qwen", "h3"):
            return web.json_response({"error": f"unknown model {target!r}"}, status=400)
        if self.switcher.phase == "switching":
            return web.json_response({"error": "a switch is already running"}, status=409)
        if target == "h3":
            from .llm_switch import h3_available
            if not h3_available():
                return web.json_response({"error": "MiniMax H3 checkpoint is not on this box yet"}, status=409)
        asyncio.create_task(self.switcher.switch(target))
        await asyncio.sleep(0.05)
        return web.json_response(self.switcher.snapshot(), status=202)

    async def api_llm_stream(self, req: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        await resp.prepare(req)
        q: asyncio.Queue = asyncio.Queue()
        self.switcher.subscribers.add(q)
        try:
            await self.switcher.detect()
            q.put_nowait(self.switcher.snapshot())
            while True:
                try:
                    s = await asyncio.wait_for(q.get(), 15)
                except asyncio.TimeoutError:
                    await self.switcher.detect()          # keep-alive: fresh state + GTT
                    s = self.switcher.snapshot()
                await resp.write(f"data: {json.dumps(s)}\n\n".encode())
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            self.switcher.subscribers.discard(q)
        return resp

    async def api_video(self, req: web.Request) -> web.Response:
        if self.switcher.active != "h3" or self.switcher.phase != "ready":
            return web.json_response({"error": "switch to MiniMax H3 first"}, status=409)
        d = await req.json()
        prompt = str(d.get("prompt", "")).strip()
        if not prompt:
            return web.json_response({"error": "empty prompt"}, status=400)
        try:
            job = await self.videos.submit(prompt, float(d.get("seconds", 5)), str(d.get("size", "512x512")),
                                           int(d["seed"]) if d.get("seed") is not None else None,
                                           str(d.get("preset", "exact")))
        except Exception as e:
            return web.json_response({"error": str(e)}, status=502)
        return web.json_response(self.videos.view(job["id"]), status=202)

    async def api_video_job(self, req: web.Request) -> web.StreamResponse:
        jid = req.match_info["vid"]
        if req.method == "DELETE":
            await self.videos.cancel(jid)
            return web.json_response({"ok": True})
        v = self.videos.view(jid)
        if not v:
            raise web.HTTPNotFound()
        return web.json_response(v)

    async def api_video_content(self, req: web.Request) -> web.StreamResponse:
        job = self.videos.jobs.get(req.match_info["vid"])
        if not job or not job.get("file"):
            raise web.HTTPNotFound()
        return web.FileResponse(job["file"], headers={"Content-Type": "video/mp4"})

    async def api_memories(self, req: web.Request) -> web.Response:
        if not self.memory:
            return web.json_response([])
        if req.method == "DELETE":
            await self.memory.delete(req.match_info["mid"])
            return web.json_response({"ok": True})
        if req.method == "POST":                     # write queued turns now
            return web.json_response({"events": await self.memory.flush()})
        return web.json_response(await self.memory.all())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = load_config(a.config)
    host = a.host or cfg.server.host
    port = a.port or cfg.server.port
    app = App(cfg)
    web_app = web.Application()
    web_app.on_startup.append(app.startup)
    web_app.on_cleanup.append(app.cleanup)
    web_app.router.add_get("/", app.index)
    web_app.router.add_get("/ws", app.ws)
    web_app.router.add_get("/replay", app.replay_redirect)
    web_app.router.add_get("/replay/{path:.*}", app.replay)
    web_app.router.add_get("/api/checks", app.api_checks)
    web_app.router.add_get("/api/ui", app.api_ui)
    web_app.router.add_get(r"/{sid:[0-9a-f]{12}}", app.index)     # deep link to a session
    web_app.router.add_get("/api/sessions", app.api_sessions)
    web_app.router.add_get("/api/system", app.api_system)
    web_app.router.add_get("/api/system/stream", app.api_system_stream)
    web_app.router.add_route("*", "/api/sessions/{sid}", app.api_session)
    web_app.router.add_get("/api/llm", app.api_llm)
    web_app.router.add_post("/api/llm/switch", app.api_llm_switch)
    web_app.router.add_get("/api/llm/stream", app.api_llm_stream)
    web_app.router.add_post("/api/video", app.api_video)
    web_app.router.add_route("*", "/api/video/{vid}", app.api_video_job)
    web_app.router.add_get("/api/video/{vid}/content", app.api_video_content)
    web_app.router.add_get("/api/memories", app.api_memories)
    web_app.router.add_post("/api/memories/flush", app.api_memories)
    web_app.router.add_delete("/api/memories/{mid}", app.api_memories)
    web.run_app(web_app, host=host, port=port)


if __name__ == "__main__":
    main()
