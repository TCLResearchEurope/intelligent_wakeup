"""
This code was developed by TCL Research Europe.

Voice interface: serves the browser client and bridges its WebSocket to a push-to-talk session.

WebSocket /ws protocol
  client -> server  binary: Int16 LE PCM, 16 kHz mono mic audio
                            (buffered while the talk button is held)
                    text:   {"type": "ptt_down" | "ptt_up" | "ptt_release"},
                            {"type": "user_text", "text": ...}
  server -> client  binary: Int16 LE PCM, 24 kHz mono assistant speech
                    text:   JSON events (user_text, assistant_delta, assistant_text, tool_result,
                            ptt_state, ptt_models, ptt_timings, turn_latency, ready, ...)

One client talks at a time.

    uv run voice-runtime --config config.toml      # then open http://127.0.0.1:8765
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import ssl
import time
import wave
from pathlib import Path

import httpx
import numpy as np
from aiohttp import WSMsgType, web

from .config import Config, load_config
from .memory import MemoryService
from .ptt_session import PttSession
from .store import SessionStore
from .sysmon import SysMon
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
        self.events = open(f"{self.base}.jsonl", "w", buffering=1, encoding="utf-8")
        self.mic = wave.open(f"{self.base}-mic.wav", "wb")
        self.mic.setnchannels(1)
        self.mic.setsampwidth(2)
        self.mic.setframerate(16000)
        self.bot = wave.open(f"{self.base}-bot.wav", "wb")
        self.bot.setnchannels(1)
        self.bot.setsampwidth(2)
        self.bot.setframerate(24000)
        self.t0 = time.perf_counter()
        self._win: list[np.ndarray] = []
        self._win_n = 0
        self.event({"type": "connected", "peer": peer})
        log.info("recording session to %s.*", self.base)

    def event(self, ev: dict) -> None:
        """Append an event to the JSONL log, stamped with seconds since connect.

        Streaming `assistant_delta` events are skipped.

        Args:
            ev: Event dict to record.
        """
        if ev.get("type") == "assistant_delta":
            return
        ev = {"wall": round(time.perf_counter() - self.t0, 2), **ev}
        self.events.write(json.dumps(ev, ensure_ascii=False) + "\n")

    def mic_audio(self, i16: bytes) -> None:
        """Write mic audio to the WAV file and log a mic level event every 5 s.

        Args:
            i16: Int16 LE PCM, 16 kHz mono.
        """
        self.mic.writeframes(i16)
        x = np.frombuffer(i16, "<i2").astype(np.float32) / 32768
        self._win.append(x)
        self._win_n += len(x)
        if self._win_n >= 5 * 16000:
            w = np.concatenate(self._win)
            rms = float(np.sqrt(np.mean(w**2)))
            peak = float(np.max(np.abs(w)))
            self.event(
                {
                    "type": "mic_level",
                    "rms": round(rms, 4),
                    "peak": round(peak, 3),
                    "zeros": round(float(np.mean(w == 0)), 3),
                }
            )
            self._win, self._win_n = [], 0

    def bot_audio(self, i16: bytes) -> None:
        """Write assistant speech to the bot WAV file.

        Args:
            i16: Int16 LE PCM, 24 kHz mono.
        """
        self.bot.writeframes(i16)

    def close(self) -> None:
        """Log the disconnect and close the event log and both WAV files."""
        self.event({"type": "disconnected"})
        self.events.close()
        self.mic.close()
        self.bot.close()


class App:
    """Web app state and handlers: the push-to-talk WebSocket plus the REST API.

    Args:
        cfg: Runtime configuration.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.lock = asyncio.Lock()
        self.llm: httpx.AsyncClient | None = None
        self.mcp = McpTools()
        self.registry = ToolRegistry()
        self.store = SessionStore(cfg.server.db)
        self.sysmon = SysMon()
        self.memory: MemoryService | None = None

    async def startup(self, _app: web.Application) -> None:
        """Start system monitoring, the LLM client, tools and (if enabled) memory.

        Args:
            _app: The aiohttp application (unused).
        """
        self.sysmon.start()
        self.llm = httpx.AsyncClient(
            base_url=self.cfg.llm.base_url,
            timeout=self.cfg.llm.timeout_s,
            headers={"Authorization": f"Bearer {self.cfg.llm.api_key}"}
            if self.cfg.llm.api_key
            else None,
        )
        for t in builtin_tools(self.cfg, self.llm):
            self.registry.add(t)
        for t in await self.mcp.start(self.cfg.mcp_servers):
            self.registry.add(t)
        log.info("tools: %s", ", ".join(self.registry.tools))
        if self.cfg.memory.enabled:
            self.memory = MemoryService(self.cfg)
            await self.memory.start()

    async def cleanup(self, _app: web.Application) -> None:
        """Flush memory and close the MCP servers and the LLM client.

        Args:
            _app: The aiohttp application (unused).
        """
        if self.memory:
            await self.memory.close()  # writes any queued turns
        await self.mcp.close()
        if self.llm:
            await self.llm.aclose()

    async def index(self, _req: web.Request) -> web.FileResponse:
        """Serve the browser client.

        Args:
            _req: The HTTP request (unused).

        Returns:
            The web client's index.html.
        """
        return web.FileResponse(WEB / "index.html")

    async def api_ui(self, _req: web.Request) -> web.Response:
        """Report UI settings.

        Args:
            _req: The HTTP request (unused).

        Returns:
            JSON with the enabled modes (from IWSIM_MODES), `replay` (always False) and whether a
            boot check report exists.
        """
        modes = [m for m in os.environ.get("IWSIM_MODES", "").split(",") if m]
        return web.json_response(
            {
                "modes": modes,
                "replay": False,
                "checks": Path(
                    os.environ.get("IWSIM_CHECK_REPORT", "data/checks/boot-check.json")
                ).is_file(),
            }
        )

    # Result of the container's boot checks (docker/iwsim_check.py writes it)
    async def api_checks(self, _req: web.Request) -> web.Response:
        """Serve the boot check report.

        Args:
            _req: The HTTP request; an `html` query parameter asks for the HTML report.

        Returns:
            The HTML report if asked for and present, else the JSON report, or a 404 JSON error
            when there is no report.
        """
        p = Path(os.environ.get("IWSIM_CHECK_REPORT", "data/checks/boot-check.json"))
        if "html" in _req.query and p.with_suffix(".html").is_file():
            return web.FileResponse(p.with_suffix(".html"))
        if not p.is_file():
            return web.json_response({"error": "no boot check report"}, status=404)
        return web.Response(
            text=p.read_text(encoding="utf-8"), content_type="application/json"
        )

    async def ws(self, req: web.Request) -> web.WebSocketResponse:
        """Run a push-to-talk session over a WebSocket (see the module docstring for the protocol).

        Only one session runs at a time. The session is recorded to logs/sessions.

        Args:
            req: The WebSocket upgrade request; an optional `session` query parameter resumes a
                stored session.

        Returns:
            The WebSocket response, once the connection has closed.
        """
        ws = web.WebSocketResponse(max_msg_size=8 << 20)
        await ws.prepare(req)
        try:  # one session at a time; give a just-closed one a moment to shut down
            await asyncio.wait_for(self.lock.acquire(), timeout=5)
        except asyncio.TimeoutError:
            await ws.send_json({"type": "error", "error": "another session is active"})
            await ws.close()
            return ws
        self.lock.release()
        info = (
            self.store.get(req.query.get("session", ""))
            if req.query.get("session")
            else None
        )
        resumed = info is not None
        if not info:
            info = self.store.create("ptt")
        sid = info["id"]
        async with self.lock:
            assert self.llm is not None
            rec = SessionRecorder(req.remote or "?")
            rec.event({"type": "mode", "mode": "ptt"})
            await ws.send_json(
                {
                    "type": "session",
                    "id": sid,
                    "title": info["title"],
                    "resumed": resumed,
                }
            )

            async def on_event(ev: dict) -> None:
                rec.event(ev)
                if not ws.closed:
                    await ws.send_str(json.dumps(ev, ensure_ascii=False))

            async def on_audio(pcm: np.ndarray) -> None:
                i16 = (np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()
                rec.bot_audio(i16)
                if not ws.closed:
                    await ws.send_bytes(i16)

            # push-to-talk: the ASR/TTS bundles start on the first press and stay loaded between
            # spoken turns
            session = PttSession(
                self.cfg,
                self.llm,
                self.registry,
                on_event,
                on_audio,
                store=self.store,
                session_id=sid,
                memory=self.memory,
            )
            try:
                await session.start()
                await on_event({"type": "tools", "names": list(self.registry.tools)})
                async for msg in ws:
                    if msg.type == WSMsgType.BINARY:
                        rec.mic_audio(msg.data)
                        pcm = np.frombuffer(msg.data, "<i2").astype(np.float32) / 32768
                        await session.push_audio(pcm)
                    elif msg.type == WSMsgType.TEXT:
                        data = json.loads(msg.data)
                        if data.get("type") == "client_info":
                            rec.event(data)
                        elif data.get("type") in ("ptt_down", "ptt_up", "ptt_release"):
                            await session.control(data)
                        elif data.get("type") == "user_text" and isinstance(
                            data.get("text"), str
                        ):
                            await session.submit_text(data["text"][:4000])
            except Exception as e:
                log.exception("session failed")
                await on_event({"type": "error", "error": str(e)})
            finally:
                await session.close()
                rec.close()
                if self.memory:  # session over: write its turns in the background
                    asyncio.create_task(self.memory.flush())
        return ws

    # ------------------------------------------------------------ REST: sessions + memory
    async def api_sessions(self, _req: web.Request) -> web.Response:
        """List stored sessions.

        Args:
            _req: The HTTP request (unused).

        Returns:
            JSON list of stored sessions.
        """
        return web.json_response(self.store.list())

    async def api_session(self, req: web.Request) -> web.Response:
        """Get, rename (PATCH) or delete (DELETE) a stored session.

        Args:
            req: The HTTP request; `sid` in the path, and for PATCH a JSON body with `title`.

        Returns:
            JSON: `{"ok": true}` for DELETE, the renamed session for PATCH, else the session with
            its messages.

        Raises:
            web.HTTPNotFound: If the session does not exist.
        """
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
        """Return the recent system metrics history.

        Args:
            _req: The HTTP request (unused).

        Returns:
            JSON list of metrics samples (up to the last 2 minutes).
        """
        return web.json_response(list(self.sysmon.history))

    async def api_system_stream(self, req: web.Request) -> web.StreamResponse:
        """Server-Sent Events: one metrics sample per second."""
        resp = web.StreamResponse(
            headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}
        )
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

    # ------------------------------------------------------------ REST: LLM status
    async def api_llm(self, _req: web.Request) -> web.Response:
        """Report the LLM back-end and whether it answers.

        Args:
            _req: The HTTP request (unused).

        Returns:
            JSON with the LLM label, model, base URL and `ready` (whether /models returned 200).
        """
        ready = False
        try:
            assert self.llm is not None
            ready = (await self.llm.get("/models", timeout=3)).status_code == 200
        except Exception:
            pass
        return web.json_response(
            {
                "label": self.cfg.llm.label,
                "model": self.cfg.llm.model,
                "url": self.cfg.llm.base_url,
                "ready": ready,
            }
        )

    async def api_memories(self, req: web.Request) -> web.Response:
        """List memories, delete one (DELETE) or write queued turns now (POST).

        Args:
            req: The HTTP request; `mid` in the path for DELETE.

        Returns:
            JSON: an empty list when memory is disabled, `{"ok": true}` for DELETE, the flush
            events for POST, else all memories.
        """
        if not self.memory:
            return web.json_response([])
        if req.method == "DELETE":
            await self.memory.delete(req.match_info["mid"])
            return web.json_response({"ok": True})
        if req.method == "POST":  # write queued turns now
            return web.json_response({"events": await self.memory.flush()})
        return web.json_response(await self.memory.all())


def main() -> None:
    """Parse the command line and serve the voice interface over HTTP (and optionally HTTPS)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument(
        "--https-port",
        type=int,
        help="also serve HTTPS here (browsers allow the mic only on https/localhost)",
    )
    ap.add_argument("--tls-cert", help="PEM certificate for --https-port")
    ap.add_argument("--tls-key", help="PEM private key for --https-port")
    a = ap.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    cfg = load_config(a.config)
    host = a.host or cfg.server.host
    port = a.port or cfg.server.port
    app = App(cfg)
    web_app = web.Application()
    web_app.on_startup.append(app.startup)
    web_app.on_cleanup.append(app.cleanup)
    web_app.router.add_get("/", app.index)
    web_app.router.add_get("/ws", app.ws)
    web_app.router.add_get("/api/checks", app.api_checks)
    web_app.router.add_get("/api/ui", app.api_ui)
    web_app.router.add_get(r"/{sid:[0-9a-f]{12}}", app.index)  # deep link to a session
    web_app.router.add_get("/api/sessions", app.api_sessions)
    web_app.router.add_get("/api/system", app.api_system)
    web_app.router.add_get("/api/system/stream", app.api_system_stream)
    web_app.router.add_route("*", "/api/sessions/{sid}", app.api_session)
    web_app.router.add_get("/api/llm", app.api_llm)
    web_app.router.add_get("/api/memories", app.api_memories)
    web_app.router.add_post("/api/memories/flush", app.api_memories)
    web_app.router.add_delete("/api/memories/{mid}", app.api_memories)
    if not (a.https_port and a.tls_cert and a.tls_key):
        web.run_app(web_app, host=host, port=port)
        return
    ssl_ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ssl_ctx.load_cert_chain(a.tls_cert, a.tls_key)

    async def serve() -> None:
        runner = web.AppRunner(web_app)
        await runner.setup()
        await web.TCPSite(runner, host, port).start()
        await web.TCPSite(runner, host, a.https_port, ssl_context=ssl_ctx).start()
        log.info(
            "serving http://%s:%d and https://%s:%d", host, port, host, a.https_port
        )
        try:
            await asyncio.Event().wait()
        finally:
            await runner.cleanup()

    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
