#!/usr/bin/env python3
"""Drive the running voice runtime over its WebSocket with a recorded utterance (no browser). Owner: devops.
Used by the offline check and as a BU acceptance smoke test.

    .venv/bin/python scripts/speech/ws_case.py --wav logs/cases/weather_browser.wav --mode cascade [--text "typed q"]
        [--url ws://127.0.0.1:8765/ws] [--wait 40] [--keep]

Streams 16 kHz int16 100 ms frames at real time (+3 s silence), optionally submits a typed question, collects events
until `turn_latency` (text/cascade) or --wait seconds, counts TTS audio bytes, prints one JSON summary and exits 0 if
a transcript and a reply (text/cascade: assistant_text; duplex: any audio) arrived and no `error` event was seen.
Unless --keep, the stored session is deleted afterwards via REST (DELETE /api/sessions/<id>).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import wave

import aiohttp
import numpy as np


def load(p: str) -> np.ndarray:
    with wave.open(p) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(1)
        sr = w.getframerate()
    if sr != 16000:
        n = int(len(x) * 16000 / sr)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x


async def run(a) -> dict:
    out = {"mode": a.mode, "events": {}, "errors": [], "user_text": [], "assistant_text": [], "tool_results": [],
           "audio_bytes": 0, "turn_latency": None, "session": None}
    done = asyncio.Event()
    t0 = time.time()
    async with aiohttp.ClientSession() as http:
        async with http.ws_connect(f"{a.url}?mode={a.mode}", max_msg_size=16 << 20, heartbeat=None) as ws:
            async def reader():
                async for m in ws:
                    if m.type == aiohttp.WSMsgType.BINARY:
                        out["audio_bytes"] += len(m.data)
                        out.setdefault("first_audio_s", round(time.time() - t0, 3))
                        continue
                    if m.type != aiohttp.WSMsgType.TEXT:
                        continue
                    ev = json.loads(m.data)
                    typ = ev.get("type", "?")
                    out["events"][typ] = out["events"].get(typ, 0) + 1
                    if typ == "session":
                        out["session"] = ev.get("id")
                    elif typ == "error":
                        out["errors"].append(ev.get("error"))
                    elif typ == "user_text":
                        out["user_text"].append(ev.get("text"))
                    elif typ == "assistant_text":
                        out["assistant_text"].append(ev.get("text"))
                    elif typ == "tool_result":
                        out["tool_results"].append({k: str(v)[:200] for k, v in ev.items() if k != "type"})
                    elif typ == "turn_latency":
                        out["turn_latency"] = ev
                        done.set()
            rt = asyncio.create_task(reader())
            x = np.concatenate([load(a.wav), np.zeros(3 * 16000, np.float32)]) if a.wav else np.zeros(16000, np.float32)
            i16 = (np.clip(x, -1, 1) * 32767).astype("<i2")
            ts = time.perf_counter()
            for k, i in enumerate(range(0, len(i16), 1600)):
                d = ts + k * 0.1 - time.perf_counter()
                if d > 0:
                    await asyncio.sleep(d)
                await ws.send_bytes(i16[i:i + 1600].tobytes())
            if a.text:
                await ws.send_str(json.dumps({"type": "user_text", "text": a.text}))
            try:
                await asyncio.wait_for(done.wait(), a.wait)
            except asyncio.TimeoutError:
                pass
            if a.mode in ("text", "cascade"):
                await asyncio.sleep(2)               # trailing TTS audio
            await ws.close()
            rt.cancel()
        if out["session"] and not a.keep:
            base = a.url.replace("ws://", "http://").rsplit("/ws", 1)[0]
            try:
                async with http.delete(f"{base}/api/sessions/{out['session']}") as r:
                    out["session_deleted"] = r.status
            except Exception as e:
                out["session_deleted"] = repr(e)
    out["elapsed_s"] = round(time.time() - t0, 2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wav")
    ap.add_argument("--text")
    ap.add_argument("--mode", default="cascade", choices=["duplex", "text", "cascade"])
    ap.add_argument("--url", default="ws://127.0.0.1:8765/ws")
    ap.add_argument("--wait", type=float, default=40)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    out = asyncio.run(run(a))
    ok = bool(out["user_text"]) and not out["errors"] and (
        bool(out["assistant_text"]) if a.mode in ("text", "cascade") else out["audio_bytes"] > 0)
    if a.mode == "cascade":
        ok = ok and out["audio_bytes"] > 0
    out["ok"] = ok
    print(json.dumps(out, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
