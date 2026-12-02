"""End-to-end run of the full runtime on a recorded case (no browser).

Streams the case's 16 kHz chunks as 100 ms "mic" frames at real-time pace through
VoiceSession (duplex model + ASR + router + tools) and prints a timeline.

    uv run scripts/e2e_case.py --case logs/cases/weather [--config config.toml]
"""
import argparse
import asyncio
import glob
import json
import os
import sys
import time
import wave

import httpx
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voice_runtime.asr import StreamingAsr  # noqa: E402
from voice_runtime.config import load_config  # noqa: E402
from voice_runtime.session import VoiceSession  # noqa: E402
from voice_runtime.tools import McpTools, ToolRegistry, builtin_tools  # noqa: E402

FRAME = 1600  # 100 ms


def load_case(path: str) -> np.ndarray:
    out = []
    for f in sorted(glob.glob(os.path.join(path, "*.wav"))):
        with wave.open(f) as w:
            out.append(np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768)
    return np.concatenate(out)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--config")
    ap.add_argument("--tail", type=float, default=6.0, help="extra seconds of silence")
    ap.add_argument("--out", default="logs/e2e_out.wav")
    a = ap.parse_args()

    cfg = load_config(a.config)
    audio = np.concatenate([load_case(a.case), np.zeros(int(a.tail * 16000), np.float32)])
    speech: list[np.ndarray] = []
    t_audio: list[float] = []

    def on_event(ev: dict) -> None:
        if ev["type"] == "assistant_delta":
            return
        body = {k: v for k, v in ev.items() if k not in ("type", "t")}
        print(f"{ev['t']:6.2f}s  {ev['type']:<20} {json.dumps(body, ensure_ascii=False)[:230]}")

    def on_audio(pcm: np.ndarray) -> None:
        speech.append(pcm)
        t_audio.append(time.perf_counter())

    async with httpx.AsyncClient(base_url=cfg.llm.base_url, timeout=cfg.llm.timeout_s) as llm:
        reg = ToolRegistry()
        for t in builtin_tools(cfg, llm):
            reg.add(t)
        mcp = McpTools()
        for t in await mcp.start(cfg.mcp_servers):
            reg.add(t)
        print("tools:", ", ".join(reg.tools))
        asr = StreamingAsr(cfg.asr)
        s = VoiceSession(cfg, reg, llm, asr, on_event, on_audio)
        await s.start()
        t0 = time.perf_counter()
        for i in range(0, len(audio), FRAME):
            await asyncio.sleep(max(0.0, t0 + i / 16000 - time.perf_counter()))
            await s.push_audio(audio[i:i + FRAME])
        await asyncio.sleep(3)
        await s.router.drain()
        await s.close()
        await mcp.close()

    if speech:
        x = np.concatenate(speech)
        with wave.open(a.out, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
        print(f"speech: {len(x)/24000:.1f} s -> {a.out}")


if __name__ == "__main__":
    asyncio.run(main())
