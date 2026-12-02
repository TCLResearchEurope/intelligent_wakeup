"""Scenario runner: a scripted, headless "user" for the voice runtime's /ws (like the browser).

    uv run python speech_eval/product/runner.py --url ws://127.0.0.1:8766/ws --mode cascade \
        --out /srv/llm/benchmarks/speech/product/runs/<tag> [--only en_time,...] [--typed] [--mute]

Per scenario: a new session; mic audio streamed in real time as 100 ms Int16 frames from
"ready" on. The runner plays the assistant like the web client does (queue at
max(now + 50 ms, end of queued audio), drop the queue on `audio_flush`), and builds:
  mic.wav   16 kHz: exactly what was sent (user turns + noise bed + simulated echo)
  play.wav  24 kHz: what the user would have heard (playback timeline, flushes applied)
  events.jsonl  every server event + "_audio" arrivals, `rx` = seconds since ready
  meta.json scenario, turn marks (user speech start/end, ground truth), flush times
Conditions (scenarios.json): noise bed (SNR vs. the turn's speech, or absolute dBFS), echo
(playback -> mic leak with delay + reverb, no echo cancellation), --mute = the web UI's
"Mute mic while assistant speaks" (sends zeros while audio is playing). --typed sends each turn
as typed text instead of audio (reference answers of the main LLM in text mode).
"""
import argparse
import asyncio
import json
import os
import time
import wave

import numpy as np
import websockets

SR, OSR, FRAME = 16000, 24000, 1600
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = "/srv/llm/benchmarks/speech/product"
QUIET_S = 3.5          # assistant considered done after this much playback silence
REPLY_TIMEOUT_S = 35   # ... or this long after the user stopped
MAX_SCENARIO_S = 150


def read16(path: str) -> np.ndarray:
    with wave.open(path) as w:
        assert w.getframerate() == SR
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def write(path: str, x: np.ndarray, sr: int) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def speech_bounds(x: np.ndarray, rel_db: float = -35) -> tuple[float, float]:
    hop = 160
    n = len(x) // hop
    db = 20 * np.log10(np.sqrt(np.mean(x[:n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-9)
    idx = np.where(db > db.max() + rel_db)[0]
    return idx[0] * hop / SR, (idx[-1] + 1) * hop / SR


def rir(rt60: float, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(rt60 * SR)
    h = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / SR / rt60)
    h[0] = 1 / 0.3
    return (h / np.sqrt(np.sum(h ** 2))).astype(np.float32)


class Player:
    """Mirror of the web client's playback queue, on the runner's clock (seconds since ready)."""

    def __init__(self, total_s: float):
        self.end = 0.0
        self.segs: list[list] = []         # [start_s, pcm24k, cut_at_s or None]
        self.flushes: list[float] = []
        self.play16 = np.zeros(int(total_s * SR) + SR, np.float32)   # for the echo path
        self.last_rx = -1.0

    def add(self, now: float, pcm: np.ndarray) -> float:
        at = max(now + 0.05, self.end)
        self.end = at + len(pcm) / OSR
        self.segs.append([at, pcm, None])
        self.last_rx = now
        i = int(at * SR)
        y = np.interp(np.arange(0, len(pcm), OSR / SR), np.arange(len(pcm)), pcm).astype(np.float32)
        j = min(len(self.play16), i + len(y))
        if i < j:
            self.play16[i:j] += y[: j - i]
        return at

    def flush(self, now: float) -> None:
        self.flushes.append(now)
        for s in self.segs:
            if s[2] is None and s[0] + len(s[1]) / OSR > now:
                s[2] = max(now, s[0])
        self.play16[int(now * SR):] = 0
        self.end = 0.0

    def playing(self, now: float) -> bool:
        return bool(now < self.end)

    def render(self, total_s: float) -> np.ndarray:
        out = np.zeros(int(total_s * OSR) + OSR, np.float32)
        for at, pcm, cut in self.segs:
            n = len(pcm) if cut is None else max(0, int((cut - at) * OSR))
            i = int(at * OSR)
            n = min(n, len(out) - i)
            if n > 0:
                out[i:i + n] += pcm[:n]
        return out


async def run_scenario(sc: dict, a, outdir: str) -> dict:
    os.makedirs(outdir, exist_ok=True)
    cond = sc.get("condition") or {}
    turns = []
    for k, t in enumerate(sc["turns"]):
        x = read16(f"{DATA}/inputs/{sc['id']}/turn{k}.wav")
        s0, s1 = speech_bounds(x)
        turns.append({**t, "audio": x, "s0": s0, "s1": s1,
                      "text": " ".join(p["text"] for p in t["parts"] if "text" in p)})
    total = MAX_SCENARIO_S + 10
    mic = np.zeros(int(total * SR), np.float32)
    noise = None
    if cond.get("noise"):
        nb = read16(f"{DATA}/noise/{cond['noise']['file']}.wav")
        nb = nb / (np.sqrt(np.mean(nb ** 2)) + 1e-9)            # unit RMS
        if "level_dbfs" in cond["noise"]:
            g = 10 ** (cond["noise"]["level_dbfs"] / 20)
        else:   # SNR vs. the active speech RMS of the first turn
            x = turns[0]["audio"]
            sp = x[int(turns[0]["s0"] * SR):int(turns[0]["s1"] * SR)]
            g = np.sqrt(np.mean(sp ** 2)) / 10 ** (cond["noise"]["snr_db"] / 20)
        noise = np.resize(nb * g, len(mic)).astype(np.float32)
    echo = cond.get("echo")
    h = rir(echo.get("rt60", 0.4)) * 10 ** (echo["gain_db"] / 20) if echo else None
    ed = int(echo.get("delay_ms", 40) * SR / 1000) if echo else 0

    events: list[dict] = []
    player = Player(total)
    marks: list[dict] = []
    state = {"ready": None, "turn_lat": 0, "user_text": 0, "last_tool": -1.0, "tool_calls": 0, "tool_results": 0}
    url = f"{a.url}?mode={a.mode}"
    t_ready = None
    async with websockets.connect(url, max_size=64 << 20, ping_interval=None) as ws:
        async def reader():
            nonlocal t_ready
            async for m in ws:
                now = time.perf_counter() - t_ready if t_ready else -1.0
                if isinstance(m, bytes):
                    pcm = np.frombuffer(m, "<i2").astype(np.float32) / 32768
                    at = player.add(max(now, 0.0), pcm)
                    events.append({"type": "_audio", "rx": round(now, 3), "at": round(at, 3),
                                   "dur": round(len(pcm) / OSR, 3)})
                    continue
                ev = json.loads(m)
                if ev.get("type") == "ready" and t_ready is None:
                    t_ready = time.perf_counter()
                    now = 0.0
                if ev.get("type") == "audio_flush":
                    player.flush(now)
                if ev.get("type") == "turn_latency":
                    state["turn_lat"] += 1
                if ev.get("type") == "user_text" and not ev.get("typed"):
                    state["user_text"] += 1
                if ev.get("type") == "router_decision":
                    state["tool_calls"] += len(ev.get("tool_calls") or [])
                if ev.get("type") == "tool_result":
                    state["tool_results"] += 1
                    state["last_tool"] = now
                if ev.get("type") != "assistant_delta" or a.keep_deltas:
                    events.append({"rx": round(now, 3), **ev})
                elif ev.get("type") == "assistant_delta":
                    events.append({"rx": round(now, 3), "type": "assistant_delta", "n": len(ev.get("text", ""))})

        rtask = asyncio.create_task(reader())
        t_wait = time.perf_counter()
        while t_ready is None:
            if time.perf_counter() - t_wait > 120:
                raise RuntimeError("no ready event")
            await asyncio.sleep(0.02)
        k = 0                       # next turn to start
        cur_end = None              # session time the current/last user turn's speech ends
        first_play_after = None     # first playback start after the last user turn ended
        done_at = None
        i = 0                       # frames sent
        duration = cond.get("duration")
        while True:
            now = i * FRAME / SR
            await asyncio.sleep(max(0.0, t_ready + now - time.perf_counter()))
            # ---- scheduling
            if cur_end is not None:     # recomputed: audio queued before a flush does not count
                st = [s[0] for s in player.segs if s[0] >= cur_end - 0.2 and (s[2] is None or s[2] > s[0])]
                if st:
                    first_play_after = min(st)
            reply_done = False
            if cur_end is not None and now > cur_end:
                if a.mode == "text" or a.typed:
                    reply_done = state["turn_lat"] >= len(marks) or now - cur_end > REPLY_TIMEOUT_S
                else:
                    quiet = not player.playing(now) and (player.last_rx < 0 or now - player.last_rx > QUIET_S) \
                        and now - max(player.end, cur_end) > QUIET_S
                    if a.mode == "cascade":   # a reply is over when its turn_latency event came
                        quiet = quiet and state["turn_lat"] >= max(1, state["user_text"])
                    else:                     # duplex: no tool still running, result spoken
                        quiet = quiet and state["tool_results"] >= state["tool_calls"] \
                            and now - state["last_tool"] > QUIET_S
                    reply_done = (quiet and first_play_after is not None) or now - cur_end > REPLY_TIMEOUT_S
            start_now = False
            if k < len(turns):
                tr = turns[k]["trigger"]
                if tr["type"] == "start":
                    start_now = now >= tr["delay"]
                elif tr["type"] == "after_reply":
                    start_now = reply_done
                elif tr["type"] == "barge":
                    start_now = (first_play_after is not None and now >= first_play_after + tr["delay"]) \
                        or (reply_done)
            if start_now:
                t = turns[k]
                pos = i * FRAME
                if a.typed:
                    await ws.send(json.dumps({"type": "user_text", "text": t["text"]}))
                    t0s, t1s = now, now
                else:
                    seg = t["audio"][: len(mic) - pos]
                    mic[pos:pos + len(seg)] += seg
                    t0s, t1s = now + t["s0"], now + t["s1"]
                marks.append({"turn": k, "text": t["text"], "start": round(t0s, 3), "end": round(t1s, 3),
                              "trigger": t["trigger"], "playing_at_start": bool(player.playing(t0s)),
                              "expect": t.get("expect", {})})
                cur_end, first_play_after = t1s, None
                k += 1
            if k >= len(turns):
                if duration:
                    if now >= duration:
                        break
                elif reply_done:
                    done_at = done_at or now
                    if now - done_at > 1.0:
                        break
            if now > MAX_SCENARIO_S:
                break
            # ---- mic frame
            frame = mic[i * FRAME:(i + 1) * FRAME].copy()
            if noise is not None:
                frame += noise[i * FRAME:(i + 1) * FRAME]
            if h is not None:
                a0 = i * FRAME - ed - len(h) + 1
                src = player.play16[max(0, a0):(i + 1) * FRAME - ed]
                if len(src) and np.any(src):
                    y = np.convolve(src, h)[: len(src)]
                    frame += y[-FRAME:] if len(y) >= FRAME else np.pad(y, (FRAME - len(y), 0))
            if a.mute and player.playing(now):
                frame = np.zeros(FRAME, np.float32)
            mic[i * FRAME:(i + 1) * FRAME] = frame
            await ws.send((np.clip(frame, -1, 1) * 32767).astype("<i2").tobytes())
            i += 1
        await asyncio.sleep(0.5)
        await ws.close()
        rtask.cancel()
    t_end = i * FRAME / SR
    write(f"{outdir}/mic.wav", mic[: i * FRAME], SR)
    write(f"{outdir}/play.wav", player.render(t_end + 2)[: int((t_end + 2) * OSR)], OSR)
    with open(f"{outdir}/events.jsonl", "w") as f:
        for ev in events:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
    meta = {"id": sc["id"], "mode": a.mode, "typed": a.typed, "mute": a.mute, "lang": sc["lang"],
            "category": sc["category"], "condition": cond, "turns": marks, "flushes": player.flushes,
            "duration": round(t_end, 2), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(f"{outdir}/meta.json", "w"), ensure_ascii=False, indent=1)
    return meta


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8766/ws")
    ap.add_argument("--mode", required=True, choices=["text", "cascade", "duplex"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--skip", default="")
    ap.add_argument("--typed", action="store_true")
    ap.add_argument("--mute", action="store_true")
    ap.add_argument("--keep-deltas", action="store_true")
    a = ap.parse_args()
    spec = json.load(open(f"{HERE}/scenarios.json"))["scenarios"]
    only = [s for s in a.only.split(",") if s]
    skip = set(s for s in a.skip.split(",") if s)
    for sc in spec:
        if (only and sc["id"] not in only) or sc["id"] in skip:
            continue
        if a.typed and not sc["turns"]:
            continue
        t = time.perf_counter()
        try:
            meta = await run_scenario(sc, a, f"{a.out}/{sc['id']}")
            print(f"{sc['id']}: {len(meta['turns'])} turns, {meta['duration']} s "
                  f"(wall {time.perf_counter() - t:.0f} s)", flush=True)
        except Exception as e:
            print(f"{sc['id']}: FAILED {type(e).__name__}: {e}", flush=True)
        await asyncio.sleep(2.0)     # server: give the closed session a moment


if __name__ == "__main__":
    asyncio.run(main())
