# /// script
# requires-python = ">=3.10"
# dependencies = ["websockets>=13", "numpy"]
# ///
"""Full-duplex real-time probe for llama-omni-server's /backend WebSocket.

Feeds 1-second 16 kHz chunks (+ optional JPEG frame per chunk), one step at a
time, and reports per-step latency. A step must finish in < 1000 ms to keep up
with a live microphone. Received speech is written to --out (24 kHz WAV).

    uv run scripts/duplex_probe.py --url ws://127.0.0.1:9060/backend \
        --case third_party/llama.cpp-omni/tools/omni/assets/test_case/duplex_omni_test_case
"""
import argparse
import asyncio
import base64
import glob
import json
import os
import statistics
import time
import wave

import numpy as np
import websockets

OUT_SR = 24000


def load_chunk(path: str) -> np.ndarray:
    with wave.open(path) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1, path
        raw = w.readframes(w.getnframes())
        if w.getsampwidth() == 2:
            return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        return np.frombuffer(raw, dtype="<f4")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:9060/backend")
    ap.add_argument("--case", required=True, help="dir with *_NNNN.wav (+ .jpg) 1 s chunks")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--no-tts", action="store_true")
    ap.add_argument("--tail", type=int, default=4, help="seconds of silence appended")
    ap.add_argument("--system-prompt", default="")
    ap.add_argument("--out", default="logs/duplex_probe_out.wav")
    ap.add_argument("--repeat", type=int, default=1, help="loop the case N times")
    ap.add_argument("--sliding-window", default="", help="basic|context|turn (default: server off)")
    ap.add_argument("--tts-chunk", type=int, default=0, help="audio tokens per step (server default 26)")
    ap.add_argument("--tts-final", type=int, default=0, help="audio tokens for a turn's last step")
    ap.add_argument("--cfg", action="append", default=[], metavar="KEY=NUM",
                    help="extra session.init config (numbers), e.g. listen_prob_scale=0.8")
    ap.add_argument("--inject", action="append", default=[], metavar="STEP=TEXT",
                    help="prefill TEXT verbatim with step STEP (1-based); repeatable")
    args = ap.parse_args()

    injects = {}
    for spec in args.inject:
        k, _, v = spec.partition("=")
        injects[int(k)] = v.encode().decode("unicode_escape")
    wavs = sorted(glob.glob(os.path.join(args.case, "*.wav")))
    chunks = [(load_chunk(p), None if args.no_video else
               (p[:-4] + ".jpg" if os.path.exists(p[:-4] + ".jpg") else None)) for p in wavs]
    chunks = chunks * args.repeat
    chunks += [(np.zeros(16000, np.float32), None)] * args.tail

    audio_out: list[np.ndarray] = []
    t0 = time.perf_counter()
    first_audio_at = None

    async with websockets.connect(args.url, max_size=64 << 20, ping_interval=None) as ws:
        payload = {"mode": "full_duplex", "use_tts": not args.no_tts}
        if args.sliding_window:
            payload["config"] = {"sliding_window_mode": args.sliding_window,
                                 "sliding_window_high_water": 6000, "sliding_window_low_water": 4500}
        if args.tts_chunk or args.tts_final:
            payload.setdefault("config", {})
            if args.tts_chunk:
                payload["config"]["tts_max_tokens_per_chunk"] = args.tts_chunk
            if args.tts_final:
                payload["config"]["tts_final_max_tokens"] = args.tts_final
        for kv in args.cfg:
            k, _, v = kv.partition("=")
            payload.setdefault("config", {})[k] = float(v) if "." in v else int(v)
        if args.system_prompt:
            payload["system_prompt"] = args.system_prompt.encode().decode("unicode_escape")
        await ws.send(json.dumps({"type": "session.init", "payload": payload}))
        t_init = time.perf_counter()
        ev = json.loads(await ws.recv())
        print(f"init: {ev.get('type')} in {(time.perf_counter()-t_init)*1000:.0f} ms")
        if ev.get("type") != "session.created":
            print(ev)
            return

        sent_at: dict[int, float] = {}
        steps: dict[int, dict] = {}
        audio_t: list[tuple[float, float]] = []  # (arrival s, cumulative audio s)

        def step_of(ev) -> int:
            rid = ev.get("response_id") or ""
            return int(rid.rsplit("_", 1)[-1]) if rid.rsplit("_", 1)[-1].isdigit() else -1

        async def reader() -> None:
            nonlocal first_audio_at
            total_audio = 0.0
            async for raw in ws:
                now = time.perf_counter()
                ev = json.loads(raw)
                typ, n = ev.get("type"), step_of(ev)
                st = steps.setdefault(n, {"text": ""})
                if typ == "response.output.delta":
                    kind = ev.get("kind")
                    if kind == "text":
                        st["text"] += ev.get("text", "")
                    elif kind == "audio":
                        pcm = np.frombuffer(base64.b64decode(ev.get("audio", "")), dtype="<f4")
                        audio_out.append(pcm)
                        total_audio += len(pcm) / OUT_SR
                        audio_t.append((now - t0, total_audio))
                        if first_audio_at is None:
                            first_audio_at = now - t0
                    elif kind == "listen":
                        st.setdefault("end", ("listen", now))
                elif typ == "response.done":
                    st.setdefault("end", ("speak", now))
                elif typ in ("error", "session.closed"):
                    print("server:", ev)
                    return

        rtask = asyncio.create_task(reader())
        t0 = time.perf_counter()
        for i, (pcm, jpg) in enumerate(chunks):
            inp = {"audio_base64": base64.b64encode(pcm.astype("<f4").tobytes()).decode()}
            if jpg:
                inp["video_frames"] = [base64.b64encode(open(jpg, "rb").read()).decode()]
            if (i + 1) in injects:
                inp["text"] = injects[i + 1]
            # real-time pacing: chunk i is "available" from the mic at t0 + (i+1) s
            await asyncio.sleep(max(0.0, t0 + (i + 1) - time.perf_counter()))
            sent_at[i + 1] = time.perf_counter()
            await ws.send(json.dumps({"type": "input.append", "input": inp}))
        await asyncio.sleep(6)  # drain trailing speech
        rtask.cancel()

    lat = []
    for n in sorted(sent_at):
        st = steps.get(n, {})
        end = st.get("end")
        ms = (end[1] - sent_at[n]) * 1000 if end else None
        if ms is not None:
            lat.append(ms)
        mark = "  ← injected" if n in injects else ""
        print(f"step {n:02d}  {'%7.0f ms' % ms if ms is not None else '      -   '}  "
              f"{end[0] if end else '-':6s} {st.get('text','')!r}{'  ⚠ >1s' if ms and ms > 1000 else ''}{mark}")
    if lat:
        s_ = sorted(lat)
        print(f"\nsteps with end event={len(lat)}/{len(sent_at)}  p50={statistics.median(s_):.0f} ms  "
              f"p90={s_[max(0, int(len(s_)*0.9)-1)]:.0f} ms  max={max(s_):.0f} ms  over-1s={sum(x > 1000 for x in s_)}")
    if audio_t:
        # Playback underrun check per spoken segment (a gap > 1.5 s between chunks starts a new one):
        # playback of a segment starts at its first chunk; audio needed by time t is
        # (t - seg_start); audio received in the segment must stay ahead of that.
        worst, seg_start, seg_base, prev_t, prev_cum = 1e9, None, 0.0, None, 0.0
        for t, cum in audio_t:
            if prev_t is None or t - prev_t > 1.5:
                seg_start, seg_base = t, prev_cum
            worst = min(worst, (cum - seg_base) - (t - seg_start))
            prev_t, prev_cum = t, cum
        print(f"audio buffer headroom (worst, per segment): {worst*1000:.0f} ms "
              f"({'OK' if worst > -0.05 else 'UNDERRUN — playback would stutter'})")
    if audio_out:
        a = np.concatenate(audio_out)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with wave.open(args.out, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(OUT_SR)
            w.writeframes((np.clip(a, -1, 1) * 32767).astype("<i2").tobytes())
        print(f"speech out: {len(a)/OUT_SR:.1f} s -> {args.out}  first audio at {first_audio_at:.1f} s")


if __name__ == "__main__":
    asyncio.run(main())
