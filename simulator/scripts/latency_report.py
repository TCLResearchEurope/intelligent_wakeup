"""Per-turn latency of a recorded browser session (logs/sessions/<stamp>.*) + omni-server log.

    uv run scripts/latency_report.py [logs/sessions/<stamp>.jsonl] [--omni-log logs/omni-server.log]

Timeline sources, all mapped to the session's "wall" clock (seconds since connect):
  speech end      -mic.wav energy (the browser streams in real time from "ready" on)
  ASR / router    .jsonl events
  model speaks    omni log "llm decode ... listen=0" (first speak step after the user stops)
  audio ready     omni log "T2W ... wav_N.wav" (first synthesized chunk of that reply)
The omni log's clock is aligned via its "[prof] encoder index=N" lines: chunk N is complete,
and sent, N seconds after "ready".
"""
import argparse
import glob
import json
import re
import statistics
import wave
from datetime import datetime

import numpy as np

TS = re.compile(r"^(\d\d):(\d\d):(\d\d)\.(\d{3}) ")


def secs(line):
    m = TS.match(line)
    if not m:
        return None
    h, mi, s, ms = map(int, m.groups())
    return h * 3600 + mi * 60 + s + ms / 1000


def speech_segments(path, thr_db=-38, min_gap=0.7, min_len=0.25):
    with wave.open(path) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    hop = int(0.02 * sr)
    n = len(x) // hop
    db = 20 * np.log10(np.sqrt(np.mean(x[:n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-9)
    active = db > thr_db
    segs, start, last = [], None, None
    for i, a in enumerate(active):
        t = i * hop / sr
        if a:
            if start is None:
                start = t
            last = t + hop / sr
        elif start is not None and t - last > min_gap:
            if last - start >= min_len:
                segs.append((start, last))
            start = None
    if start is not None and last - start >= min_len:
        segs.append((start, last))
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", nargs="?")
    ap.add_argument("--omni-log", default="logs/omni-server.log")
    ap.add_argument("--steps", action="store_true", help="print every duplex step decision")
    a = ap.parse_args()
    path = a.jsonl or sorted(glob.glob("logs/sessions/*.jsonl"))[-1]
    base = path[:-6]
    evs = [json.loads(l) for l in open(path)]
    if any(e.get("type") == "mode" and e.get("mode") in ("text", "cascade") for e in evs):
        return text_mode_report(path, evs)
    ready = next(e for e in evs if e["type"] == "ready")
    sid, w_ready = ready["session_id"], ready["wall"]

    # omni log lines for this session
    lines, on = [], False
    for l in open(a.omni_log, errors="replace"):
        if sid in l and "activated" in l:
            on = True
        elif on and sid in l and "disconnected" in l:
            break
        elif on:
            lines.append(l)
    # clock alignment: abs(encoder index N) ~= abs_ready + N + encode time
    offs = []
    for l in lines:
        m = re.search(r"\[prof\] encoder index=(\d+) .*wall=([\d.]+)ms", l)
        if m and secs(l) is not None:
            offs.append(secs(l) - (int(m.group(1)) + float(m.group(2)) / 1000))
    abs_ready = statistics.median(offs)
    to_wall = lambda l: secs(l) - abs_ready + w_ready
    speak = [to_wall(l) for l in lines if "llm decode" in l and "listen=0" in l and secs(l)]
    t2w = [(to_wall(l), l) for l in lines if "T2W" in l and ".wav |" in l and secs(l)]
    t2w_t = [t for t, _ in t2w]   # wav_N numbering does not restart per reply

    if a.steps:
        for l in lines:
            if ("llm decode" in l or "T2W" in l) and secs(l):
                print(f"  {to_wall(l):7.2f}s  {l[13:110].strip()}")
    segs = [(s + w_ready, e + w_ready) for s, e in speech_segments(base + "-mic.wav")]
    users = [e for e in evs if e["type"] == "user_text"]
    routers = [e for e in evs if e["type"] == "router_decision"]
    injects = [e for e in evs if e["type"] == "injected"]

    print(f"session {path}  ({len(segs)} speech segments, {len(users)} utterances)\n")
    print(f"{'speech end':>10} {'ASR text':>9} {'router':>8} {'inject':>8} {'model speaks':>13} "
          f"{'1st audio':>10}  utterance")
    rows = []
    for i, (s, e) in enumerate(segs):
        nxt = segs[i + 1][0] if i + 1 < len(segs) else 1e9
        u = next((x for x in users if e - 0.3 <= x["wall"] <= e + 3.0), None)
        r = next((x for x in routers if u and x["utterance"] == u["text"] and x["wall"] >= u["wall"]), None)
        inj = next((x for x in injects if r and r["tool_calls"] and x["wall"] >= r["wall"]), None)
        sp = next((t for t in speak if e - 0.5 <= t < nxt + 0.5), None)
        au = next((t for t in t2w_t if sp is not None and t >= sp - 0.05), None)
        d = lambda t: f"{t - e:+.2f}" if t is not None else "-"
        rows.append((e, u, r, inj, sp, au))
        print(f"{e:9.1f}s {d(u['wall'] if u else None):>9} {d(r['wall'] if r else None):>8} "
              f"{d(inj['wall'] if inj else None):>8} {d(sp):>13} {d(au):>10}  "
              f"{(u['text'] if u else '')[:50]}"
              + (f"  [{', '.join(c['name'] for c in r['tool_calls'])}]" if r and r["tool_calls"] else ""))

    def stat(name, vals):
        vals = [v for v in vals if v is not None]
        if vals:
            print(f"  {name:<34} n={len(vals):2d}  median {statistics.median(vals):5.2f}s  "
                  f"min {min(vals):5.2f}s  max {max(vals):5.2f}s")

    print("\nrelative to the end of user speech:")
    stat("ASR transcript ready", [u["wall"] - e for e, u, *_ in rows if u])
    stat("router decision", [r["wall"] - e for e, u, r, *_ in rows if r])
    stat("router LLM call itself", [r["ms"] / 1000 for *_, r, _, _, _ in [(0, 0, r, 0, 0, 0) for r in routers]])
    stat("tool result injected", [i["wall"] - e for e, u, r, i, *_ in rows if i])
    stat("model starts speaking (text)", [sp - e for e, u, r, i, sp, au in rows if sp])
    stat("first audio chunk synthesized", [au - e for e, u, r, i, sp, au in rows if au])


def text_mode_report(path, evs):
    """Text mode (Voxtral -> Qwen) logs its own per-turn latency, relative to end of speech."""
    print(f"session {path}  (text mode: Voxtral STT -> Qwen3.8)\n")
    print(f"{'transcript':>10} {'1st token':>10} {'1st audio':>10} {'done':>7}  utterance")
    user, rows = None, []
    for e in evs:
        if e["type"] == "user_text":
            user = e["text"]
        elif e["type"] == "turn_latency":
            rows.append(e)
            fa = f"{e['first_audio']:9.2f}s" if "first_audio" in e else f"{'-':>10}"
            print(f"{e['stt_final']:9.2f}s {e['first_token']:9.2f}s {fa} {e['done']:6.2f}s  {(user or '')[:60]}")
    for k, name in (("stt_final", "final transcript"), ("first_token", "first reply token"),
                    ("first_audio", "first audio (TTS)"), ("done", "reply text complete")):
        v = [r[k] for r in rows if k in r]
        if v:
            print(f"  {name:<20} median {statistics.median(v):5.2f}s  min {min(v):5.2f}s  max {max(v):5.2f}s")


if __name__ == "__main__":
    main()
