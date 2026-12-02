#!/usr/bin/env python3
"""Continuous speech workload: streaming ASR (VAD -> utterance decode) + TTS of every transcript.
Owner: devops. Used for (a) the contention study (as a standard speech load) and (b) the soak test.

    uv run python speech_eval/soak/speech_loop.py --audio <wav or dir or .txt list> --duration 7200 \
        --asr parakeet --asr-threads 8 --tts kokoro --tts-threads 4 --pace realtime --out soak.jsonl

Audio is fed in 100 ms chunks, either at real time (--pace realtime: the deployed situation, one user
talking continuously) or as fast as possible (--pace max: worst-case CPU pressure). Files are looped until
--duration. Per utterance it writes one JSON line:
  asr_lat_s   = wall time from when the VAD-end sample was fed to the final transcript (includes the
                VAD's min-silence wait of config.asr.min_silence_s, as in the runtime)
  asr_dec_s   = recognizer compute time for the utterance; asr_rtf = asr_dec_s / utterance duration
  tts_ttfa_s  = text ready -> first sentence synthesized; tts_rtf = synth time / audio duration
plus `rss_gib` of this process, queue depth and errors. Every --status-every seconds a `status` line.
ASR engines: parakeet (voice_runtime StreamingAsr recognizer, CPU), http (POST wav to an OpenAI-compatible
/v1/audio/transcriptions URL, e.g. FastFlowLM whisper on the NPU or gufo's Qwen3-ASR), none.
ws-voxtral / ws-parakeet: stream the audio in real time to the RUNNING voice runtime (?asr_only=1 session;
Voxtral on the GPU in the stt_worker, or the runtime's own Parakeet) and take its user_text events
(asr_lat_s = the server's stt_ms: end of speech -> transcript). TTS-only: --asr none --tts-text lines.txt.
TTS engines: kokoro (voice_runtime KokoroTts via kokoro-onnx, CPU), none.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import queue
import re
import signal
import sys
import threading
import time
import traceback
import urllib.request
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SR = 16000
CHUNK = 1600


def load_wav(p: Path) -> np.ndarray:
    with wave.open(str(p)) as w:
        assert w.getsampwidth() == 2, p
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(1)
        if w.getframerate() != SR:
            n = int(len(x) * SR / w.getframerate())
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x


def audio_files(spec: str) -> list[Path]:
    p = Path(spec)
    if p.is_dir():
        return sorted(p.rglob("*.wav"))
    if p.suffix in (".txt", ".list"):
        return [Path(l.strip()) for l in p.read_text().splitlines() if l.strip()]
    return [p]


def rss_gib() -> float:
    for l in open("/proc/self/status"):
        if l.startswith("VmRSS"):
            return int(l.split()[1]) / (1 << 20)
    return 0.0


def to_wav_bytes(x: np.ndarray) -> bytes:
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return b.getvalue()


class WsAsr:
    """Real-time streaming client of the voice runtime's /ws?asr_only=1 (one thread with its own event loop)."""

    def __init__(self, url: str, mode: str, on_text, on_error):
        self.url = f"{url}{'&' if '?' in url else '?'}mode={mode}&asr_only=1"
        self.q: queue.Queue = queue.Queue()
        self.on_text, self.on_error = on_text, on_error
        self.ready = threading.Event()
        self.th = threading.Thread(target=lambda: __import__("asyncio").run(self._run()), daemon=True)
        self.th.start()
        if not self.ready.wait(300):
            raise RuntimeError("voice runtime did not send ready")

    async def _run(self):
        import asyncio
        import aiohttp
        try:
            async with aiohttp.ClientSession() as http:
                async with http.ws_connect(self.url, max_msg_size=8 << 20, heartbeat=None) as ws:
                    async def reader():
                        async for msg in ws:
                            if msg.type != aiohttp.WSMsgType.TEXT:
                                continue
                            ev = json.loads(msg.data)
                            if ev.get("type") == "ready":
                                self.ready.set()
                            elif ev.get("type") == "error":
                                self.on_error(ev.get("error", "?"))
                                self.ready.set()
                            elif ev.get("type") == "user_text" and not ev.get("typed"):
                                self.on_text(ev, time.time())
                    rt = asyncio.create_task(reader())
                    while True:
                        c = await asyncio.to_thread(self.q.get)
                        if c is None:
                            break
                        await ws.send_bytes((np.clip(c, -1, 1) * 32767).astype("<i2").tobytes())
                    await asyncio.sleep(2.0)
                    await ws.close()
                    rt.cancel()
        except Exception as e:
            self.on_error(repr(e)[:300])
            self.ready.set()

    def feed(self, c: np.ndarray) -> None:
        self.q.put(c)

    def close(self) -> None:
        self.q.put(None)
        self.th.join(timeout=10)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--duration", type=float, default=600)
    ap.add_argument("--pace", choices=["realtime", "max"], default="realtime")
    ap.add_argument("--asr", choices=["parakeet", "sherpa", "http", "ws-voxtral", "ws-parakeet", "none"], default="parakeet")
    ap.add_argument("--sherpa-dir", help="--asr sherpa: k2-fsa model dir (built by aibox-speech-bench build_sherpa)")
    ap.add_argument("--sherpa-kind", default="sense_voice", help="qwen3_asr | sense_voice | paraformer | nemo_transducer | ...")
    ap.add_argument("--ws-url", default="ws://127.0.0.1:8765/ws", help="running voice runtime (asr_only session)")
    ap.add_argument("--tts-text", help="with --asr none: loop TTS over these lines (one sentence/paragraph per line)")
    ap.add_argument("--asr-threads", type=int, default=8)
    ap.add_argument("--asr-url", default="http://127.0.0.1:52625/v1/audio/transcriptions")
    ap.add_argument("--asr-model", default="whisper-v3:turbo")
    ap.add_argument("--tts", choices=["kokoro", "none"], default="kokoro")
    ap.add_argument("--tts-threads", type=int, default=4)
    ap.add_argument("--tts-replies", help="jsonl/txt of assistant replies: after each utterance speak the next reply "
                    "(round robin) instead of echoing the transcript - a realistic assistant duty cycle")
    ap.add_argument("--tts-max-chars", type=int, default=300, help="truncate very long transcripts for TTS")
    ap.add_argument("--affinity", help="CPU list for this process, e.g. 8-15,24-31")
    ap.add_argument("--config", default=str(ROOT / "config.toml"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--status-every", type=float, default=60)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    if a.affinity:
        cpus = set()
        for part in a.affinity.split(","):
            lo, _, hi = part.partition("-")
            cpus |= set(range(int(lo), int(hi or lo) + 1))
        os.sched_setaffinity(0, cpus)

    from voice_runtime.config import load_config  # noqa: E402
    cfg = load_config(a.config) if Path(a.config).exists() else load_config(None)
    cfg.asr.threads = a.asr_threads
    from voice_runtime.asr import StreamingAsr  # noqa: E402
    asr = StreamingAsr(cfg.asr)          # VAD always; its recognizer is the parakeet engine

    rec = None
    if a.asr == "sherpa":
        sys.path.insert(0, os.environ.get("IWSIM_SPEECH_BENCH", "/home/tcl/projects/aibox-speech-bench"))
        from asr_bench.engines import build_sherpa
        rec, _online = build_sherpa(a.sherpa_dir, a.sherpa_kind, a.asr_threads)

    def decode(seg: np.ndarray) -> str:
        if a.asr == "parakeet":
            return asr._decode(seg)
        if a.asr == "sherpa":
            st = rec.create_stream()
            st.accept_waveform(SR, seg)
            rec.decode_stream(st)
            return st.result.text.strip()
        if a.asr == "http":
            bnd = "----soak" + str(time.time_ns())
            body = (f"--{bnd}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{a.asr_model}\r\n"
                    f"--{bnd}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"u.wav\"\r\n"
                    f"Content-Type: audio/wav\r\n\r\n").encode() + to_wav_bytes(seg) + f"\r\n--{bnd}--\r\n".encode()
            req = urllib.request.Request(a.asr_url, body, {"Content-Type": f"multipart/form-data; boundary={bnd}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read()).get("text", "").strip()
        return ""

    tts = None
    if a.tts == "kokoro":
        from voice_runtime.tts import KokoroTts, SentenceChunker
        cfg.tts.threads = a.tts_threads          # KokoroTts caps ONNX Runtime intra-op threads itself
        tts = KokoroTts(cfg.tts)

    replies = []
    if a.tts_replies:
        for l in Path(a.tts_replies).read_text().splitlines():
            l = l.strip()
            if l:
                replies.append(json.loads(l)["text"] if l.startswith("{") else l)
    files = audio_files(a.audio)
    assert files, "no audio"
    out = open(a.out, "a")
    lock = threading.Lock()

    def emit(rec: dict) -> None:
        rec.setdefault("t", round(time.time(), 3))
        rec["tag"] = a.tag
        with lock:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()

    stop = threading.Event()
    abort = threading.Event()      # signal: stop feeding and exit without draining the queues

    def _sig(*_):
        abort.set(); stop.set()
    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    asr_q: queue.Queue = queue.Queue()
    tts_q: queue.Queue = queue.Queue()
    counts = {"utts": 0, "asr_err": 0, "tts_err": 0, "tts": 0}

    ws = None
    if a.asr.startswith("ws-"):
        def on_text(ev, t_recv):
            text = ev.get("text", "")
            rec = {"type": "utt", "src": "ws", "end_s": ev.get("end_s"), "dur_s": round((ev.get("end_s") or 0) - (ev.get("start_s") or 0), 3),
                   "text": text, "asr_lat_s": round(ev["stt_ms"] / 1000, 4) if ev.get("stt_ms") is not None else None,
                   "stt_covered": ev.get("stt_covered"), "rss_gib": round(rss_gib(), 4)}
            counts["utts"] += 1
            if tts and text:
                tts_q.put((text[:a.tts_max_chars], t_recv, counts["utts"]))
            emit(rec)

        def on_error(err):
            counts["asr_err"] += 1
            emit({"type": "error", "where": "ws", "error": err})
        ws = WsAsr(a.ws_url, "text" if a.asr == "ws-voxtral" else "duplex", on_text, on_error)

    def asr_worker():
        while not (stop.is_set() and asr_q.empty()) and not abort.is_set():
            try:
                item = asr_q.get(timeout=0.2)
            except queue.Empty:
                continue
            seg, t_end_fed, src, end_s = item
            t0 = time.time()
            rec = {"type": "utt", "src": src, "end_s": round(end_s, 2), "dur_s": round(len(seg) / SR, 3),
                   "asr_q": asr_q.qsize()}
            try:
                text = decode(seg)
                t1 = time.time()
                rec.update({"text": text, "asr_dec_s": round(t1 - t0, 4), "asr_rtf": round((t1 - t0) / max(1e-3, len(seg) / SR), 4),
                            "asr_lat_s": round(t1 - t_end_fed, 4) if t_end_fed else None})
                if tts and text:
                    say = replies[counts["utts"] % len(replies)] if replies else text
                    tts_q.put((say[:a.tts_max_chars], t1, counts["utts"]))
            except Exception as e:
                counts["asr_err"] += 1
                rec["asr_error"] = repr(e)[:300]
            counts["utts"] += 1
            rec["rss_gib"] = round(rss_gib(), 4)
            emit(rec)

    def do_tts(text: str, t_ready: float, uid: int) -> float:
        """Synthesize sentence by sentence (as the cascade does); returns the audio duration in s."""
        rec = {"type": "tts", "uid": uid, "chars": len(text), "tts_q": tts_q.qsize()}
        n = 0
        try:
            ch = SentenceChunker()
            pieces = ch.feed(text + " ") + ch.flush()
            t0 = time.time()
            ttfa = None
            for i, p in enumerate(pieces):
                audio = tts._synth(p)
                n += len(audio)
                if i == 0:
                    ttfa = time.time() - t_ready
            dt = time.time() - t0
            rec.update({"tts_ttfa_s": round(ttfa, 4) if ttfa is not None else None, "tts_s": round(dt, 4),
                        "tts_audio_s": round(n / KokoroTts.SR, 3), "tts_rtf": round(dt / max(1e-3, n / KokoroTts.SR), 4),
                        "pieces": len(pieces)})
            counts["tts"] += 1
        except Exception as e:
            counts["tts_err"] += 1
            rec["tts_error"] = repr(e)[:300]
        emit(rec)
        return n / KokoroTts.SR

    def tts_worker():
        while not (stop.is_set() and tts_q.empty()) and not abort.is_set():
            try:
                text, t_ready, uid = tts_q.get(timeout=0.2)
            except queue.Empty:
                continue
            do_tts(text, t_ready, uid)

    threads = [threading.Thread(target=asr_worker, daemon=True)]
    if tts and not (a.asr == "none" and a.tts_text):
        threads.append(threading.Thread(target=tts_worker, daemon=True))
    for t in threads:
        t.start()

    t_start = time.time()
    t_stat = t_start
    fed = 0                       # samples fed in total (session clock)
    loop = 0
    bad_files: set = set()
    emit({"type": "start", "args": vars(a), "files": len(files), "pid": os.getpid()})
    if a.asr == "none" and a.tts_text:       # TTS-only workload, synthesized in this thread
        lines = [l.strip() for l in Path(a.tts_text).read_text().splitlines() if l.strip()]
        k = 0
        while not stop.is_set() and time.time() - t_start < a.duration:
            t0 = time.time()
            dur = do_tts(lines[k % len(lines)][:a.tts_max_chars], t0, k)
            k += 1
            if a.pace == "realtime":     # a continuously talking assistant: next text once this audio has played
                stop.wait(max(0.0, dur - (time.time() - t0)))
            if time.time() - t_stat >= a.status_every:
                t_stat = time.time()
                emit({"type": "status", "elapsed_s": round(t_stat - t_start, 1), "rss_gib": round(rss_gib(), 4), **counts})
        files = []
    while files and not stop.is_set() and time.time() - t_start < a.duration:
        for f in files:
            if stop.is_set() or time.time() - t_start >= a.duration:
                break
            try:
                x = load_wav(f)
            except Exception as e:
                emit({"type": "error", "where": "load", "file": str(f), "error": repr(e)[:300]})
                bad_files.add(f)
                if len(bad_files) == len(files):
                    raise SystemExit("no loadable audio file")
                continue
            x = np.concatenate([x, np.zeros(SR, np.float32)])     # 1 s gap so the VAD closes the last utterance
            for i in range(0, len(x), CHUNK):
                if stop.is_set() or time.time() - t_start >= a.duration:
                    break
                c = x[i:i + CHUNK]
                if a.pace == "realtime":
                    due = t_start + (fed + len(c)) / SR
                    d = due - time.time()
                    if d > 0:
                        time.sleep(d)
                else:   # back-pressure: keep the engines saturated without an unbounded backlog
                    while (asr_q.qsize() > 1 or tts_q.qsize() > 2) and not stop.is_set():
                        time.sleep(0.005)
                fed += len(c)
                t_fed = time.time()
                if ws is not None:
                    ws.feed(c)
                    segs = []
                else:
                    _, segs = asr.feed_vad(c)
                for s, e, seg in segs:
                    # wall time when the VAD-end sample was fed (realtime pacing); for max pacing ~= now
                    lag = (fed - e) / SR
                    t_end = t_fed - lag if a.pace == "realtime" else t_fed
                    asr_q.put((seg, t_end, f.name, e / SR))
                if time.time() - t_stat >= a.status_every:
                    t_stat = time.time()
                    emit({"type": "status", "elapsed_s": round(t_stat - t_start, 1), "audio_fed_s": round(fed / SR, 1),
                          "asr_q": asr_q.qsize(), "tts_q": tts_q.qsize(), "rss_gib": round(rss_gib(), 4),
                          "threads": threading.active_count(), **counts})
        loop += 1
    stop.set()
    if ws is not None:
        ws.close()
    for t in threads:
        t.join(timeout=120)
    emit({"type": "end", "elapsed_s": round(time.time() - t_start, 1), "audio_fed_s": round(fed / SR, 1),
          "loops": loop, "rss_gib": round(rss_gib(), 4), **counts})
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
