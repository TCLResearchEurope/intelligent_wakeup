"""Voxtral Realtime streaming-STT worker (stdlib only; runs under the nix toolchain's Python).

libtranscribe is built with gufo's nix toolchain (glibc 2.43), so it cannot be loaded into
the system-Python runtime; voice_runtime.stt_voxtral spawns this file inside
`nix develop <gufo> -c python3 ...` and talks to it over pipes.

stdin  frames: 1-byte kind + uint32 LE length + payload
         b"A"  int16 LE PCM, 16 kHz mono
         b"R"  reset: end the current stream, start a fresh one (new session)
         b"F"  finalize: flush the delayed tail of the stream (end of input), then emit "final"
         b"Q"  quit
stdout JSON lines:
         {"type": "ready", "backend": ..., "load_ms": ...}
         {"type": "text", "committed": str, "tentative": str, "fed_ms": int}
         {"type": "progress", "fed_ms": int, "feed_ms": float}   after every feed
         {"type": "final", "committed": str, "fed_ms": int}           after b"F"
         {"type": "error", "error": str}
argv: model.gguf [min_decode_interval_ms] [num_delay_tokens]
  Voxtral decodes only every min_decode_interval_ms of new audio (library default 1000 ms,
  which adds up to 1 s of transcript lag); delay tokens are 80 ms each (default 6 = 480 ms).
"""
import array
import json
import struct
import sys
import time


def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main():
    model_path = sys.argv[1]
    interval_ms = int(sys.argv[2]) if len(sys.argv) > 2 else 160
    delay_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    t0 = time.perf_counter()
    import transcribe_cpp  # noqa: E402  (after argv so import errors are reported cleanly)

    model = transcribe_cpp.Model(model_path)
    if not model.capabilities.supports_streaming:
        emit({"type": "error", "error": f"{model.arch}/{model.variant} cannot stream"})
        return 1
    session = model.session()
    opts = transcribe_cpp.VoxtralRealtimeStreamOptions(
        num_delay_tokens=delay_tokens, min_decode_interval_ms=interval_ms)

    def new_stream():
        st = session.stream(family=opts)
        st.__enter__()
        return st

    stream = new_stream()
    fed = 0
    emit({"type": "ready", "backend": str(model.backend), "interval_ms": interval_ms,
          "delay_ms": delay_tokens * 80, "load_ms": round((time.perf_counter() - t0) * 1000)})

    inp = sys.stdin.buffer
    last = ("", "")
    while True:
        head = inp.read(5)
        if len(head) < 5:
            break
        kind, n = head[:1], struct.unpack("<I", head[1:])[0]
        payload = inp.read(n) if n else b""
        try:
            if kind == b"A":
                pcm16 = array.array("h")
                pcm16.frombytes(payload)
                fed += len(pcm16)
                tf = time.perf_counter()
                upd = stream.feed(array.array("f", (s / 32768.0 for s in pcm16)))
                feed_ms = (time.perf_counter() - tf) * 1000
                if upd.committed_changed or upd.tentative_changed:
                    t = stream.text()
                    if (t.committed, t.tentative) != last:
                        last = (t.committed, t.tentative)
                        emit({"type": "text", "committed": t.committed, "tentative": t.tentative,
                              "fed_ms": fed * 1000 // 16000})
                emit({"type": "progress", "fed_ms": fed * 1000 // 16000, "feed_ms": round(feed_ms, 1)})
            elif kind == b"F":
                stream.finalize()
                t = stream.text()
                last = (t.committed, t.tentative)
                emit({"type": "final", "committed": t.committed + t.tentative,
                      "fed_ms": fed * 1000 // 16000})
            elif kind == b"R":
                stream.__exit__(None, None, None)
                stream = new_stream()
                fed, last = 0, ("", "")
                emit({"type": "reset"})
            elif kind == b"Q":
                break
        except Exception as e:  # keep the worker alive; report and continue
            emit({"type": "error", "error": f"{type(e).__name__}: {e}"})
    stream.__exit__(None, None, None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
