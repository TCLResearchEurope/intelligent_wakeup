"""Offline transcribe.cpp worker for quantization sweeps (stdlib only; nix toolchain Python).

Like voice_runtime/stt_worker.py, but for any offline transcribe.cpp GGUF (Parakeet, Whisper,
SenseVoice, Qwen3-ASR, Fun-ASR-Nano, ...) with an explicit backend and thread count.

argv: model.gguf backend(cpu|rocm|auto) threads [language]
stdin frames: 1-byte kind + uint32 LE length + payload
    b"A"  float32 LE PCM, 16 kHz mono -> one transcription
    b"Q"  quit
stdout JSON lines:
    {"type": "ready", "backend": str, "device": str, "load_ms": int, "arch": str}
    {"type": "text", "text": str, "ms": float}
    {"type": "error", "error": str}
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
    path, backend, threads = sys.argv[1], sys.argv[2], int(sys.argv[3])
    lang = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] else None
    t0 = time.perf_counter()
    import transcribe_cpp  # noqa: E402

    model = transcribe_cpp.Model(path, backend=backend)
    session = model.session(n_threads=threads)
    try:
        dev = str(model.device)
    except Exception:  # noqa: BLE001
        dev = ""
    emit({"type": "ready", "backend": str(model.backend), "device": dev, "arch": str(getattr(model, "arch", "")),
          "load_ms": round((time.perf_counter() - t0) * 1000)})
    inp = sys.stdin.buffer
    while True:
        hdr = inp.read(5)
        if len(hdr) < 5:
            return 0
        kind, n = hdr[:1], struct.unpack("<I", hdr[1:])[0]
        payload = inp.read(n) if n else b""
        if kind == b"Q":
            return 0
        if kind != b"A":
            continue
        f = array.array("f")
        f.frombytes(payload)
        try:
            t = time.perf_counter()
            kw = {"language": lang} if lang else {}
            r = session.run(f, **kw)
            emit({"type": "text", "text": r.text.strip(), "ms": round((time.perf_counter() - t) * 1000, 1)})
        except Exception as e:  # noqa: BLE001
            emit({"type": "error", "error": repr(e)})


if __name__ == "__main__":
    sys.exit(main())
