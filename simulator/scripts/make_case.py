# /// script
# requires-python = ">=3.10"
# dependencies = ["piper-tts", "numpy"]
# ///
"""Build a duplex test case: TTS utterances separated by silence, cut into 1 s 16 kHz chunks.

    uv run scripts/make_case.py --out logs/cases/weather \
        --lead 2 "What's the weather like in Warsaw right now?" --gap 20
Each positional text is spoken in order; --gap seconds of silence follow each one.
"""
import argparse
import io
import os
import wave

import numpy as np
from piper import PiperVoice

VOICE = "/srv/llm/models/piper/en/en_US/lessac/medium/en_US-lessac-medium.onnx"
SR = 16000


def synth(voice: PiperVoice, text: str) -> np.ndarray:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        voice.synthesize_wav(text, w)
    buf.seek(0)
    with wave.open(buf) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    n = int(len(x) * SR / sr)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("texts", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lead", type=float, default=2.0)
    ap.add_argument("--gap", type=float, default=8.0)
    ap.add_argument("--voice", default=VOICE)
    a = ap.parse_args()

    voice = PiperVoice.load(a.voice)
    parts = [np.zeros(int(a.lead * SR), np.float32)]
    marks = []
    for t in a.texts:
        start = sum(len(p) for p in parts) / SR
        s = synth(voice, t)
        parts += [s, np.zeros(int(a.gap * SR), np.float32)]
        marks.append((start, start + len(s) / SR, t))
    audio = np.concatenate(parts)
    audio = np.pad(audio, (0, (-len(audio)) % SR))

    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(a.out):
        if f.endswith(".wav"):
            os.remove(os.path.join(a.out, f))
    for i in range(len(audio) // SR):
        with wave.open(os.path.join(a.out, f"chunk_{i:04d}.wav"), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes((audio[i * SR:(i + 1) * SR] * 32767).astype("<i2").tobytes())
    for s, e, t in marks:
        print(f"{s:5.1f}-{e:5.1f}s (steps {int(s)+1}-{int(e)+1}): {t}")
    print(f"{len(audio)//SR} chunks -> {a.out}")


if __name__ == "__main__":
    main()
