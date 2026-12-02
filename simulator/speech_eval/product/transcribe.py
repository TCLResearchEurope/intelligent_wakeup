"""Offline transcription helper (CPU, sherpa-onnx): Parakeet-TDT v2 for English, SenseVoice for
Chinese / mixed. Used to "listen" to the assistant's output audio and to check the inputs.

    uv run python speech_eval/product/transcribe.py file.wav [--lang zh]
"""
import argparse
import os
import wave

import numpy as np
import sherpa_onnx

PARAKEET = "/srv/llm/models/asr/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
SENSEVOICE = "/srv/llm/models/asr/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
VAD = "/srv/llm/models/asr/silero_vad.onnx"
_rec: dict = {}


def recognizer(lang: str):
    key = "en" if lang == "en" else "zh"
    if key not in _rec:
        if key == "en":
            d = PARAKEET
            _rec[key] = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=f"{d}/encoder.int8.onnx", decoder=f"{d}/decoder.int8.onnx",
                joiner=f"{d}/joiner.int8.onnx", tokens=f"{d}/tokens.txt", num_threads=4,
                model_type="nemo_transducer")
        else:
            _rec[key] = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=f"{SENSEVOICE}/model.int8.onnx", tokens=f"{SENSEVOICE}/tokens.txt",
                num_threads=4, use_itn=True, language="auto")
    return _rec[key]


def load(path: str, sr_out: int = 16000) -> np.ndarray:
    with wave.open(path) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    if sr != sr_out:
        n = int(len(x) * sr_out / sr)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x


def segments(x: np.ndarray, sr: int = 16000) -> list[tuple[float, float, np.ndarray]]:
    """Silero VAD segments (start_s, end_s, samples) -- long audio is decoded piecewise."""
    c = sherpa_onnx.VadModelConfig()
    c.silero_vad.model = VAD
    c.silero_vad.threshold = 0.4
    c.silero_vad.min_silence_duration = 0.5
    c.silero_vad.min_speech_duration = 0.2
    c.silero_vad.max_speech_duration = 20
    c.sample_rate = sr
    vad = sherpa_onnx.VoiceActivityDetector(c, buffer_size_in_seconds=600)
    out = []
    for i in range(0, len(x), 512):
        vad.accept_waveform(x[i:i + 512])
        while not vad.empty():
            s = vad.front
            out.append((s.start / sr, (s.start + len(s.samples)) / sr, np.array(s.samples, np.float32)))
            vad.pop()
    vad.flush()
    while not vad.empty():
        s = vad.front
        out.append((s.start / sr, (s.start + len(s.samples)) / sr, np.array(s.samples, np.float32)))
        vad.pop()
    return out


def transcribe(x: np.ndarray, lang: str) -> str:
    rec = recognizer(lang)
    parts = []
    for _, _, seg in segments(x):
        s = rec.create_stream()
        s.accept_waveform(16000, seg)
        rec.decode_stream(s)
        parts.append(s.result.text.strip())
    return " ".join(p for p in parts if p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--lang", default="auto", help="en | zh | auto (zh if path has /zh_)")
    a = ap.parse_args()
    for f in a.files:
        lang = a.lang if a.lang != "auto" else ("zh" if "/zh_" in f else "en")
        print(f"{os.path.relpath(f, '/srv/llm/benchmarks/speech/product')}: {transcribe(load(f), lang)}")
