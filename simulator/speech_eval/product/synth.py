"""Render the product scenarios' user turns to 16 kHz WAVs (SYNTHETIC speech) + noise beds.

    uv run --with piper-tts python speech_eval/product/synth.py [--only en_weather,...]

Voices: "piper:<name>[#speaker]" (models in /srv/llm/models/piper/**) or "kokoro:<voice>"
(kokoro-onnx v1.0; Chinese voices z*). Leading/trailing silence is trimmed, parts are joined
with the given pauses. Far-field ("condition.far") is applied here: synthetic exponential-decay
room impulse response (rt60) + gain. Noise beds are cut from real CHiME-6 far-field recordings.
Output: /srv/llm/benchmarks/speech/product/inputs/<id>/turn<k>.wav, noise/<name>.wav
"""
import argparse
import glob
import io
import json
import os
import wave

import numpy as np

SR = 16000
ROOT = "/srv/llm/benchmarks/speech/product"
HERE = os.path.dirname(os.path.abspath(__file__))
CHIME = "/srv/llm/benchmarks/asr/chime6/CHiME6_dev/CHiME6/audio/dev"
NOISE = {  # name -> (file, start_s, dur_s): stretches of dinner-party background (talk, kitchen)
    "chime6_S02_U06": (f"{CHIME}/S02_U06.CH4.wav", 600.0, 120.0),
    "chime6_S09_U06": (f"{CHIME}/S09_U06.CH3.wav", 900.0, 120.0),
}


def resample(x: np.ndarray, sr: int, to: int = SR) -> np.ndarray:
    if sr == to:
        return x.astype(np.float32)
    n = int(len(x) * to / sr)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def read_wav(path: str, start: float = 0, dur: float | None = None) -> tuple[np.ndarray, int]:
    with wave.open(path) as w:
        sr = w.getframerate()
        w.setpos(int(start * sr))
        n = w.getnframes() - int(start * sr) if dur is None else int(dur * sr)
        x = np.frombuffer(w.readframes(n), "<i2").astype(np.float32) / 32768
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels())[:, 0]
    return x, sr


def write_wav(path: str, x: np.ndarray, sr: int = SR) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def trim(x: np.ndarray, thr_db: float = -55) -> np.ndarray:
    hop = 160
    n = len(x) // hop
    db = 20 * np.log10(np.sqrt(np.mean(x[:n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-9)
    idx = np.where(db > thr_db + 20 * np.log10(np.max(np.abs(x)) + 1e-9))[0]
    if not len(idx):
        return x
    return x[max(0, idx[0] * hop - 1600): min(len(x), (idx[-1] + 1) * hop + 800)]


def rir(rt60: float, sr: int = SR, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(rt60 * sr)
    t = np.arange(n) / sr
    h = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    h[0] = 1.0 / 0.3   # direct path; reverberant tail ~ -10 dB relative
    return (h / np.sqrt(np.sum(h ** 2))).astype(np.float32)


class Voices:
    def __init__(self):
        self._piper: dict = {}
        self._kokoro = None

    def piper(self, spec: str, text: str) -> np.ndarray:
        from piper import PiperVoice, SynthesisConfig
        name, _, spk = spec.partition("#")
        if name not in self._piper:
            path = next(iter(glob.glob(f"/srv/llm/models/piper/**/{name}.onnx", recursive=True)))
            self._piper[name] = PiperVoice.load(path)
        v = self._piper[name]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            v.synthesize_wav(text, w, syn_config=SynthesisConfig(speaker_id=int(spk) if spk else None))
        buf.seek(0)
        with wave.open(buf) as w:
            sr = w.getframerate()
            x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        return resample(x, sr)

    def kokoro(self, voice: str, text: str) -> np.ndarray:
        if self._kokoro is None:
            from kokoro_onnx import Kokoro
            self._kokoro = Kokoro("/srv/llm/models/tts/kokoro-onnx/kokoro-v1.0.onnx",
                                  "/srv/llm/models/tts/kokoro-onnx/voices-v1.0.bin")
        lang = "cmn" if voice.startswith("z") else ("en-gb" if voice.startswith("b") else "en-us")
        x, sr = self._kokoro.create(text, voice=voice, lang=lang)
        return resample(np.asarray(x, np.float32), sr)

    def say(self, spec: str, text: str) -> np.ndarray:
        kind, _, rest = spec.partition(":")
        x = self.piper(rest, text) if kind == "piper" else self.kokoro(rest, text)
        x = trim(x)
        return 0.3 * x / (np.max(np.abs(x)) + 1e-9)        # peak -10 dBFS: normal close-talk level


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    for name, (f, st, dur) in NOISE.items():
        out = f"{ROOT}/noise/{name}.wav"
        if not os.path.exists(out):
            x, sr = read_wav(f, st, dur)
            write_wav(out, resample(x, sr))
    spec = json.load(open(f"{HERE}/scenarios.json"))["scenarios"]
    only = set(filter(None, a.only.split(",")))
    v = Voices()
    for sc in spec:
        if only and sc["id"] not in only:
            continue
        far = (sc.get("condition") or {}).get("far")
        for k, turn in enumerate(sc["turns"]):
            pieces = []
            for p in turn["parts"]:
                if "pause" in p:
                    pieces.append(np.zeros(int(p["pause"] * SR), np.float32))
                elif "wav" in p:        # real recording: original level, silence trimmed
                    y, sr = read_wav(p["wav"])
                    pieces.append(trim(resample(y, sr)))
                else:
                    pieces.append(v.say(p["voice"], p["text"]))
            x = np.concatenate(pieces)
            if far:
                x = np.convolve(x, rir(far.get("rt60", 0.5)))[: len(x) + int(0.3 * SR)]
                x = x / (np.max(np.abs(x)) + 1e-9) * 0.3 * 10 ** (far.get("gain_db", -20) / 20)
            write_wav(f"{ROOT}/inputs/{sc['id']}/turn{k}.wav", x)
            print(f"{sc['id']} turn{k}: {len(x)/SR:.2f} s, peak {20*np.log10(np.max(np.abs(x))+1e-9):.0f} dBFS")


if __name__ == "__main__":
    main()
