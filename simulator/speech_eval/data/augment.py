# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "soundfile>=0.12", "scipy", "soxr", "pyarrow"]
# ///
"""Deterministic noise / reverb augmentation of a fixed clean base -> paired noisy test sets.

    uv run speech_eval/data/augment.py [--seed 20261126]

For each language a clean *base* of ~300 utterances (~20-25 min) is picked by sha1 order from
existing manifests (EN: LibriSpeech test-clean + SLURP close-talk; ZH: AISHELL-1 test + FLEURS cmn),
and every base utterance is rendered under every condition, giving paired sets
    noisy-<lang>-<cond>     (asr_bench manifests, same utterance ids across conditions)
Conditions
    clean                 base, unmodified (the paired reference)
    noise-snr{10,5,0}     MUSAN noise (free-sound + sound-bible: appliances, traffic, alarms, ...)
    babble-snr{10,5}      sum of 4 MUSAN speech talkers (librivox + us-gov), each level-normalized
    music-snr{10,5}       MUSAN music (fma, jamendo, rfm, classical) -- "TV / radio on"
    reverb                real RIR (RIRS_NOISES real_rirs: RWCP, AIR, REVERB2014), channel 0
    reverb-noise-snr10    real RIR + MUSAN noise at 10 dB: far-field living room proxy
SNR = 10 log10(P_speech / P_noise), P_speech over active frames (> -35 dB below the utterance
peak frame energy, 25 ms frames), P_noise over the whole added segment. Reverberant speech is
aligned to the direct-path peak and rescaled to the dry active-speech level before noise is added.
All randomness (noise file, offset, RIR, talkers) comes from numpy default_rng seeded with
sha1(seed:cond:utt_id), so re-runs are bit-identical. Noise/RIR choices are written per segment
("aug" field) for traceability. Then smoke-noisy-<lang>: one condition per base utt (round-robin
over the 9 non-clean conditions in sha1 order), ~10 min.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import AUDIO, MAN, RAW, SR, h, load_manifest, pick, write_manifest  # noqa: E402

CONDS = ["clean", "noise-snr10", "noise-snr5", "noise-snr0", "babble-snr10", "babble-snr5",
         "music-snr10", "music-snr5", "reverb", "reverb-noise-snr10"]
BASE = {"en": [("ls-test-clean", 600, None), ("slurp-test", 600, "close")],
        "zh": [("aishell1-test", 600, None), ("fleurs-zh", 600, None)]}


def pools() -> dict[str, list[str]]:
    m = RAW / "musan" / "musan"
    p = {"noise": sorted(glob.glob(str(m / "noise" / "*" / "*.wav"))),
         "music": sorted(glob.glob(str(m / "music" / "*" / "*.wav"))),
         "speech": sorted(glob.glob(str(m / "speech" / "*" / "*.wav"))),
         "rir": sorted(f for f in glob.glob(str(RAW / "rirs" / "RIRS_NOISES" / "real_rirs_isotropic_noises" / "*.wav"))
                       if "noise" not in Path(f).name)}
    for k, v in p.items():
        if not v:
            raise SystemExit(f"no {k} files found -- extract MUSAN / RIRS_NOISES first")
    return p


def active_power(x: np.ndarray) -> float:
    n = 400
    fr = x[: len(x) // n * n].reshape(-1, n)
    e = (fr ** 2).mean(axis=1)
    if not len(e) or e.max() <= 0:
        return float((x ** 2).mean() + 1e-12)
    act = e[e > e.max() * 10 ** (-35 / 10)]
    return float(act.mean())


def read16(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"{path}: {sr} Hz")
    return x[:, 0]


def segment(rng, path: str, n: int) -> tuple[np.ndarray, int]:
    info = sf.info(path)
    tot = info.frames
    off = int(rng.integers(0, max(1, tot - n))) if tot > n else 0
    with sf.SoundFile(path) as f:
        f.seek(off)
        y = f.read(min(n, tot), dtype="float32", always_2d=True)[:, 0]
    if len(y) < n:   # loop short noises
        y = np.tile(y, int(np.ceil(n / max(1, len(y)))))[:n]
    return y, off


def add_at_snr(x: np.ndarray, y: np.ndarray, snr: float, ref_power: float | None = None) -> np.ndarray:
    ps = ref_power if ref_power is not None else active_power(x)
    pn = float((y ** 2).mean() + 1e-12)
    return x + y * np.sqrt(ps / (pn * 10 ** (snr / 10)))


def reverb(rng, rirs: list[str], x: np.ndarray) -> tuple[np.ndarray, str]:
    path = rirs[int(rng.integers(len(rirs)))]
    r = read16(path)
    r = r / (np.abs(r).max() + 1e-9)
    d = int(np.argmax(np.abs(r)))
    y = fftconvolve(x, r)[d: d + len(x)]
    y *= np.sqrt(active_power(x) / (active_power(y) + 1e-12))
    return y.astype(np.float32), Path(path).name


def render(cond: str, x: np.ndarray, uid: str, seed: int, P: dict) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(int(h(f"{seed}:{cond}:{uid}")[:12], 16))
    aug: dict = {"cond": cond, "seed": seed}
    if cond == "clean":
        return x, aug
    ps = active_power(x)
    y = x
    if cond.startswith("reverb"):
        y, aug["rir"] = reverb(rng, P["rir"], x)
    if "snr" in cond:
        snr = float(cond.rsplit("snr", 1)[1])
        kind = cond.split("-")[0] if not cond.startswith("reverb") else "noise"
        if kind == "babble":
            n = np.zeros(len(x), np.float32)
            aug["talkers"] = []
            for _ in range(4):
                f = P["speech"][int(rng.integers(len(P["speech"])))]
                s, off = segment(rng, f, len(x))
                n += s / np.sqrt(active_power(s))
                aug["talkers"].append(f"{Path(f).name}@{off}")
        else:
            f = P[kind][int(rng.integers(len(P[kind])))]
            n, off = segment(rng, f, len(x))
            aug["noise"] = f"{Path(f).name}@{off}"
        y = add_at_snr(y, n, snr, ps)
        aug["snr"] = snr
    pk = float(np.abs(y).max())
    if pk > 0.99:
        y = y * (0.99 / pk)
        aug["gain"] = round(0.99 / pk, 4)
    return y.astype(np.float32), aug


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()
    P = pools()
    print({k: len(v) for k, v in P.items()})
    for lang, srcs in BASE.items():
        base = []
        for name, secs, cond in srcs:
            us = load_manifest(name)
            if cond:
                us = [u for u in us if u.get("cond") == cond]
            base += pick(us, secs, min_dur=1.0, max_dur=15.0, salt="noisybase")
        per = {c: [] for c in CONDS}
        for u in base:
            x = read16(u["audio"])
            for c in CONDS:
                name = f"noisy-{lang}-{c}"
                wav = AUDIO / name / Path(u["audio"]).name
                y, aug = render(c, x, u["id"], a.seed, P)
                if c == "clean":
                    out = u["audio"]
                else:
                    wav.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(wav, y, SR, subtype="PCM_16")
                    out = str(wav)
                per[c].append({**u, "audio": out, "src": name, "base_src": u["src"], "cond": c, "aug": aug})
        for c, us in per.items():
            write_manifest(f"noisy-{lang}-{c}", us)
        # smoke-noisy: round-robin non-clean conditions over the base in sha1 order, ~10 min
        nc = CONDS[1:]
        order = sorted(range(len(base)), key=lambda i: h("smokenoisy" + base[i]["id"]))
        sm, tot = [], 0.0
        for k, i in enumerate(order):
            if tot >= 600:
                break
            u = per[nc[k % len(nc)]][i]
            sm.append(u); tot += u["dur"]
        write_manifest(f"smoke-noisy-{lang}", sm, copy_to_repo=True)


if __name__ == "__main__":
    main()
