# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "soundfile>=0.12", "soxr", "pyarrow", "scipy"]
# ///
"""Long-form soak stream: hours of real (human) EN+ZH speech in an assistant-like activity pattern.

    uv run speech_eval/data/soak_stream.py [--hours 3] [--seed 7] [--name soak-3h]
    uv run speech_eval/data/soak_stream.py --hours 2 --seed 8 --name soak-2h-dense --dense
    uv run speech_eval/data/soak_stream.py --hours 2 --seed 9 --name soak-2h-en-dense --dense --zh-frac 0
    uv run speech_eval/data/soak_stream.py --hours 1.5 --seed 10 --name soak-conv-en --conv --zh-frac 0
    uv run speech_eval/data/soak_stream.py --hours 1 --seed 11 --name soak-conv-zh --conv --zh-frac 1

Output in $SPEECH_DATA/soak/: <name>.wav (16 kHz mono PCM16, one file), <name>.json (timeline),
and manifest <name> (asr_bench format, one recording with the wav as "audio" and every spoken
item as a timed segment with its own "lang" -- score EN and ZH segments separately).
Pattern (all random choices from numpy default_rng(seed), so the file is reproducible):
  * episodes: 1-4 user queries (real recordings: SLURP close+far, CV en, FLEURS en, AISHELL-1,
    CV zh-CN, WenetSpeech net, FLEURS cmn; EN:ZH ~ 60:40, one language per episode),
    3-12 s gaps between queries (assistant reply time), then 15-120 s idle
  * ~20 % of episodes have background noise/music under them (MUSAN, SNR 10-20 dB vs speech)
  * every ~25 min: 60-120 s of continuous "people talking in the room" (consecutive LibriSpeech
    test-other utterances of one chapter, -10 dB) -> kind=background_talk, not addressed to the box
  * the stream starts and ends with 30 s of silence; low-level noise floor (-70 dBFS white)
Timeline kinds: query | background_talk | noise (noise has no text).
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import MAN, ROOT, SR, load_manifest  # noqa: E402
from augment import active_power, pools, segment  # noqa: E402

EN = ["slurp-test", "cv-en", "fleurs-en"]
ZH = ["aishell1-test", "cv-zh", "wenet-test-net", "fleurs-zh"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--name", default="soak-3h")
    ap.add_argument("--zh-frac", type=float, default=0.4, help="share of ZH episodes (0 = English only)")
    ap.add_argument("--dense", action="store_true", help="1-4 s gaps, 3-15 s idle: ~4x more speech")
    ap.add_argument("--conv", action="store_true", help="0.4-2 s gaps, 1-5 s idle, no background talk: ~55 %% speech")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    pool = {"en": [u for s in EN for u in load_manifest(s) if 1.0 <= u["dur"] <= 12],
            "zh": [u for s in ZH for u in load_manifest(s) if 1.0 <= u["dur"] <= 12]}
    for k in pool:
        pool[k].sort(key=lambda u: u["id"])
    ls = collections.defaultdict(list)
    for u in load_manifest("ls-test-other"):
        ls[u["id"].rsplit("-", 1)[0]].append(u)
    chapters = sorted(ls)
    P = pools()
    total = int(a.hours * 3600 * SR)
    out = np.zeros(total, np.float32)
    tl = []
    t = 30 * SR
    next_bg = int(rng.uniform(5, 15) * 60 * SR)
    REF = 10 ** (-26 / 20)        # target active-speech RMS (-26 dBFS)

    def place(x: np.ndarray, at: int, gain_db: float = 0.0) -> int:
        x = x * (REF / np.sqrt(active_power(x) + 1e-12)) * 10 ** (gain_db / 20)
        n = min(len(x), total - at)
        out[at:at + n] += x[:n]
        return n

    while t < total - 60 * SR:
        if t >= next_bg and not a.conv:                                    # background talk block
            ch = chapters[int(rng.integers(len(chapters)))]
            start, dur_goal = t, rng.uniform(60, 120) * SR
            for u in sorted(ls[ch], key=lambda u: u["id"]):
                if t - start > dur_goal or t > total - 60 * SR:
                    break
                x, _ = sf.read(u["audio"], dtype="float32")
                n = place(x, t, -10)
                tl.append({"kind": "background_talk", "start": t / SR, "end": (t + n) / SR, "text": u["text"],
                           "lang": "en", "src": "ls-test-other", "utt": u["id"]})
                t += n + int(rng.uniform(0.2, 0.8) * SR)
            t += int(rng.uniform(10, 30) * SR)
            next_bg = t + int(rng.uniform(20, 30) * 60 * SR)
            continue
        lang = "zh" if rng.random() < a.zh_frac else "en"
        nq = int(rng.integers(3, 9)) if a.conv else int(rng.integers(1, 5))
        ep_start = t
        for _ in range(nq):
            u = pool[lang][int(rng.integers(len(pool[lang])))]
            x, _ = sf.read(u["audio"], dtype="float32")
            n = place(x, t)
            tl.append({"kind": "query", "start": t / SR, "end": (t + n) / SR, "text": u["text"], "lang": lang,
                       "src": u["src"], "utt": u["id"]})
            t += n + int((rng.uniform(0.4, 2) if a.conv else rng.uniform(1, 4) if a.dense else rng.uniform(3, 12)) * SR)
            if t > total - 60 * SR:
                break
        if rng.random() < 0.2:                              # noise/music under the episode
            kind = "music" if rng.random() < 0.5 else "noise"
            f = P[kind][int(rng.integers(len(P[kind])))]
            n_len = t - ep_start
            y, off = segment(rng, f, n_len)
            snr = rng.uniform(10, 20)
            y = y * np.sqrt(REF ** 2 / ((y ** 2).mean() + 1e-12) / 10 ** (snr / 10))
            out[ep_start:ep_start + n_len] += y[: total - ep_start]
            tl.append({"kind": "noise", "start": ep_start / SR, "end": t / SR, "noise": f"{Path(f).name}@{off}",
                       "snr_db": round(float(snr), 1)})
        t += int((rng.uniform(1, 5) if a.conv else rng.uniform(3, 15) if a.dense else rng.uniform(15, 120)) * SR)
    out += rng.normal(0, 10 ** (-70 / 20), total).astype(np.float32)
    pk = np.abs(out).max()
    if pk > 0.99:
        out *= 0.99 / pk
    d = ROOT / "soak"
    d.mkdir(parents=True, exist_ok=True)
    wav = d / f"{a.name}.wav"
    sf.write(wav, out, SR, subtype="PCM_16")
    tl.sort(key=lambda e: e["start"])
    json.dump({"audio": str(wav), "hours": a.hours, "seed": a.seed, "timeline": tl}, open(d / f"{a.name}.json", "w"),
              ensure_ascii=False, indent=0)
    segs = [{"id": f"{a.name}_{i:05d}", "start": round(e["start"], 3), "end": round(e["end"], 3), "text": e["text"],
             "speaker": e["src"], "entities": [], "lang": e["lang"], "src": e["src"], "kind": e["kind"],
             "cond": "soak", "synthetic": False}
            for i, e in enumerate(x for x in tl if x["kind"] != "noise")]
    rec = {"id": a.name, "set": a.name, "lang": "mixed", "src": "soak", "audio": str(wav), "mixdown": False,
           "segments": segs}
    (MAN / f"{a.name}.jsonl").write_text(json.dumps(rec, ensure_ascii=False) + "\n")
    c = collections.Counter((e["kind"], e.get("lang")) for e in tl)
    sp = collections.defaultdict(float)
    for e in tl:
        sp[(e["kind"], e.get("lang"))] += e["end"] - e["start"]
    print(f"  {a.name}: {a.hours} h -> {wav}")
    for k in sorted(c, key=str):
        print(f"    {k}: {c[k]} items, {sp[k] / 60:.1f} min")


if __name__ == "__main__":
    main()
