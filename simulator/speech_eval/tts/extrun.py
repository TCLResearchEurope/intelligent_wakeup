"""TTS runs for engines that need their own venv (owner: tts). Same output layout as tts_bench (wav/, items.jsonl,
summary.json with "cand"); round trip afterwards in the bench venv: `python -m ttsrun --rt-only RUN_DIR TEXTSET LANG`.

  chatterbox (Chatterbox Multilingual 0.5B, torch CPU, /srv/llm/envs/chatterbox):
    /srv/llm/envs/chatterbox/bin/python speech_eval/tts/extrun.py chatterbox-mtl de SET.jsonl [--threads 4] [--limit 10]
  kitten2 (KittenTTS 2 nano/mini, ONNX, /srv/llm/envs/kitten2):
    /srv/llm/envs/kitten2/bin/python speech_eval/tts/extrun.py kitten2-nano de SET.jsonl

Modes: full (whole text) and chunked (regex sentence split; TTFA = synth time of the first sentence). Memory: ru_maxrss.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import statistics
import time

import numpy as np
import soundfile as sf

ROOT = os.environ.get("TTS_RUNS", "/srv/llm/benchmarks/speech/tts_runs")
P = "/srv/llm/models/tts/p2"
MODEL_DIRS = {"chatterbox": f"{P}/chatterbox-mtl", "kitten2": f"{P}/kitten-tts-2-"}
VOICE = {"kitten2": {"en": "Eleanor", "de": "Anna", "fr": "Juliette"},          # first female voice per language
         "kitten2-mini": {"en": "Eleanor", "de": "Lena", "fr": "Camille"}}


class Chatterbox:
    sr = 24000

    def __init__(self, lang, threads):
        import torch
        torch.set_num_threads(threads)
        self.lang = lang

    def load(self):
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        self.m = ChatterboxMultilingualTTS.from_local(f"{P}/chatterbox-mtl", "cpu")
        self.sr = self.m.sr
        self.synth("Hello.")

    def synth(self, text):
        import torch
        with torch.inference_mode():
            return self.m.generate(text, language_id=self.lang).squeeze(0).numpy().astype(np.float32)


class Kitten2:
    sr = 24000

    def __init__(self, lang, threads, family="nano", weights="int8"):
        self.lang, self.threads, self.family, self.weights = lang, threads, family, weights

    def load(self):
        from kittenml import KittenTTS
        self.m = KittenTTS(f"{P}/kitten-tts-2-{self.family}", weights=self.weights)
        self.m.threads = self.threads              # ORT sessions are created lazily from .threads
        self.voice = VOICE["kitten2" + ("-mini" if self.family == "mini" else "")][self.lang]
        self.synth("Hallo." if self.lang == "de" else "Bonjour." if self.lang == "fr" else "Hello.")

    def synth(self, text):
        return np.asarray(self.m.generate(text, voice=self.voice), np.float32).reshape(-1)


def make(cand, lang, threads):
    if cand == "chatterbox-mtl":
        return Chatterbox(lang, threads)
    if cand.startswith("kitten2-"):
        parts = cand.split("-")          # kitten2-nano[-int4]
        return Kitten2(lang, threads, parts[1], parts[2] if len(parts) > 2 else "int8")
    raise SystemExit(cand)


def sentences(t):
    return [x for x in re.split(r"(?<=[.!?。！？])\s*", t) if x.strip()] or [t]


def pct(xs, q):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 4) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("lang")
    ap.add_argument("texts")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--condition", default="idle")
    ap.add_argument("--evict", action="store_true", help="cold: evict the model dir from the page cache before loading")
    a = ap.parse_args()
    t_start = time.perf_counter()
    ev = None
    if a.evict:
        import sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import evict
        ev = evict.main([MODEL_DIRS[a.cand.split("-")[0]] + (a.cand.split("-")[1] if a.cand.startswith("kitten2") else "")])
    items = [json.loads(x) for x in open(a.texts) if x.strip()]
    if a.limit:
        items = items[:a.limit]
    eng = make(a.cand, a.lang, a.threads)
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.perf_counter()
    eng.load()
    load_s = time.perf_counter() - t0
    tset = os.path.basename(a.texts).rsplit(".jsonl", 1)[0]
    out = os.path.join(ROOT, tset, time.strftime("%Y%m%d-%H%M%S") + f"-{a.cand}")
    os.makedirs(out + "/wav", exist_ok=True)
    rows = []
    for it in items:
        t = time.perf_counter()
        audio = eng.synth(it["text"])
        dt = time.perf_counter() - t
        dur = len(audio) / eng.sr
        sf.write(f"{out}/wav/{it['id']}.wav", audio, eng.sr)
        first = None
        play_end = stall = 0.0
        t = time.perf_counter()
        for k, s in enumerate(sentences(it["text"])):
            x = eng.synth(s)
            now = time.perf_counter() - t
            if first is None:
                first = play_end = now
            elif now > play_end:
                stall += now - play_end
                play_end = now
            play_end += len(x) / eng.sr
        rows.append({"id": it["id"], "category": it.get("category", ""), "text": it["text"], "chars": len(it["text"]),
                     "audio_s": round(dur, 3), "synth_s": round(dt, 4), "ttfa_full_s": round(dt, 4),
                     "rtf": round(dt / dur, 4) if dur else None, "ttfa_chunked_s": round(first, 4), "stall_chunked_s": round(stall, 4)})
        print(f"  {it['id']:14s} {dur:5.2f}s audio synth {dt * 1000:7.0f} ms  first {first * 1000:6.0f} ms", flush=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    def stat(k):
        xs = [r[k] for r in rows if r.get(k) is not None]
        return {"p50": pct(xs, .5), "p90": pct(xs, .9), "mean": round(statistics.fmean(xs), 4)} if xs else None
    s = {"texts": tset, "engine": a.cand, "tag": a.cand, "cand": a.cand, "threads": a.threads, "condition": a.condition,
         "lang": a.lang, "n": len(rows), "load_s": round(load_s, 2), "cold": bool(a.evict),
         "evicted_mib": round((ev["resident_before"] - ev["resident_after"]) / 2**20, 1) if ev else None,
         "start_to_ready_s": round(t0 - t_start + load_s, 2), "audio_s": round(sum(r["audio_s"] for r in rows), 2),
         "ttfa_full_s": stat("ttfa_full_s"), "ttfa_chunked_s": stat("ttfa_chunked_s"), "rtf": stat("rtf"),
         "stall_chunked_s": stat("stall_chunked_s"),
         "resources": {"rss_base_mib": round(rss0 / 1024, 1), "rss_peak_mib": round(rss / 1024, 1), "cpu_pct_mean": None},
         "roundtrip": None}
    with open(f"{out}/items.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(s, open(f"{out}/summary.json", "w"), indent=1, ensure_ascii=False)
    print("RUN_DIR", out)


if __name__ == "__main__":
    main()
