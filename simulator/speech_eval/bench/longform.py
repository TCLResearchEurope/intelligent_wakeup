#!/usr/bin/env python3
"""Long-form dictation runner for sherpa-onnx ASR models (owner: asr, phase 2).

A dictation recording (minutes) is fed in real time order; the chunking strategy decides when a
piece is decoded:
  vad          Silero VAD (sherpa), pieces end at pauses (min_silence --min-sil, max --max-seg s);
               each piece is decoded as soon as the VAD emits it  -> partial results per sentence
  fixed:W      hard W-second windows, decoded when the window is complete (no overlap; words cut at
               the boundary count as errors) -> partial results every W s
  online       streaming (Online*) models: 100 ms chunks, native partials, endpointing
Simulated timeline (one decoder thread pool, compute measured for real): piece i is available at
avail_i (VAD emission / window end), decoding starts at max(avail_i, finish_{i-1}). At push-to-talk
release (= end of audio) the VAD is flushed; latency_after_release = finish_last - audio_end.
Scores: WER/CER (asr_bench normalisation) and written-form PC-WER/PC-CER (casing + punctuation,
asr_bench.scoring.pc_tokens) on the whole recording.

Run from the bench repo under bench.lock:
  uv run python ../intelligent_wakeup-sim/speech_eval/bench/longform.py -s long-de --model DIR --lang de \
     --strategy vad --threads 4 --tag NAME [--limit N]
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.getcwd())
from asr_bench import corpora  # noqa: E402
from asr_bench.engines import build_sherpa, detect_kind  # noqa: E402
from asr_bench.scoring import Score, guess_lang, pc_tokens, tokens  # noqa: E402

SR = 16000
OUT = "/home/tcl/projects/intelligent_wakeup-sim/reports/speech/data/asr/phase2"
VAD_MODEL = "/srv/llm/models/asr/silero_vad.onnx"


def timeline(r: dict) -> tuple[np.ndarray, str]:
    """Audio + punctuated reference of one long recording (one long file, or per-segment files
    concatenated with the manifest's gap, default 0.4 s)."""
    segs = sorted(r["segments"], key=lambda s: s["start"])
    sep = "" if r.get("lang", "").startswith("zh") or (segs and segs[0].get("lang", "").startswith("zh")) else " "
    ref = sep.join(s["text"].strip() for s in segs)
    if r.get("audio"):
        return corpora.read_audio(r["audio"], 0, None, mixdown=r.get("mixdown", False)), ref
    parts, t = [], 0.0
    for s in segs:
        if s["start"] > t:
            parts.append(np.zeros(int((s["start"] - t) * SR), np.float32))
        pcm = corpora.read_audio(s["audio"], 0, None)
        parts.append(pcm)
        t = s["start"] + len(pcm) / SR
    return np.concatenate(parts), ref


class Offline:
    def __init__(self, rec):
        self.rec = rec

    def decode(self, pcm: np.ndarray) -> tuple[str, float]:
        t0 = time.perf_counter()
        s = self.rec.create_stream()
        s.accept_waveform(SR, pcm)
        self.rec.decode_stream(s)
        return s.result.text.strip(), time.perf_counter() - t0


def pieces_vad(pcm: np.ndarray, min_sil: float, max_seg: float, thr: float):
    """Yields (start_s, end_s, avail_s, samples) as the VAD would emit them in real time."""
    import sherpa_onnx
    c = sherpa_onnx.VadModelConfig()
    c.silero_vad.model = VAD_MODEL
    c.silero_vad.threshold = thr
    c.silero_vad.min_silence_duration = min_sil
    c.silero_vad.min_speech_duration = 0.25
    c.silero_vad.max_speech_duration = max_seg
    c.sample_rate = SR
    c.num_threads = 1
    vad = sherpa_onnx.VoiceActivityDetector(c, buffer_size_in_seconds=max(60, max_seg * 3))
    step = 512
    out = []
    for i in range(0, len(pcm), step):
        vad.accept_waveform(pcm[i:i + step])
        now = min(len(pcm), i + step) / SR
        while not vad.empty():
            f = vad.front
            out.append((f.start / SR, f.start / SR + len(f.samples) / SR, now, np.array(f.samples, np.float32)))
            vad.pop()
    vad.flush()
    end = len(pcm) / SR
    while not vad.empty():
        f = vad.front
        out.append((f.start / SR, f.start / SR + len(f.samples) / SR, end, np.array(f.samples, np.float32)))
        vad.pop()
    return out


def pieces_fixed(pcm: np.ndarray, w: float):
    n = int(w * SR)
    return [(i / SR, min(len(pcm), i + n) / SR, min(len(pcm), i + n) / SR, pcm[i:i + n]) for i in range(0, len(pcm), n)]


def run_offline(dec: Offline, pcm: np.ndarray, pieces) -> dict:
    finish, texts, lags, comp = 0.0, [], [], 0.0
    for st, en, avail, x in pieces:
        if len(x) < int(0.1 * SR):
            continue
        txt, dt = dec.decode(x)
        comp += dt
        finish = max(avail, finish) + dt
        lags.append(finish - en)
        if txt:
            texts.append(txt)
    end = len(pcm) / SR
    return {"texts": texts, "compute_s": comp, "latency_after_release_s": max(0.0, finish - end),
            "partial_lag_p50_s": statistics.median(lags) if lags else None, "pieces": len(lags)}


def run_online(rec, pcm: np.ndarray) -> dict:
    s = rec.create_stream()
    step = int(0.1 * SR)
    texts, comp, finish = [], 0.0, 0.0
    for i in range(0, len(pcm), step):
        s.accept_waveform(SR, pcm[i:i + step])
        t0 = time.perf_counter()
        while rec.is_ready(s):
            rec.decode_stream(s)
        dt = time.perf_counter() - t0
        comp += dt
        finish = max((i + step) / SR, finish) + dt
        if rec.is_endpoint(s):
            t = rec.get_result(s).strip()
            if t:
                texts.append(t)
            rec.reset(s)
    t0 = time.perf_counter()                       # PTT release: flush
    s.accept_waveform(SR, np.zeros(int(0.8 * SR), np.float32))
    s.input_finished()
    while rec.is_ready(s):
        rec.decode_stream(s)
    t = rec.get_result(s).strip()
    dt = time.perf_counter() - t0
    comp += dt
    if t:
        texts.append(t)
    end = len(pcm) / SR
    return {"texts": texts, "compute_s": comp, "latency_after_release_s": max(finish, end) + dt - end,
            "partial_lag_p50_s": None, "pieces": len(texts)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--set", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind")
    ap.add_argument("--lang", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--strategy", default="vad", help="vad | fixed:W | online")
    ap.add_argument("--min-sil", type=float, default=0.3)
    ap.add_argument("--max-seg", type=float, default=20.0)
    ap.add_argument("--vad-thr", type=float, default=0.5)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tag", default="")
    ap.add_argument("--condition", default="idle")
    a = ap.parse_args()
    recs = corpora.load(a.set)[: a.limit or None]
    lang = guess_lang(a.set, recs)
    kind = a.kind or detect_kind(a.model)
    t0 = time.perf_counter()
    rec, online = build_sherpa(a.model, kind, a.threads, "cpu", a.lang)
    load_s = time.perf_counter() - t0
    if online:
        a.strategy = "online"
    dec = Offline(rec)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    model = os.path.basename(a.model.rstrip("/")).replace("sherpa-onnx-", "")
    odir = os.path.join(OUT, "longform", f"{stamp}-{a.set}-{model}-{a.strategy.replace(':', '')}{('-' + a.tag) if a.tag else ''}")
    os.makedirs(odir, exist_ok=True)
    sc, pc = Score(lang=lang), Score(lang=lang)
    audio_s = comp = 0.0
    lats, lags = [], []
    with open(os.path.join(odir, "hyp.jsonl"), "w") as f:
        for r in recs:
            pcm, ref = timeline(r)
            if a.strategy == "online":
                res = run_online(rec, pcm)
            elif a.strategy == "vad":
                res = run_offline(dec, pcm, pieces_vad(pcm, a.min_sil, a.max_seg, a.vad_thr))
            elif a.strategy.startswith("fixed:"):
                res = run_offline(dec, pcm, pieces_fixed(pcm, float(a.strategy.split(":")[1])))
            else:
                raise SystemExit(f"unknown strategy {a.strategy}")
            hyp = ("" if lang == "zh" else " ").join(res.pop("texts"))
            c1 = sc.add_pair(tokens(ref, lang), tokens(hyp, lang))
            c2 = pc.add_pair(pc_tokens(ref, lang), pc_tokens(hyp, lang))
            dur = len(pcm) / SR
            audio_s += dur; comp += res["compute_s"]
            lats.append(res["latency_after_release_s"])
            if res["partial_lag_p50_s"] is not None:
                lags.append(res["partial_lag_p50_s"])
            f.write(json.dumps({"id": r["id"], "dur": round(dur, 2), "err": c1.as_dict(), "pc_err": c2.as_dict(),
                                **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()},
                                "ref": ref, "hyp": hyp}, ensure_ascii=False) + "\n")
            print(f"  {r['id']} {dur:.0f}s err {c1.wer:.1f} pc {c2.wer:.1f} lat {res['latency_after_release_s']:.2f}s", flush=True)
    q = lambda v, p: round(float(np.percentile(v, p)), 3) if v else None
    summ = {"set": a.set, "lang": lang, "model": model, "kind": kind, "strategy": a.strategy, "threads": a.threads,
            "tag": a.tag, "condition": a.condition, "started": stamp, "recordings": len(recs),
            "audio_min": round(audio_s / 60, 1), "metric": "CER" if lang == "zh" else "WER",
            "err": round(sc.all.wer, 2), "pc_err": round(pc.all.wer, 2), "err_detail": sc.all.as_dict(),
            "pc_detail": pc.all.as_dict(), "rtf": round(comp / audio_s, 4), "load_s": round(load_s, 2),
            "lat_release_p50_s": q(lats, 50), "lat_release_p90_s": q(lats, 90),
            "partial_lag_p50_s": q(lags, 50), "rss_peak_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            "vad": {"min_sil": a.min_sil, "max_seg": a.max_seg, "thr": a.vad_thr} if a.strategy == "vad" else None,
            "run": odir}
    json.dump(summ, open(os.path.join(odir, "summary.json"), "w"), indent=1, ensure_ascii=False)
    with open(os.path.join(OUT, "longform.jsonl"), "a") as f:
        f.write(json.dumps(summ, ensure_ascii=False) + "\n")
    print(json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()
