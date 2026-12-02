#!/usr/bin/env python3
"""Dictation (long-form ASR) soak through the bundles' own CLI (owner: devops).

    # 1. long-form inputs: LibriSpeech test-clean chapters (consecutive utterances, 0.3 s gaps) -> wav + ref
    speech_eval/soak/dictation_soak.py prep --out DIR [--manifest ls-test-clean] [--max-chapters 0]
    # 2. soak: the ASR bundle (`run.py --stdin --json --long`, one long-lived process) gets one chapter after
    #    another; in parallel the TTS bundle (`run.py --stdin --json`, its own process) speaks one reply every
    #    --tts-every s. Each child's RSS/PSS/anon is sampled separately -> tells which engine grows.
    speech_eval/soak/dictation_soak.py run --inputs DIR --asr-bundle asr-en-... [--tts-bundle tts-en-...] \
        --minutes 65 --speedup 10 --out reports/speech/data/devops/soak/<name>
    # 3. summary (+ 10-min buckets, least-squares slopes)
    speech_eval/soak/dictation_soak.py report reports/speech/data/devops/soak/<name>

Pacing: a chapter of A s audio is sent every max(A / speedup, previous decode) s ("speedup 10" = ten dictating users'
worth of audio per wall second, at ~4 % CPU duty for Parakeet). Background LLM load is started by the caller
(see dictation_soak.sh). WER: lowercase, punctuation stripped, simple edit distance (LibriSpeech refs are already
normalised upper-case words), so absolute values are slightly pessimistic vs Whisper-normalised WER.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import wave

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DELIV = os.path.join(REPO, "deliverables", "speech-models")
PAGE = os.sysconf("SC_PAGE_SIZE")


# ------------------------------------------------------------------ prep
def prep(a) -> int:
    os.makedirs(a.out, exist_ok=True)
    man = f"/srv/llm/benchmarks/speech/manifests/{a.manifest}.jsonl"
    chapters: dict[str, list] = {}
    for ln in open(man):
        rec = json.loads(ln)
        for s in rec["segments"]:
            ch = "-".join(s["id"].split("-")[:2])
            chapters.setdefault(ch, []).append(s)
    n = 0
    gap = b"\x00\x00" * int(0.3 * 16000)
    for ch, segs in sorted(chapters.items()):
        segs.sort(key=lambda s: s["id"])
        frames, refs = [], []
        for s in segs:
            with wave.open(s["audio"]) as w:
                assert w.getframerate() == 16000 and w.getsampwidth() == 2 and w.getnchannels() == 1
                frames.append(w.readframes(w.getnframes()))
            refs.append(s["text"])
        dst = os.path.join(a.out, f"{ch}.wav")
        with wave.open(dst, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(gap.join(frames))
        with open(os.path.join(a.out, f"{ch}.txt"), "w") as f:
            f.write(" ".join(refs) + "\n")
        n += 1
        if a.max_chapters and n >= a.max_chapters:
            break
    durs = [wave.open(p).getnframes() / 16000 for p in glob.glob(os.path.join(a.out, "*.wav"))]
    print(f"{n} chapters, {sum(durs) / 3600:.2f} h, {min(durs):.0f}-{max(durs):.0f} s each -> {a.out}")
    return 0


# ------------------------------------------------------------------ helpers
def norm(t: str) -> list[str]:
    t = t.lower().replace("’", "'")
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    return t.split()


def wer_counts(ref: list[str], hyp: list[str]) -> tuple[int, int]:
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
            prev, d[j] = d[j], cur
    return d[len(hyp)], len(ref)


def proc_mem(pid: int) -> dict:
    out = {}
    try:
        with open(f"/proc/{pid}/status") as f:
            for ln in f:
                k, _, v = ln.partition(":")
                if k in ("VmRSS", "VmHWM", "RssAnon", "RssFile", "VmSwap", "Threads"):
                    out[k] = int(v.split()[0])
        with open(f"/proc/{pid}/smaps_rollup") as f:
            for ln in f:
                if ln.startswith("Pss:"):
                    out["Pss"] = int(ln.split()[1])
    except OSError:
        pass
    return out


def memavail() -> int:
    with open("/proc/meminfo") as f:
        for ln in f:
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1])
    return 0


class Child:
    """A bundle's run.py --stdin --json process; requests are answered in order, one JSON line each."""

    def __init__(self, name, args, py, log):
        self.cmd = [py, os.path.join(DELIV, name, "run.py"), "--stdin", "--json", "--print-markers"] + args
        self.p = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, "w"),
                                  text=True, bufsize=1, close_fds=True)
        self.pending: list[tuple[float, dict]] = []
        self.lock = threading.Lock()
        self.results: list[dict] = []
        self.th = threading.Thread(target=self._read, daemon=True)
        self.th.start()

    def send(self, line: str, meta: dict):
        with self.lock:
            self.pending.append((time.monotonic(), meta))
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def _read(self):
        for ln in self.p.stdout:
            t = time.monotonic()
            with self.lock:
                t0, meta = self.pending.pop(0) if self.pending else (t, {})
            try:
                j = json.loads(ln)
            except json.JSONDecodeError:
                j = {"raw": ln.strip()}
            j.update(meta)
            j["wall_s"] = round(t - t0, 4)
            self.results.append(j)

    def busy(self) -> int:
        with self.lock:
            return len(self.pending)

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(30)
        except Exception:
            self.p.kill()


# ------------------------------------------------------------------ run
def run(a) -> int:
    os.makedirs(a.out, exist_ok=True)
    wavs = sorted(glob.glob(os.path.join(a.inputs, "*.wav")))
    refs = {w: open(w[:-4] + ".txt").read().strip() for w in wavs}
    durs = {w: wave.open(w).getnframes() / 16000 for w in wavs}
    asr = Child(a.asr_bundle, ["--long", "--threads", str(a.asr_threads)], a.python, os.path.join(a.out, "asr.stderr"))
    tts = None
    if a.tts_bundle:
        tdir = os.path.join(a.out, "_tts_out")
        os.makedirs(tdir, exist_ok=True)
        tts = Child(a.tts_bundle, ["-o", tdir, "--threads", str(a.tts_threads)], a.python,
                    os.path.join(a.out, "tts.stderr"))
        lines = [json.loads(ln)["text"] if ln.startswith("{") else ln.strip()
                 for ln in open(a.tts_lines) if ln.strip()]
    t_start = time.monotonic()
    t_end = t_start + a.minutes * 60
    resf = open(os.path.join(a.out, "res.csv"), "w", newline="")
    rw = csv.writer(resf)
    rw.writerow(["t_s", "memavail_mib", "asr_rss_mib", "asr_pss_mib", "asr_anon_mib", "asr_file_mib", "asr_swap_mib",
                 "asr_threads", "tts_rss_mib", "tts_pss_mib", "tts_anon_mib", "tts_file_mib", "tts_swap_mib",
                 "asr_done", "tts_done"])
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            ma = proc_mem(asr.p.pid)
            mt = proc_mem(tts.p.pid) if tts else {}
            f = lambda m, k: round(m.get(k, 0) / 1024, 1)  # noqa: E731
            rw.writerow([round(time.monotonic() - t_start, 1), memavail() // 1024,
                         f(ma, "VmRSS"), f(ma, "Pss"), f(ma, "RssAnon"), f(ma, "RssFile"), f(ma, "VmSwap"),
                         ma.get("Threads", 0), f(mt, "VmRSS"), f(mt, "Pss"), f(mt, "RssAnon"), f(mt, "RssFile"),
                         f(mt, "VmSwap"), len(asr.results), len(tts.results) if tts else 0])
            resf.flush()
            stop.wait(a.sample_every)

    st = threading.Thread(target=sampler, daemon=True)
    st.start()
    i, ti = 0, 0
    next_asr, next_tts = t_start, t_start + 2
    while time.monotonic() < t_end:
        now = time.monotonic()
        if asr.p.poll() is not None:
            print(f"ASR child died rc={asr.p.returncode}", file=sys.stderr)
            break
        if now >= next_asr and asr.busy() == 0:
            w = wavs[i % len(wavs)]
            asr.send(w, {"idx": i, "t_sent": round(now - t_start, 2), "chapter": os.path.basename(w)[:-4]})
            next_asr = now + durs[w] / a.speedup
            i += 1
        if tts and now >= next_tts and tts.busy() == 0:
            tts.send(lines[ti % len(lines)], {"idx": ti, "t_sent": round(now - t_start, 2)})
            next_tts = now + a.tts_every
            ti += 1
        time.sleep(0.05)
    deadline = time.monotonic() + 120
    while (asr.busy() or (tts and tts.busy())) and time.monotonic() < deadline:
        time.sleep(0.2)
    stop.set()
    st.join(10)
    rc_asr = asr.p.poll()
    asr.close()
    if tts:
        tts.close()
    with open(os.path.join(a.out, "asr.jsonl"), "w") as f:
        for r in asr.results:
            if "text" in r and r.get("file") in refs:
                e, n = wer_counts(norm(refs[r["file"]]), norm(r["text"]))
                r["err"], r["nref"] = e, n
            r.pop("segments", None) if not a.keep_segments else None
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if tts:
        with open(os.path.join(a.out, "tts.jsonl"), "w") as f:
            for r in tts.results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for p in glob.glob(os.path.join(a.out, "_tts_out", "*.wav")):
            os.unlink(p)
    meta = {"asr_bundle": a.asr_bundle, "tts_bundle": a.tts_bundle, "minutes": a.minutes, "speedup": a.speedup,
            "asr_threads": a.asr_threads, "tts_threads": a.tts_threads, "tts_every": a.tts_every,
            "inputs": a.inputs, "n_inputs": len(wavs), "input_hours": round(sum(durs.values()) / 3600, 3),
            "asr_sent": i, "tts_sent": ti, "asr_child_alive_at_end": rc_asr is None,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(time.time() - (time.monotonic() - t_start)))}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(json.dumps(meta))
    return 0


# ------------------------------------------------------------------ report
def slope(xs, ys):
    if len(xs) < 3:
        return float("nan")
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else float("nan")


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q / 100 * (len(v) - 1))))] if v else float("nan")


def report(a) -> int:
    d = a.dir
    asr = [json.loads(ln) for ln in open(os.path.join(d, "asr.jsonl"))]
    tts = [json.loads(ln) for ln in open(os.path.join(d, "tts.jsonl"))] if os.path.exists(os.path.join(d, "tts.jsonl")) else []
    res = list(csv.DictReader(open(os.path.join(d, "res.csv"))))
    meta = json.load(open(os.path.join(d, "meta.json")))
    ok = [r for r in asr if "text" in r]
    errs = len(asr) - len(ok)
    rep = {"meta": meta, "asr_requests": len(asr), "asr_errors": errs,
           "audio_h_processed": round(sum(r["audio_s"] for r in ok) / 3600, 3)}
    if ok:
        rep["wer_pct"] = round(100 * sum(r["err"] for r in ok if "err" in r) / max(1, sum(r["nref"] for r in ok if "nref" in r)), 2)
        rtf = [r["rtf"] for r in ok]
        rep["rtf_p50"], rep["rtf_p90"] = round(pct(rtf, 50), 4), round(pct(rtf, 90), 4)
        rep["decode_s_p50"], rep["decode_s_p90"] = round(pct([r["decode_s"] for r in ok], 50), 3), round(pct([r["decode_s"] for r in ok], 90), 3)
        rep["rtf_slope_per_h"] = round(slope([r["t_sent"] / 3600 for r in ok], rtf) , 5)
    if tts:
        tok = [r for r in tts if "ttfa_s" in r]
        rep["tts_requests"], rep["tts_errors"] = len(tts), len(tts) - len(tok)
        if tok:
            rep["tts_ttfa_p50"], rep["tts_ttfa_p90"] = round(pct([r["ttfa_s"] for r in tok], 50), 3), round(pct([r["ttfa_s"] for r in tok], 90), 3)
            rep["tts_rtf_p50"] = round(pct([r["rtf"] for r in tok], 50), 4)
            rep["tts_ttfa_slope_per_h"] = round(slope([r["t_sent"] / 3600 for r in tok], [r["ttfa_s"] for r in tok]), 4)
    ts = [float(r["t_s"]) / 3600 for r in res]
    for who in ("asr", "tts"):
        for k in ("rss", "pss", "anon"):
            col = [float(r[f"{who}_{k}_mib"]) for r in res]
            if not any(col):
                continue
            rep[f"{who}_{k}_start_mib"] = col[min(len(col) - 1, 2)]
            rep[f"{who}_{k}_end_mib"] = col[-1]
            rep[f"{who}_{k}_max_mib"] = max(col)
            rep[f"{who}_{k}_slope_mib_per_h"] = round(slope(ts, col), 1)
            half = [(t, c) for t, c in zip(ts, col) if t >= ts[-1] / 2]
            rep[f"{who}_{k}_slope_2nd_half_mib_per_h"] = round(slope([h[0] for h in half], [h[1] for h in half]), 1)
    rep["memavail_min_mib"] = min(int(r["memavail_mib"]) for r in res)
    buckets = {}
    for r in ok:
        b = int(r["t_sent"] // 600)
        buckets.setdefault(b, []).append(r)
    rows = []
    for b, rr in sorted(buckets.items()):
        rs = [x for x in res if b * 600 <= float(x["t_s"]) < (b + 1) * 600]
        rows.append({"min": b * 10, "n": len(rr), "rtf_p50": round(pct([x["rtf"] for x in rr], 50), 4),
                     "wer": round(100 * sum(x.get("err", 0) for x in rr) / max(1, sum(x.get("nref", 0) for x in rr)), 2),
                     "asr_rss_end": rs[-1]["asr_rss_mib"] if rs else None,
                     "tts_rss_end": rs[-1]["tts_rss_mib"] if rs else None})
    rep["buckets_10min"] = rows
    json.dump(rep, open(os.path.join(d, "summary.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep")
    p.add_argument("--out", required=True)
    p.add_argument("--manifest", default="ls-test-clean")
    p.add_argument("--max-chapters", type=int, default=0)
    r = sp.add_parser("run")
    r.add_argument("--inputs", required=True)
    r.add_argument("--asr-bundle", required=True)
    r.add_argument("--tts-bundle")
    r.add_argument("--tts-lines", default="/srv/llm/benchmarks/speech/tts/tts-soak-en.jsonl")
    r.add_argument("--tts-every", type=float, default=10.0)
    r.add_argument("--minutes", type=float, default=65)
    r.add_argument("--speedup", type=float, default=10.0)
    r.add_argument("--asr-threads", type=int, default=4)
    r.add_argument("--tts-threads", type=int, default=4)
    r.add_argument("--sample-every", type=float, default=5.0)
    r.add_argument("--python", default=os.path.join(REPO, ".venv", "bin", "python"))
    r.add_argument("--keep-segments", action="store_true")
    r.add_argument("--out", required=True)
    q = sp.add_parser("report")
    q.add_argument("dir")
    a = ap.parse_args()
    return {"prep": prep, "run": run, "report": report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
