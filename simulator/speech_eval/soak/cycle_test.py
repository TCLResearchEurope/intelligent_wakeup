#!/usr/bin/env python3
"""Load / unload cycle test for a bundle (owner: devops): does unload-and-reload leak?

    # in-process: N x (construct engine, 1 inference, delete, gc, malloc_trim), RSS after each cycle
    speech_eval/soak/cycle_test.py inproc <bundle> --cycles 200 --out DIR
    # kill-and-reload: N x spawn run.py (1 inference), SIGKILL right after the result; ready/result time per
    # cycle, MemAvailable and /dev/shm entries before/after (leftovers outside the process)
    speech_eval/soak/cycle_test.py proc <bundle> --cycles 50 --out DIR
Output: DIR/<mode>.csv + DIR/<mode>.json (slope of RSS over cycles, first/last, peak).
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import gc
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DELIV = os.path.join(REPO, "deliverables", "speech-models")
sys.path.insert(0, os.path.join(DELIV, "_runtime"))


def rss_kib() -> tuple[int, int]:
    rss = anon = 0
    with open("/proc/self/status") as f:
        for ln in f:
            if ln.startswith("VmRSS:"):
                rss = int(ln.split()[1])
            elif ln.startswith("RssAnon:"):
                anon = int(ln.split()[1])
    return rss, anon


def memavail_kib() -> int:
    with open("/proc/meminfo") as f:
        for ln in f:
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1])
    return 0


def slope(ys):
    xs = list(range(len(ys)))
    if len(xs) < 3:
        return float("nan")
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def selftest_input(man):
    st = man["selftest"]["input"]
    return os.path.join(man["weights_dir"], st[1:]) if st.startswith("@") else st


def inproc(a, man, bdir) -> dict:
    import speechbundle as sb
    libc = ctypes.CDLL("libc.so.6")
    inp = selftest_input(man)
    rows = []
    wdir = man["weights_dir"]
    if man["task"] == "asr":
        audio, sr = sb.read_wav(inp)
        audio = sb.resample(audio, sr)
    base = rss_kib()
    for i in range(a.cycles):
        t0 = time.monotonic()
        if man["task"] == "asr":
            eng = sb.ASR_ENGINES[man["runtime"]["engine"]](man["runtime"]["config"], wdir, a.threads, None)
            t1 = time.monotonic()
            out = eng.transcribe(audio, False)["text"]
        else:
            eng = sb.TTS_ENGINES[man["runtime"]["engine"]](man["runtime"]["config"], wdir, a.threads)
            t1 = time.monotonic()
            out = len(eng.synth(inp, None, 1.0)[0])
        t2 = time.monotonic()
        loaded = rss_kib()
        del eng
        gc.collect()
        if a.trim:
            libc.malloc_trim(0)
        after = rss_kib()
        rows.append({"cycle": i, "load_s": round(t1 - t0, 4), "infer_s": round(t2 - t1, 4),
                     "rss_loaded_mib": round(loaded[0] / 1024, 1), "rss_after_unload_mib": round(after[0] / 1024, 1),
                     "anon_after_unload_mib": round(after[1] / 1024, 1), "ok": bool(out)})
        if i % 20 == 0:
            print(rows[-1], file=sys.stderr, flush=True)
    after = [r["rss_after_unload_mib"] for r in rows]
    loaded = [r["rss_loaded_mib"] for r in rows]
    return {"rows": rows, "summary": {
        "cycles": len(rows), "fails": sum(not r["ok"] for r in rows), "rss_before_first_load_mib": round(base[0] / 1024, 1),
        "rss_after_unload_first_mib": after[0], "rss_after_unload_last_mib": after[-1],
        "rss_after_unload_slope_mib_per_cycle": round(slope(after), 3),
        "rss_after_unload_slope_last_half_mib_per_cycle": round(slope(after[len(after) // 2:]), 3),
        "rss_loaded_first_mib": loaded[0], "rss_loaded_last_mib": loaded[-1], "rss_loaded_max_mib": max(loaded),
        "load_s_median": round(statistics.median(r["load_s"] for r in rows), 4),
        "load_s_first": rows[0]["load_s"], "load_s_last10_median": round(statistics.median(r["load_s"] for r in rows[-10:]), 4),
        "malloc_trim": a.trim}}


def proc(a, man, bdir) -> dict:
    inp = selftest_input(man)
    py = os.path.join(REPO, ".venv", "bin", "python")
    tmp = tempfile.mkdtemp()
    cmd = [py, os.path.join(bdir, "run.py"), "--print-markers", "--threads", str(a.threads)]
    cmd += [inp] if man["task"] == "asr" else ["-o", os.path.join(tmp, "o.wav"), inp]
    marker = "TEXT" if man["task"] == "asr" else "AUDIO"
    rows = []
    shm0 = len(os.listdir("/dev/shm"))
    ma0 = memavail_kib()
    for i in range(a.cycles):
        t0 = time.monotonic()
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, close_fds=True)
        ready = res = None
        for ln in p.stderr:
            if ln.startswith("READY") and ready is None:
                ready = time.monotonic() - t0
            if ln.startswith(marker):
                res = time.monotonic() - t0
                break
        p.send_signal(signal.SIGKILL)
        p.wait()
        rows.append({"cycle": i, "ready_s": round(ready or -1, 4), "result_s": round(res or -1, 4),
                     "memavail_mib": memavail_kib() // 1024, "shm_entries": len(os.listdir("/dev/shm")),
                     "ok": res is not None})
    rs = [r["ready_s"] for r in rows if r["ok"]]
    return {"rows": rows, "summary": {
        "cycles": len(rows), "fails": sum(not r["ok"] for r in rows),
        "ready_s_median": round(statistics.median(rs), 4) if rs else None,
        "ready_s_p90": round(sorted(rs)[int(0.9 * (len(rs) - 1))], 4) if rs else None,
        "ready_s_slope_per_cycle": round(slope(rs), 5) if rs else None,
        "memavail_start_mib": ma0 // 1024, "memavail_end_mib": rows[-1]["memavail_mib"],
        "shm_entries_start": shm0, "shm_entries_end": rows[-1]["shm_entries"],
        "note": "MemAvailable is system-wide (other jobs move it); a per-process leak cannot survive SIGKILL"}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["inproc", "proc"])
    ap.add_argument("bundle")
    ap.add_argument("--cycles", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--trim", action="store_true", help="malloc_trim(0) after each unload (inproc)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bdir = a.bundle if os.path.isdir(a.bundle) else os.path.join(DELIV, a.bundle)
    man = json.load(open(os.path.join(bdir, "manifest.json")))
    r = (inproc if a.mode == "inproc" else proc)(a, man, bdir)
    os.makedirs(a.out, exist_ok=True)
    tag = a.mode + ("-trim" if a.trim else "")
    with open(os.path.join(a.out, f"cycle-{tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(r["rows"][0]))
        w.writeheader()
        w.writerows(r["rows"])
    r["summary"].update({"bundle": man["name"], "mode": a.mode, "threads": a.threads,
                         "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    json.dump(r["summary"], open(os.path.join(a.out, f"cycle-{tag}.json"), "w"), indent=1)
    print(json.dumps(r["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
