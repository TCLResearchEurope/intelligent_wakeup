#!/usr/bin/env python3
"""Cold / warm load-time harness (owner: devops). Stdlib only, no root.

Runs any command N times cold (model files evicted from the page cache with posix_fadvise DONTNEED, see
evict.py) and M times warm (files cached, process restarted) and reports per run:

  spawn_s         fork+exec done (Popen returned)                        [from t0 = just before spawn]
  ready_s         first stdout/stderr line matching --ready REGEX (model loaded); default = first result
  first_result_s  first line matching --result REGEX; default = process exit (one-shot CLIs)
  exit_s          process exit (or kill after --stop-after result/ready)
  peak_rss_mib    peak RSS of the whole process tree (sampled every --interval s, summed over descendants)
  maxrss_mib      kernel ru_maxrss from wait4 (max over the child and its reaped descendants; exact peak of
                  the largest single process)
  resident_pct    % of the --evict files resident in the page cache right before the run
  rc

Usage
    # one-shot CLI, ready marker printed after model load, result = the transcript line
    scripts/speech/loadtime.py --cold 3 --warm 3 \
        --evict /srv/llm/speech-bundles/asr-en-parakeet-tdt-0.6b-v2-int8 \
        --ready '^READY' --result '^TEXT' --json out.json -- \
        deliverables/speech-models/asr-en-parakeet-tdt-0.6b-v2-int8/run.py --print-markers in.wav
    # a server: stop it once it answered the first request (--stop-after result), result marker in its log
    scripts/speech/loadtime.py --cold 2 --warm 2 --evict MODEL_DIR --ready 'listening' --stop-after ready -- server ...

  --evict also takes runtime directories (e.g. .venv/lib/python3.12/site-packages/onnxruntime) to measure a
  "full cold" start (shared libraries + Python modules uncached), the realistic case after the BU killed the
  process under memory pressure and the LLM then pushed everything out of the page cache.
  Under bench.lock for numbers you publish (TEAM.md rule 3).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evict as _evict  # noqa: E402

PAGE = os.sysconf("SC_PAGE_SIZE")


def _children() -> dict[int, list[int]]:
    ch: dict[int, list[int]] = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                s = f.read()
            ppid = int(s[s.rindex(")") + 2:].split()[1])
        except (OSError, ValueError):
            continue
        ch.setdefault(ppid, []).append(int(d))
    return ch


def tree_rss(root: int) -> int:
    ch, todo, tot = _children(), [root], 0
    seen = set()
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        todo += ch.get(p, [])
        try:
            with open(f"/proc/{p}/statm") as f:
                tot += int(f.read().split()[1]) * PAGE
        except (OSError, ValueError, IndexError):
            pass
    return tot


def one_run(cmd, args, cold: bool, idx: int) -> dict:
    env = dict(os.environ)
    ev = None
    if args.evict:
        if cold:
            ev = _evict.run(args.evict, check_only=False, quiet=True)["summary"]
        res = _evict.run(args.evict, check_only=True, quiet=True)["summary"]
    else:
        res = None
    ready_re = re.compile(args.ready) if args.ready else None
    result_re = re.compile(args.result) if args.result else None
    marks: dict[str, float] = {}
    lines: list[str] = []
    lock = threading.Lock()
    done = threading.Event()
    stdin = open(args.stdin, "rb") if args.stdin else subprocess.DEVNULL

    t0 = time.monotonic()
    p = subprocess.Popen(cmd, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
                         start_new_session=True, close_fds=True)
    t_spawn = time.monotonic() - t0

    def reader(stream, tag):
        for raw in iter(stream.readline, b""):
            t = time.monotonic() - t0
            line = raw.decode(errors="replace").rstrip("\n")
            with lock:
                if len(lines) < args.keep_lines:
                    lines.append(f"{t:8.3f} {tag} {line}")
                if ready_re and "ready" not in marks and ready_re.search(line):
                    marks["ready"] = t
                if result_re and "result" not in marks and result_re.search(line):
                    marks["result"] = t
                stop = args.stop_after and args.stop_after in marks
            if stop and not done.is_set():
                done.set()
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

    th = [threading.Thread(target=reader, args=(p.stdout, "o"), daemon=True),
          threading.Thread(target=reader, args=(p.stderr, "e"), daemon=True)]
    for t in th:
        t.start()
    peak = 0
    deadline = t0 + args.timeout
    rusage = None
    status = None
    while True:
        try:
            pid, status, rusage = os.wait4(p.pid, os.WNOHANG)
        except ChildProcessError:
            break
        if pid:
            break
        peak = max(peak, tree_rss(p.pid))
        if time.monotonic() > deadline:
            os.killpg(p.pid, signal.SIGKILL)
            marks["timeout"] = time.monotonic() - t0
        time.sleep(args.interval)
    t_exit = time.monotonic() - t0
    try:   # leftovers of the session (servers that spawned workers)
        os.killpg(p.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    for t in th:
        t.join(2)
    p.returncode = os.waitstatus_to_exitcode(status) if status is not None else None
    if stdin is not subprocess.DEVNULL:
        stdin.close()
    r = {
        "run": idx, "mode": "cold" if cold else "warm",
        "spawn_s": round(t_spawn, 4),
        "ready_s": round(marks.get("ready", t_exit if not ready_re else float("nan")), 4),
        "first_result_s": round(marks.get("result", t_exit if not result_re else float("nan")), 4),
        "exit_s": round(t_exit, 4),
        "peak_rss_mib": round(peak / 2**20, 1),
        "maxrss_mib": round(rusage.ru_maxrss / 1024, 1) if rusage else None,
        "rc": p.returncode, "timeout": "timeout" in marks,
        "resident_pct": res["resident_after_pct"] if res else None,
        "evicted_mib": ev["resident_before_mib"] if ev else None,
    }
    if not ready_re:
        r["ready_s"] = r["first_result_s"]
    if args.verbose or (p.returncode not in (0, None) and not args.stop_after):
        print("\n".join(lines[-40:]), file=sys.stderr)
    r["tail"] = lines[-args.keep_tail:] if args.keep_tail else []
    return r


def summarise(rows: list[dict]) -> dict:
    out = {}
    for mode in ("cold", "warm"):
        rr = [r for r in rows if r["mode"] == mode]
        if not rr:
            continue
        s = {"n": len(rr), "fails": sum(1 for r in rr if r["rc"] not in (0, None, -15) or r["timeout"])}
        for k in ("spawn_s", "ready_s", "first_result_s", "exit_s", "peak_rss_mib", "maxrss_mib", "resident_pct"):
            v = [r[k] for r in rr if isinstance(r[k], (int, float)) and r[k] == r[k]]
            if v:
                s[k + "_median"] = round(statistics.median(v), 4)
                s[k + "_min"] = round(min(v), 4)
                s[k + "_max"] = round(max(v), 4)
        out[mode] = s
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cold", type=int, default=3, help="cold runs (evict before each)")
    ap.add_argument("--warm", type=int, default=3, help="warm runs (after one untimed priming run)")
    ap.add_argument("--evict", action="append", default=[], help="file/dir to evict for cold runs (repeatable)")
    ap.add_argument("--ready", help="regex on stdout/stderr marking 'model loaded'")
    ap.add_argument("--result", help="regex marking the first result (default: process exit)")
    ap.add_argument("--stop-after", choices=["ready", "result"], help="SIGTERM the process group after this mark")
    ap.add_argument("--stdin", help="file fed to the command's stdin")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--interval", type=float, default=0.05, help="RSS sampling interval (s)")
    ap.add_argument("--order", choices=["cold-first", "interleave"], default="cold-first")
    ap.add_argument("--no-prime", action="store_true", help="skip the untimed priming run before warm runs")
    ap.add_argument("--label", default="")
    ap.add_argument("--json", help="write {meta, runs, summary} here")
    ap.add_argument("--keep-lines", type=int, default=2000)
    ap.add_argument("--keep-tail", type=int, default=5, help="output lines stored per run in the JSON")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("missing -- command")
    if a.cold and not a.evict:
        print("loadtime: WARNING cold runs without --evict are not cold", file=sys.stderr)

    plan: list[bool] = []
    if a.order == "interleave":
        for i in range(max(a.cold, a.warm)):
            if i < a.cold:
                plan.append(True)
            if i < a.warm:
                plan.append(False)
    else:
        plan = [True] * a.cold + [False] * a.warm
    rows = []
    primed = a.no_prime
    hdr = f"{'run':>3} {'mode':4} {'spawn':>6} {'ready':>7} {'result':>7} {'exit':>7} {'peakRSS':>8} {'maxrss':>7} {'res%':>5} rc"
    print(hdr, file=sys.stderr)
    for i, cold in enumerate(plan):
        if not cold and not primed:
            one_run(cmd, a, False, -1)
            primed = True
        r = one_run(cmd, a, cold, i)
        rows.append(r)
        print(f"{i:3d} {r['mode']:4} {r['spawn_s']:6.3f} {r['ready_s']:7.3f} {r['first_result_s']:7.3f} "
              f"{r['exit_s']:7.3f} {r['peak_rss_mib']:8.1f} {r['maxrss_mib'] or 0:7.1f} "
              f"{r['resident_pct'] if r['resident_pct'] is not None else -1:5.1f} {r['rc']}", file=sys.stderr)
    summ = summarise(rows)
    meta = {"cmd": cmd, "evict": a.evict, "ready": a.ready, "result": a.result, "label": a.label,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host_memavail_gib": _memavail()}
    for mode, s in summ.items():
        print(f"{mode}: n={s['n']} fails={s['fails']} ready={s.get('ready_s_median')} s "
              f"first_result={s.get('first_result_s_median')} s exit={s.get('exit_s_median')} s "
              f"peak_rss={s.get('peak_rss_mib_median')} MiB (medians) resident_before={s.get('resident_pct_median')} %")
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump({"meta": meta, "runs": rows, "summary": summ}, f, indent=1)
    return 0 if all(s["fails"] == 0 for s in summ.values()) else 1


def _memavail() -> float | None:
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    return round(int(ln.split()[1]) / 2**20, 2)
    except OSError:
        pass
    return None


if __name__ == "__main__":
    sys.exit(main())
