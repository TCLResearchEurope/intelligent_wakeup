#!/usr/bin/env python3
"""Resource sampler for speech measurements (owner: devops). Stdlib only, no root needed.

Samples, every --interval seconds:
  * system: CPU% (all cores), MemAvailable, swap, amdgpu GTT/VRAM used (sysfs), gpu_metrics v3.0
    (socket/CPU/GFX/NPU power, temps, DRAM + NPU bandwidth, gfx/NPU clocks, NPU activity), Tctl (k10temp);
  * the *target* process group: the wrapped command and all its descendants (wrapper mode), and/or every
    process whose cmdline matches --match REGEX / is listed with --pid: summed RSS, PSS (smaps_rollup),
    CPU% (100 = one core), threads, GPU memory from amdgpu DRM fdinfo (gtt+vram, per DRM client, deduped),
    NPU buffer memory from amdxdna DRM fdinfo;
  * optionally each known service (gufo / omni / voice / stt) as its own column group (--services).

Writes one CSV row per sample (--csv) and a JSON summary with peaks and deltas vs the first sample
(--summary, also printed to stderr).

Wrapper (exit code is the command's):
    scripts/speech/memsample.py --csv peak.csv --summary peak.json -- uv run python my_asr.py ...
Monitor existing processes / the whole box until Ctrl-C or --duration:
    scripts/speech/memsample.py --services --match 'stt_worker' --duration 600 --csv soak_res.csv

Peak memory per TEAM.md = peak target RSS (CPU) + peak target GPU mem delta + peak NPU BO memory.
`gtt_used_gib` is system-wide (includes the LLM); use the per-group `gpu_gib` for the target's own share.
Note: RSS/PSS include the target's *CPU-side* mappings of GPU buffers only if they are mmapped; GPU memory is
reported separately and must not be double counted with sysfs GTT.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import signal
import struct
import subprocess
import sys
import time

CARD = "/sys/class/drm/card1/device"
PAGE = os.sysconf("SC_PAGE_SIZE")
TICKS = os.sysconf("SC_CLK_TCK")
GIB = 1 << 30

SERVICES = {   # same patterns as svc.sh
    "gufo": re.compile(r"^\S*/gufo serve "),
    "omni": re.compile(r"^\S*llama-omni-server( |$)"),
    "voice": re.compile(r"^\S*python\S* \S*/bin/voice-runtime --config config.toml\s*$"),
    "stt": re.compile(r"^\S*python3 \S*voice_runtime/stt_worker\.py"),
}


def _read(path: str, mode: str = "r"):
    try:
        with open(path, mode) as f:
            return f.read()
    except OSError:
        return b"" if "b" in mode else ""


def gpu_metrics() -> dict:
    """amdgpu gpu_metrics_v3_0 (Strix Halo). Same layout as voice_runtime/sysmon.py, plus the NPU (IPU) fields."""
    b = _read(f"{CARD}/gpu_metrics", "rb")
    if len(b) < 160 or b[2] != 3:
        return {}
    o = 4
    t_gfx, t_soc = struct.unpack_from("<HH", b, o)
    o = 4 + 4 + 32 + 2 + 4                       # temps(gfx,soc,core[16],skin), gfx/vcn activity
    ipu_act = struct.unpack_from("<8H", b, o); o += 16
    o += 32                                      # core c0
    dram_r, dram_w, ipu_r, ipu_w = struct.unpack_from("<4H", b, o); o += 8
    o = (o + 7) & ~7; o += 8                     # system clock counter
    sock, = struct.unpack_from("<I", b, o); ipu_p, = struct.unpack_from("<H", b, o + 4); o += 6
    o = (o + 3) & ~3
    _apu, gfx_p, _dgpu, cores_p = struct.unpack_from("<4I", b, o); o += 16 + 32 + 6
    gfxclk, _soc, _vpe, ipuclk, fclk, _vclk, uclk = struct.unpack_from("<7H", b, o)
    return {"t_gfx_c": t_gfx / 100, "t_soc_c": t_soc / 100, "socket_w": sock / 1000, "gfx_w": gfx_p / 1000,
            "cpu_w": cores_p / 1000, "npu_w": ipu_p / 1000, "dram_read_gbs": dram_r / 1000,
            "dram_write_gbs": dram_w / 1000, "npu_read_gbs": ipu_r / 1000, "npu_write_gbs": ipu_w / 1000,
            "npu_activity_max": max(ipu_act), "npu_activity_sum": sum(ipu_act),
            "gfxclk_mhz": gfxclk, "npuclk_mhz": ipuclk, "fclk_mhz": fclk, "uclk_mhz": uclk}


def _hwmon(name: str) -> str | None:
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        if _read(f"{h}/name").strip() == name:
            return h
    return None


K10 = _hwmon("k10temp")


def system_sample(prev: dict) -> dict:
    s: dict = {}
    rows = [l.split() for l in _read("/proc/stat").splitlines() if l.startswith("cpu ")]
    v = list(map(int, rows[0][1:9]))
    tot, idle = sum(v), v[3] + v[4]
    if "cpu" in prev:
        pt, pi = prev["cpu"]
        s["cpu_pct"] = round(100.0 * (1 - (idle - pi) / max(1, tot - pt)), 1)
    prev["cpu"] = (tot, idle)
    m = {}
    for l in _read("/proc/meminfo").splitlines():
        k, val = l.split(":", 1)
        m[k] = int(val.split()[0]) * 1024
    s["mem_avail_gib"] = round(m["MemAvailable"] / GIB, 3)
    s["mem_used_gib"] = round((m["MemTotal"] - m["MemAvailable"]) / GIB, 3)
    s["swap_used_gib"] = round((m["SwapTotal"] - m["SwapFree"]) / GIB, 3)
    for n in ("gtt", "vram"):
        s[f"{n}_used_gib"] = round(int(_read(f"{CARD}/mem_info_{n}_used") or 0) / GIB, 3)
    s.update(gpu_metrics())
    if K10:
        s["tctl_c"] = int(_read(f"{K10}/temp1_input") or 0) / 1000
    return s


def children_map() -> dict[int, list[int]]:
    ch: dict[int, list[int]] = {}
    for st in glob.glob("/proc/[0-9]*/stat"):
        t = _read(st)
        if not t:
            continue
        ppid = int(t[t.rfind(")") + 2:].split()[1])
        ch.setdefault(ppid, []).append(int(st.split("/")[2]))
    return ch


def descendants(root: int, ch: dict[int, list[int]]) -> set[int]:
    out, todo = set(), [root]
    while todo:
        p = todo.pop()
        if p in out:
            continue
        out.add(p)
        todo.extend(ch.get(p, []))
    return out


def cmdline(pid: int) -> str:
    return _read(f"/proc/{pid}/cmdline").replace("\0", " ").strip()


def drm_mem(pid: int) -> tuple[float, float]:
    """(amdgpu gtt+vram GiB, amdxdna GiB) from DRM fdinfo, one entry per DRM client id."""
    gpu: dict[str, int] = {}
    npu: dict[str, int] = {}
    for fd in glob.glob(f"/proc/{pid}/fdinfo/*"):
        txt = _read(fd)
        if "drm-driver:" not in txt:
            continue
        drv = re.search(r"drm-driver:\s*(\S+)", txt).group(1)
        cid = (re.search(r"drm-client-id:\s*(\d+)", txt) or re.search(r"()", "")).group(1)
        if drv == "amdgpu":
            kib = sum(int(x) for x in re.findall(r"drm-memory-(?:gtt|vram):\s*(\d+)", txt))
            gpu[cid] = kib * 1024
        elif drv == "amdxdna":
            # generic DRM memory stats: drm-total-<region>: N [KiB|MiB]; prefer resident if present
            tot = 0
            keys = re.findall(r"drm-(resident|total)-(\S+):\s*(\d+)\s*(KiB|MiB)?", txt)
            kind = "resident" if any(k[0] == "resident" for k in keys) else "total"
            for k, _reg, n, unit in keys:
                if k == kind:
                    tot += int(n) * {"KiB": 1024, "MiB": 1 << 20}.get(unit, 1)
            npu[cid] = tot
    return sum(gpu.values()) / GIB, sum(npu.values()) / GIB


def proc_sample(pids: set[int], prev_ticks: dict[int, int], dt: float, pss: bool) -> dict:
    rss = pss_t = gpu = npu = 0.0
    ticks_d = 0
    threads = 0
    alive = 0
    seen_before = False
    for pid in pids:
        st = _read(f"/proc/{pid}/stat")
        if not st:
            continue
        alive += 1
        f = st[st.rfind(")") + 2:].split()
        ticks = int(f[11]) + int(f[12])
        if pid in prev_ticks:
            ticks_d += max(0, ticks - prev_ticks[pid])
            seen_before = True
        prev_ticks[pid] = ticks
        threads += int(f[17])
        rss += int(f[21]) * PAGE / GIB
        if pss:
            mm = re.search(r"^Pss:\s+(\d+)", _read(f"/proc/{pid}/smaps_rollup"), re.M)
            if mm:
                pss_t += int(mm.group(1)) * 1024 / GIB
        g, n = drm_mem(pid)
        gpu += g
        npu += n
    return {"n": alive, "rss_gib": round(rss, 4), "pss_gib": round(pss_t, 4) if pss else None,
            "cpu_pct": round(100.0 * ticks_d / TICKS / dt, 1) if seen_before else None, "threads": threads,
            "gpu_gib": round(gpu, 4), "npu_gib": round(npu, 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--csv")
    ap.add_argument("--summary")
    ap.add_argument("--match", help="regex on full cmdline; matching processes (+descendants) join the target group")
    ap.add_argument("--pid", type=int, action="append", default=[], help="add pid (+descendants) to the target group")
    ap.add_argument("--services", action="store_true", help="also record gufo/omni/voice/stt groups")
    ap.add_argument("--no-pss", action="store_true", help="skip PSS (smaps_rollup is slower on huge processes)")
    ap.add_argument("--duration", type=float, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- command to run and measure")
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd

    stop = {"v": False}

    def _sig(signum, _f):
        stop["v"] = True
        if child is not None and child.poll() is None:
            child.send_signal(signum)

    child = None
    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    match = re.compile(a.match) if a.match else None

    prev_sys: dict = {}
    system_sample(prev_sys)
    t_start = time.time()
    if cmd:
        child = subprocess.Popen(cmd)
    me = os.getpid()

    writer = None
    fh = open(a.csv, "w", newline="") if a.csv else None
    rows: list[dict] = []
    prev_ticks: dict[str, dict[int, int]] = {}
    t_prev = time.monotonic()
    t_end = t_start + a.duration if a.duration > 0 else float("inf")
    while True:
        time.sleep(a.interval)
        now = time.monotonic()
        dt, t_prev = now - t_prev, now
        ch = children_map()
        groups: dict[str, set[int]] = {}
        tgt: set[int] = set()
        if child is not None:
            tgt |= descendants(child.pid, ch)
        for p in a.pid:
            tgt |= descendants(p, ch)
        cmds = {}
        if match or a.services:
            for d in glob.glob("/proc/[0-9]*"):
                pid = int(d[6:])
                if pid != me:
                    cmds[pid] = cmdline(pid)
        if match:
            for pid, c in cmds.items():
                if match.search(c):
                    tgt |= descendants(pid, ch)
        tgt.discard(me)
        if child is not None or a.pid or match:
            groups["target"] = tgt
        if a.services:
            for name, rx in SERVICES.items():
                groups[name] = {pid for pid, c in cmds.items() if rx.search(c)}
        row = {"t": round(time.time(), 3), "elapsed_s": round(time.time() - t_start, 3), "tag": a.tag}
        row.update(system_sample(prev_sys))
        for g, pids in groups.items():
            for k, v in proc_sample(pids, prev_ticks.setdefault(g, {}), dt, not a.no_pss and g != "gufo").items():
                row[f"{g}_{k}"] = v
        rows.append(row)
        if fh:
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(row.keys()), extrasaction="ignore")
                writer.writeheader()
            writer.writerow(row)
            fh.flush()
        if child is not None and child.poll() is not None:
            break
        if stop["v"] or time.time() >= t_end:
            break
    rc = child.wait() if child is not None else 0

    def peak(k):
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        return max(vals) if vals else None

    def first(k):
        for r in rows:
            if isinstance(r.get(k), (int, float)):
                return r[k]
        return None

    def mean(k):
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        return round(sum(vals) / len(vals), 3) if vals else None

    summ: dict = {"tag": a.tag, "cmd": cmd, "rc": rc, "samples": len(rows), "interval_s": a.interval,
                  "duration_s": round(time.time() - t_start, 2)}
    sysk = ["gtt_used_gib", "mem_used_gib", "swap_used_gib"]
    for k in sysk:
        f, p = first(k), peak(k)
        summ[f"{k}_first"] = f
        summ[f"{k}_peak"] = p
        summ[f"{k}_peak_delta"] = round(p - f, 3) if f is not None and p is not None else None
    for k in ["cpu_pct", "socket_w", "cpu_w", "gfx_w", "npu_w", "tctl_c", "t_gfx_c", "npu_activity_max", "npuclk_mhz"]:
        summ[f"{k}_mean"] = mean(k)
        summ[f"{k}_peak"] = peak(k)
    for g in sorted({k.split("_", 1)[0] for r in rows for k in r if k.endswith("_rss_gib")}):
        for k in ["rss_gib", "pss_gib", "gpu_gib", "npu_gib", "threads"]:
            summ[f"{g}_{k}_peak"] = peak(f"{g}_{k}")
        summ[f"{g}_rss_gib_first"] = first(f"{g}_rss_gib")
        summ[f"{g}_gpu_gib_first"] = first(f"{g}_gpu_gib")
        summ[f"{g}_cpu_pct_mean"] = mean(f"{g}_cpu_pct")
        summ[f"{g}_cpu_pct_peak"] = peak(f"{g}_cpu_pct")
    print(json.dumps(summ), file=sys.stderr)
    if a.summary:
        with open(a.summary, "w") as f:
            json.dump(summ, f, indent=1)
            f.write("\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
