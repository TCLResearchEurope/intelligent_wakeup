"""
This code was developed by TCL Research Europe.

Live system metrics for the UI (1 Hz, 2 min history), straight from /proc and amdgpu sysfs.

GPU load on this APU: `gpu_busy_percent` and gpu_metrics `average_gfx_activity` both read 100%
even with every GPU process stopped (measured), so they are not shown. Real load signals are
GFX power (7.9 W idle -> ~27 W under Flash-Next decode) and DRAM bandwidth (0.2 -> 35 GB/s),
both from the SMU's gpu_metrics v3.0 table.
"""
from __future__ import annotations

import asyncio
import glob
import os
import struct
import time
from collections import deque
from typing import Any

CARD = "/sys/class/drm/card1/device"
PAGE = os.sysconf("SC_PAGE_SIZE")
TICKS = os.sysconf("SC_CLK_TCK")
NCPU = os.cpu_count() or 1


def _read(path: str, default: str = "") -> str:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return default


def _gpu_metrics() -> dict[str, float]:
    """amdgpu gpu_metrics_v3_0 (Strix Halo): temps, power, DRAM bandwidth, clocks."""
    try:
        with open(f"{CARD}/gpu_metrics", "rb") as f:
            b = f.read()
    except OSError:
        return {}
    if len(b) < 160 or b[2] != 3:
        return {}
    o = 4
    t_gfx, t_soc = struct.unpack_from("<HH", b, o)
    o += 4 + 32 + 2 + 4 + 16
    _core_c0 = struct.unpack_from("<16H", b, o)
    o += 32
    dram_r, dram_w = struct.unpack_from("<HH", b, o)
    o += 8
    o = (o + 7) & ~7
    o += 8
    (sock,) = struct.unpack_from("<I", b, o)
    o += 6
    o = (o + 3) & ~3
    _apu, gfx_p, _dgpu, cores_p = struct.unpack_from("<4I", b, o)
    o += 16 + 32 + 6
    gfxclk, _socclk, _vpe, _ipu, fclk, _vclk, uclk = struct.unpack_from("<7H", b, o)
    return {
        "t_gfx": t_gfx / 100,
        "t_soc": t_soc / 100,
        "socket_w": sock / 1000,
        "gfx_w": gfx_p / 1000,
        "cpu_w": cores_p / 1000,
        "dram_read_gbs": dram_r / 1000,
        "dram_write_gbs": dram_w / 1000,
        "gfxclk_mhz": gfxclk,
        "fclk_mhz": fclk,
        "uclk_mhz": uclk,
    }


def _label(pid: int, comm: str) -> str:
    cmd = _read(f"/proc/{pid}/cmdline").replace("\0", " ")
    if comm == "llama-server":
        return "LLM · llama.cpp"
    if "asr-multi-parakeet" in cmd:
        return "ASR · Parakeet v3"
    if "tts-en-kokoro" in cmd:
        return "TTS · Kokoro"
    if comm == "voice-runtime":
        return "Intelligent Wakeup Sim runtime · ASR, TTS, memory"
    return comm


class SysMon:
    """Samples system metrics in the background and fans them out to subscribers.

    Args:
        interval: Seconds between samples.
        history: Number of samples to keep.
    """

    def __init__(self, interval: float = 1.0, history: int = 120):
        self.interval = interval
        self.history: deque[dict[str, Any]] = deque(maxlen=history)
        self.subscribers: set[asyncio.Queue] = set()
        self._cpu_prev: list[tuple[int, int]] | None = None
        self._proc_prev: dict[int, int] = {}
        self._proc_t = time.monotonic()
        self._procs: list[dict[str, Any]] = []
        self._tick = 0
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        """Start the background sampling task (needs a running event loop)."""
        self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while True:
            try:
                s = await asyncio.to_thread(self.sample)
                self.history.append(s)
                for q in list(self.subscribers):
                    if q.qsize() < 5:
                        q.put_nowait(s)
            except Exception:
                pass
            await asyncio.sleep(self.interval)

    # ------------------------------------------------------------ sampling
    def _cpu(self) -> tuple[float, list[float]]:
        rows = [
            l.split() for l in _read("/proc/stat").splitlines() if l.startswith("cpu")
        ]
        cur = []
        for r in rows:
            v = list(map(int, r[1:9]))
            idle = v[3] + v[4]
            cur.append((sum(v), idle))
        prev, self._cpu_prev = self._cpu_prev, cur
        if not prev:
            return 0.0, [0.0] * (len(cur) - 1)
        pct = [
            100.0 * (1 - (i - pi) / max(1, t - pt))
            for (t, i), (pt, pi) in zip(cur, prev)
        ]
        return round(pct[0], 1), [round(p, 1) for p in pct[1:]]

    def _mem(self) -> dict[str, float]:
        m = {}
        for l in _read("/proc/meminfo").splitlines():
            k, v = l.split(":", 1)
            m[k] = int(v.split()[0]) * 1024
        gib = 1 << 30
        return {
            "ram_used": (m["MemTotal"] - m["MemAvailable"]) / gib,
            "ram_total": m["MemTotal"] / gib,
            "swap_used": (m["SwapTotal"] - m["SwapFree"]) / gib,
            "swap_total": m["SwapTotal"] / gib,
        }

    def _gpu_mem(self) -> dict[str, float]:
        g = 1 << 30

        def f(n):
            return int(_read(f"{CARD}/{n}", "0") or 0) / g

        return {
            "gtt_used": f("mem_info_gtt_used"),
            "gtt_total": f("mem_info_gtt_total"),
            "vram_used": f("mem_info_vram_used"),
            "vram_total": f("mem_info_vram_total"),
        }

    def _processes(self) -> list[dict[str, Any]]:
        """Processes holding the GPU (DRM fdinfo), with CPU%, RSS and GPU memory."""
        now = time.monotonic()
        dt = max(1e-3, now - self._proc_t)
        out, seen = [], {}
        for fd in glob.glob("/proc/[0-9]*/fdinfo/*"):
            try:
                with open(fd, encoding="utf-8") as fh:
                    txt = fh.read()
            except OSError:
                continue
            if "drm-driver:\tamdgpu" not in txt:
                continue
            pid = int(fd.split("/")[2])
            cid = gtt = vram = 0
            for l in txt.splitlines():
                if l.startswith("drm-client-id:"):
                    cid = int(l.split()[1])
                elif l.startswith("drm-memory-gtt:"):
                    gtt = int(l.split()[1])
                elif l.startswith("drm-memory-vram:"):
                    vram = int(l.split()[1])
            seen.setdefault(pid, {})[cid] = (
                gtt + vram
            ) * 1024  # one entry per DRM client
        seen.setdefault(os.getpid(), {})  # this runtime: CPU-side ASR, TTS, memory
        prev = self._proc_prev
        self._proc_prev = {}
        for pid, clients in seen.items():
            stat = _read(f"/proc/{pid}/stat")
            if not stat:
                continue
            comm = stat[stat.find("(") + 1 : stat.rfind(")")]
            f = stat[stat.rfind(")") + 2 :].split()
            ticks = int(f[11]) + int(f[12])
            self._proc_prev[pid] = ticks
            cpu = (
                100.0 * (ticks - prev[pid]) / TICKS / dt / NCPU if pid in prev else 0.0
            )
            out.append(
                {
                    "pid": pid,
                    "name": _label(pid, comm),
                    "comm": comm,
                    "gpu_mem": sum(clients.values()) / (1 << 30),
                    "rss": int(f[21]) * PAGE / (1 << 30),
                    "cpu": round(cpu, 1),
                }
            )
        self._proc_t = now
        return sorted(out, key=lambda p: -p["gpu_mem"])

    def sample(self) -> dict[str, Any]:
        """Take one metrics sample.

        The GPU process list is refreshed every second call.

        Returns:
            Dict with the timestamp, CPU and per-core load, load average, RAM/swap and GPU memory
            in GiB, gpu_metrics values and `procs`, the processes using the GPU.
        """
        cpu, cores = self._cpu()
        s: dict[str, Any] = {
            "t": time.time(),
            "cpu": cpu,
            "cores": cores,
            "load": [float(x) for x in _read("/proc/loadavg").split()[:3]],
        }
        s.update(self._mem())
        s.update(self._gpu_mem())
        s.update(_gpu_metrics())
        if self._tick % 2 == 0:  # fdinfo scan every 2 s
            self._procs = self._processes()
        self._tick += 1
        s["procs"] = self._procs
        return s
