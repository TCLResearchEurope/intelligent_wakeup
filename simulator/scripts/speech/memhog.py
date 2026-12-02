#!/usr/bin/env python3
"""DISABLED after the 2026-11-30 18:14 global OOM (see 05-platform-ops.md §7). Memory-pressure emulator (owner: devops): stands in for a big LLM (MiniMax M2.x) that takes most RAM.

Allocates anonymous memory in --step MiB pieces, touching every page, until either --gib is reached or
MemAvailable drops to --leave-avail GiB (safety floor, never below 1.0 GiB - the box has OOM'd before), then
holds it and re-touches all pages every --retouch s (keeps them on the active LRU, so the kernel reclaims page
cache - e.g. speech model files - before it swaps the hog). Prints "HOLDING <GiB>" when done growing.
Ends on SIGTERM/SIGINT or after --hold s. No root, no mlock.

    scripts/speech/memhog.py --leave-avail 2.0 --hold 600 &      # under bench.lock
"""
from __future__ import annotations

import sys as _sys
_sys.exit("memhog.py is DISABLED (global OOM 2026-11-30 18:14, TEAM.md memory-safety rules). Do not run.")

import argparse
import mmap
import signal
import sys
import time

PAGE = mmap.PAGESIZE


def memavail_gib() -> float:
    with open("/proc/meminfo") as f:
        for ln in f:
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) / 2**20
    return 0.0


def touch(m: mmap.mmap) -> None:
    for off in range(0, len(m), PAGE):
        m[off] = 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gib", type=float, default=1e9, help="max GiB to hold")
    ap.add_argument("--leave-avail", type=float, default=2.0, help="stop growing at this MemAvailable (GiB)")
    ap.add_argument("--step", type=int, default=256, help="MiB per allocation step")
    ap.add_argument("--retouch", type=float, default=5.0)
    ap.add_argument("--hold", type=float, default=3600)
    a = ap.parse_args()
    floor = max(1.0, a.leave_avail)
    stop = False

    def _sig(*_):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    chunks: list[mmap.mmap] = []
    held = 0.0
    while not stop and held < a.gib and memavail_gib() - a.step / 1024 > floor:
        m = mmap.mmap(-1, a.step << 20, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        touch(m)
        chunks.append(m)
        held += a.step / 1024
    print(f"HOLDING {held:.2f} GiB, MemAvailable {memavail_gib():.2f} GiB", flush=True)
    t_end = time.monotonic() + a.hold
    while not stop and time.monotonic() < t_end:
        t = time.monotonic()
        for m in chunks:
            touch(m)
            if stop:
                break
        time.sleep(max(0.0, a.retouch - (time.monotonic() - t)))
    for m in chunks:
        m.close()
    print(f"RELEASED {held:.2f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
