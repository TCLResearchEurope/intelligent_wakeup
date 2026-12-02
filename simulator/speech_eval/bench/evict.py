#!/usr/bin/env python3
"""Evict files from the page cache without root (posix_fadvise DONTNEED) and report residency.

  python3 speech_eval/bench/evict.py PATH...            # evict every regular file under PATH(s)
  python3 speech_eval/bench/evict.py --check PATH...    # only report resident fraction

Residency is measured with mincore(2) on a read-only mmap (ctypes, no root). DONTNEED drops clean
pages that no process has mapped; pages still mapped by a live process stay resident, so run it
when no process holds the model open. Prints one JSON line: {"files", "bytes", "resident_before",
"resident_after"} (fractions 0..1).
"""
from __future__ import annotations

import ctypes
import ctypes.util
import json
import mmap
import os
import sys

_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
PAGE = mmap.PAGESIZE


def files(paths: list[str]) -> list[str]:
    out = []
    for p in paths:
        p = os.path.realpath(p)
        if os.path.isfile(p):
            out.append(p)
        else:
            for root, _, fs in os.walk(p, followlinks=True):
                out += [os.path.realpath(os.path.join(root, f)) for f in fs]
    return sorted({f for f in out if os.path.isfile(f)})


def resident(path: str) -> tuple[int, int]:
    """(resident pages, total pages) of one file."""
    size = os.path.getsize(path)
    if size == 0:
        return 0, 0
    n = (size + PAGE - 1) // PAGE
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = _libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            return 0, n
        vec = (ctypes.c_ubyte * n)()
        _libc.mincore(addr, size, vec)
        _libc.munmap(addr, size)
        return sum(v & 1 for v in vec), n
    finally:
        os.close(fd)


def evict(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def frac(fs: list[str]) -> float:
    r = t = 0
    for f in fs:
        a, b = resident(f)
        r += a; t += b
    return round(r / t, 4) if t else 0.0


def main() -> None:
    args = sys.argv[1:]
    check = "--check" in args
    fs = files([a for a in args if a != "--check"])
    out = {"files": len(fs), "bytes": sum(os.path.getsize(f) for f in fs), "resident_before": frac(fs)}
    if not check:
        for f in fs:
            evict(f)
        out["resident_after"] = frac(fs)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
