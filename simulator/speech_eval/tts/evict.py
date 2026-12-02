#!/usr/bin/env python3
"""Evict files from the page cache without root (posix_fadvise DONTNEED) and report residency.

    python3 speech_eval/tts/evict.py [--check] PATH...      # files or dirs (recursive)

Prints JSON {files, bytes, resident_before, resident_after} (resident = bytes in page cache, via mincore).
DONTNEED only drops clean, unmapped pages: run it while no process has the files mmapped.
Owner: tts (devops may ship scripts/speech/evict.py; same semantics).
"""
from __future__ import annotations

import ctypes
import ctypes.util
import json
import mmap
import os
import sys

_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
PAGE = mmap.PAGESIZE


def files(paths: list[str]) -> list[str]:
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, fs in os.walk(p, followlinks=True):
                out += [os.path.join(root, f) for f in fs]
        elif os.path.isfile(p):
            out.append(p)
    return sorted({os.path.realpath(f) for f in out if os.path.isfile(f)})


def resident(path: str) -> int:
    size = os.path.getsize(path)
    if size == 0:
        return 0
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = _libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            return -1
        n = (size + PAGE - 1) // PAGE
        vec = (ctypes.c_ubyte * n)()
        rc = _libc.mincore(ctypes.c_void_p(addr), size, vec)
        _libc.munmap(ctypes.c_void_p(addr), size)
        return -1 if rc else sum(1 for v in vec if v & 1) * PAGE
    finally:
        os.close(fd)


def evict(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def main(argv: list[str]) -> dict:
    check_only = "--check" in argv
    fs = files([a for a in argv if not a.startswith("--")])
    before = sum(max(0, resident(f)) for f in fs)
    if not check_only:
        for f in fs:
            evict(f)
    after = sum(max(0, resident(f)) for f in fs)
    return {"files": len(fs), "bytes": sum(os.path.getsize(f) for f in fs), "resident_before": before, "resident_after": after}


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1:])))
