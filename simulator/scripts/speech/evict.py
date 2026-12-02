#!/usr/bin/env python3
"""Evict model files from the page cache without root (owner: devops). Stdlib only.

For every file (directories are walked recursively) it reports how many of its pages are resident in the
page cache (mincore(2) on a read-only shared mapping; the mapping itself does not fault pages in), calls
posix_fadvise(POSIX_FADV_DONTNEED) on the whole file, and reports residency again.

    scripts/speech/evict.py /srv/llm/models/asr/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8
    scripts/speech/evict.py --check-only <paths...>      # just report residency
    scripts/speech/evict.py --json out.json <paths...>   # machine-readable per-file result

Limits (documented, not bugs):
  * DONTNEED drops only clean, *unmapped* pages. Pages a running process has mmapped (e.g. a llama.cpp /
    ONNX Runtime server that mmaps its weights) stay resident -> the "after" column shows them. Stop the
    process first for a true cold start.
  * Dirty pages are written back first (we fdatasync before advising), so a freshly copied file is evictable.
  * Never use drop_caches / sudo for this (TEAM.md).
Exit code: 0 if every file ended with <= --tolerance % resident, else 1.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import mmap
import os
import sys

PAGE = os.sysconf("SC_PAGE_SIZE")
_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
MAP_FAILED = ctypes.c_void_p(-1).value
CHUNK = 1 << 30   # map 1 GiB at a time (keeps the vec small, works for huge files)


def resident_pages(path: str) -> tuple[int, int]:
    """(resident, total) pages of `path` in the page cache."""
    size = os.path.getsize(path)
    total = (size + PAGE - 1) // PAGE
    if size == 0:
        return 0, 0
    fd = os.open(path, os.O_RDONLY)
    res = 0
    try:
        off = 0
        while off < size:
            ln = min(CHUNK, size - off)
            addr = _libc.mmap(None, ln, mmap.PROT_READ, mmap.MAP_SHARED, fd, off)
            if addr in (None, MAP_FAILED):
                raise OSError(ctypes.get_errno(), f"mmap {path}")
            try:
                n = (ln + PAGE - 1) // PAGE
                vec = (ctypes.c_ubyte * n)()
                if _libc.mincore(addr, ln, vec) != 0:
                    raise OSError(ctypes.get_errno(), f"mincore {path}")
                res += sum(1 for b in bytes(vec) if b & 1)
            finally:
                _libc.munmap(addr, ln)
            off += ln
    finally:
        os.close(fd)
    return res, total


def evict(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        try:
            os.fdatasync(fd)
        except OSError:
            pass
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def expand(paths: list[str]) -> list[str]:
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, _dirs, files in os.walk(p, followlinks=True):
                out += [os.path.join(root, f) for f in sorted(files)]
        elif os.path.isfile(p):
            out.append(p)
        else:
            print(f"evict: skip (not a file/dir): {p}", file=sys.stderr)
    seen, uniq = set(), []
    for f in out:
        r = os.path.realpath(f)
        if r not in seen and os.path.isfile(r):
            seen.add(r)
            uniq.append(f)
    return uniq


def run(paths: list[str], check_only: bool = False, quiet: bool = False) -> dict:
    files = expand(paths)
    rows, tb, ta, tt = [], 0, 0, 0
    for f in files:
        try:
            before, total = resident_pages(f)
            if not check_only:
                evict(f)
            after = resident_pages(f)[0] if not check_only else before
        except OSError as e:
            print(f"evict: {f}: {e}", file=sys.stderr)
            continue
        rows.append({"file": f, "pages": total, "resident_before": before, "resident_after": after,
                     "size_mib": round(total * PAGE / 2**20, 1)})
        tb, ta, tt = tb + before, ta + after, tt + total
        if not quiet:
            print(f"{before * PAGE / 2**20:10.1f} {after * PAGE / 2**20:10.1f} {total * PAGE / 2**20:10.1f}  {f}")
    summ = {"files": len(rows), "total_mib": round(tt * PAGE / 2**20, 1),
            "resident_before_mib": round(tb * PAGE / 2**20, 1), "resident_after_mib": round(ta * PAGE / 2**20, 1),
            "resident_after_pct": round(100 * ta / tt, 2) if tt else 0.0, "check_only": check_only}
    if not quiet:
        print(f"{summ['resident_before_mib']:10.1f} {summ['resident_after_mib']:10.1f} {summ['total_mib']:10.1f}  "
              f"TOTAL ({len(rows)} files; MiB resident before / after / size)")
    return {"summary": summ, "files": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--check-only", action="store_true", help="only report residency, do not evict")
    ap.add_argument("--json", help="write per-file result JSON here")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--tolerance", type=float, default=1.0, help="max %% resident after eviction for rc=0")
    a = ap.parse_args()
    if not a.quiet:
        print(f"{'before':>10} {'after':>10} {'size':>10}  (MiB)")
    r = run(a.paths, a.check_only, a.quiet)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(r, f, indent=1)
    return 0 if a.check_only or r["summary"]["resident_after_pct"] <= a.tolerance else 1


if __name__ == "__main__":
    sys.exit(main())
