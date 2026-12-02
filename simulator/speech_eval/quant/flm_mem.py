#!/usr/bin/env python3
"""Where does FastFlowLM's NPU memory live? (mlq, phase 2). Run under bench.lock with npu_prep hold, quiet box.

Snapshots /proc/meminfo before `flm serve`, after the server is up, after the first transcription (model on the
NPU) and after the server exits; plus, for the server's process tree: VmRSS/VmPin/VmLck, smaps_rollup, open
accel/dma-buf fds and their fdinfo. Writes JSON (--out).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flm_load import FLM_DIR, FLM_MODELS, WAV, post, tree  # noqa: E402

KEYS = ("MemFree", "MemAvailable", "Cached", "Shmem", "Mlocked", "Unevictable", "AnonPages", "Mapped",
        "KReclaimable", "SUnreclaim", "VmallocUsed", "Inactive(file)", "Active(file)")


def meminfo() -> dict:
    d = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        if k in KEYS:
            d[k] = round(int(v.split()[0]) / 1024, 1)
    return d


def proc_info(pids) -> dict:
    out = {}
    for p in pids:
        try:
            st = {l.split(":")[0]: l.split(":")[1].strip() for l in open(f"/proc/{p}/status") if l.startswith(("VmRSS", "VmPin", "VmLck", "RssAnon", "RssFile", "RssShmem", "Name"))}
            roll = {l.split(":")[0]: l.split(":")[1].strip() for l in open(f"/proc/{p}/smaps_rollup").read().splitlines()[1:]}
            fds = {}
            for fd in glob.glob(f"/proc/{p}/fd/*"):
                try:
                    tgt = os.readlink(fd)
                except OSError:
                    continue
                if "accel" in tgt or "dmabuf" in tgt or "dri" in tgt or "anon_inode" in tgt:
                    try:
                        info = open(f"/proc/{p}/fdinfo/{os.path.basename(fd)}").read()
                    except OSError:
                        info = ""
                    fds[tgt] = fds.get(tgt, 0) + 1
                    if "accel" in tgt or "dri" in tgt:
                        out.setdefault("fdinfo_samples", {})[f"{p}:{tgt}"] = info[:1500]
            # big mappings of device files
            maps = {}
            for l in open(f"/proc/{p}/maps"):
                parts = l.split()
                if len(parts) >= 6 and ("accel" in parts[5] or "dmabuf" in parts[5] or "dri" in parts[5]):
                    a, b = (int(x, 16) for x in parts[0].split("-"))
                    maps[parts[5]] = maps.get(parts[5], 0) + (b - a) / 2**20
            out[str(p)] = {"status": st, "smaps_rollup": roll, "fds": fds, "device_maps_MiB": {k: round(v, 1) for k, v in maps.items()}}
        except OSError:
            pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="whisper-v3:turbo")
    ap.add_argument("--port", type=int, default=52712)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    snap = {"before": meminfo()}
    env = dict(os.environ, FLM_MODEL_PATH=FLM_MODELS)
    proc = subprocess.Popen([str(FLM_DIR / "flm"), "serve", "-a", a.model, "-p", str(a.port), "--quiet"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, env=env)
    try:
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models", timeout=2).read()
                break
            except OSError:
                time.sleep(0.1)
        time.sleep(1)
        snap["server_up"] = meminfo()
        snap["server_up_proc"] = proc_info(tree(proc.pid))
        post(a.port, a.model, "en", open(WAV, "rb").read())
        time.sleep(1)
        snap["after_first"] = meminfo()
        snap["after_first_proc"] = proc_info(tree(proc.pid))
    finally:
        proc.terminate()
        proc.wait(30)
    time.sleep(2)
    snap["after_exit"] = meminfo()
    snap["delta_after_first_minus_before"] = {k: round(snap["after_first"][k] - snap["before"][k], 1) for k in KEYS if k in snap["before"]}
    snap["delta_after_exit_minus_after_first"] = {k: round(snap["after_exit"][k] - snap["after_first"][k], 1) for k in KEYS if k in snap["before"]}
    Path(a.out).write_text(json.dumps(snap, indent=1))
    print(json.dumps({k: snap[k] for k in ("delta_after_first_minus_before", "delta_after_exit_minus_after_first")}))


if __name__ == "__main__":
    main()
