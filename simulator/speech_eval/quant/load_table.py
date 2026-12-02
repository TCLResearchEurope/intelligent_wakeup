#!/usr/bin/env python3
"""Markdown table of mlq's phase-2 load probes (reports/speech/data/mlq/phase2/load/*.json).
usage: python3 speech_eval/quant/load_table.py [regex] > table.md   (also writes load_summary.csv next to the jsons)"""
import csv
import glob
import json
import os
import re
import sys

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../reports/speech/data/mlq/phase2/load")
pat = re.compile(sys.argv[1] if len(sys.argv) > 1 else ".")
rows = []
for f in sorted(glob.glob(os.path.join(D, "*.json"))):
    name = os.path.basename(f)[:-5]
    if not pat.search(name):
        continue
    d = json.load(open(f))
    if "comps" in d:      # load_probe.py
        rows.append({"run": name, "mode": d["mode"], "thr": d["threads"], "disk_MiB": d["disk_MiB"],
                     "load_s": "+".join(str(x) for x in d["load_s_med"]),
                     "first_s": "+".join(str(x) for x in d["first_s_med"]),
                     "second_s": "+".join(str(x) for x in d["second_s_med"]),
                     "ready_s": d["ready_s_med"], "peak_MiB": d["peak_rss_MiB_med"], "steady_MiB": d["steady_rss_MiB_med"],
                     "anon_MiB": d["steady_anon_MiB_med"], "file_MiB": d["steady_file_MiB_med"],
                     "read_MiB": d["read_MiB_med"], "extra": " ".join((["trim"] if d.get("trim") else []) + d.get("env", []))})
    elif "server_ready_s_med" in d:   # flm_load.py
        rows.append({"run": name, "mode": d["mode"], "thr": "npu", "disk_MiB": d["disk_MiB"],
                     "load_s": d["server_ready_s_med"], "first_s": d["first_s_med"], "second_s": d["second_s_med"],
                     "ready_s": d["ready_s_med"], "peak_MiB": d["peak_rss_MiB_med"], "steady_MiB": d["rss_after_first_MiB_med"],
                     "anon_MiB": "", "file_MiB": "", "read_MiB": "", "extra": "flm serve"})
    elif "runs" in d or "summary" in d:   # devops loadtime.py
        rows.append({"run": name, "mode": "loadtime.py", "thr": "", "disk_MiB": "", "load_s": "", "first_s": "",
                     "second_s": "", "ready_s": json.dumps(d.get("summary", ""))[:200], "peak_MiB": "", "steady_MiB": "",
                     "anon_MiB": "", "file_MiB": "", "read_MiB": "", "extra": ""})
if rows:
    keys = list(rows[0])
    print("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(str(r[k]) for k in keys) + " |")
    with open(os.path.join(D, "load_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
