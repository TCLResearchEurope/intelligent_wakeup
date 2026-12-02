#!/usr/bin/env python3
"""Assemble reports/speech/03-latency-quality.md: phase-2 head + generated tables + tail + phase-1 body (owner: asr).
  python3 speech_eval/bench/p2_build_report.py
The phase-1 body is read from git (commit 6b5f14e's 03 report) so re-running never duplicates it."""
import subprocess
import sys

B = "/home/tcl/projects/intelligent_wakeup-sim/speech_eval/bench"
OUT = "/home/tcl/projects/intelligent_wakeup-sim/reports/speech/03-latency-quality.md"
tab = lambda *a: subprocess.run([sys.executable, f"{B}/p2_tables.py", *a], capture_output=True, text=True, check=True).stdout
phase1 = subprocess.run(["git", "-C", "/home/tcl/projects/intelligent_wakeup-sim", "show", "6b5f14e:reports/speech/03-latency-quality.md"],
                        capture_output=True, text=True, check=True).stdout
phase1 = phase1.split("\n", 1)[1]                       # drop the old title line
head = open(f"{B}/p2_report_head.md").read()
tail = open(f"{B}/p2_report_tail.md").read().replace("{{EXTRA}}", tab("--extra"))
tables = ("\n## P2.3 Per-language tables (raw: `reports/speech/data/asr/phase2/`)\n"
          "Ranked by short-set WER/CER. `pk3` = lossy sherpa int8 release of Parakeet v3 (see P2.4). Dictation rows tagged "
          "`chunk` are the chunking study (4 recordings, Parakeet v3 `i8mm`), `dict` the candidate runs (VAD sil 1.0 / max 20).\n"
          "Columns: cmd = `cmd-<lang>` (CV proxy); short = `short-<lang>`; PC-WER = casing+punctuation-aware; "
          "cold/warm → first text = fresh process until first transcript of a 4.5 s clip.\n" + tab())
open(OUT, "w").write(head + tables + tail + phase1)
print(f"wrote {OUT}")
