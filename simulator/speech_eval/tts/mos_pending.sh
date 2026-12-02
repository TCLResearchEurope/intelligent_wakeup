#!/usr/bin/env bash
# Run MOS (mos.sh: 2 cores, nice 19) on every phase-2 TTS run (summary has "cand") that has no "mos" yet (owner: tts).
for s in /srv/llm/benchmarks/speech/tts_runs/*/*/summary.json; do
  python3 -c "import json,sys;d=json.load(open(sys.argv[1]));sys.exit(0 if 'cand' in d and 'mos' not in d and d.get('n',0)>1 else 1)" "$s" || continue
  /home/tcl/projects/intelligent_wakeup-sim/speech_eval/tts/mos.sh "$(dirname "$s")" 2>/dev/null | tail -1
done
