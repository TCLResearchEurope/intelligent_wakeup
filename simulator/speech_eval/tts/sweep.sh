#!/usr/bin/env bash
# Phase-2 TTS sweep (owner: tts). One bench-lock hold per candidate x language (keep each < 20 min).
#   speech_eval/tts/sweep.sh COND LANG "TEXTSETS" CAND...        e.g. sweep.sh idle de "tts-smoke-de tts-tn-de" piper-de-thorsten
# Env: THR (default 4), LOAD=0 to skip the cold/warm load probe, LOADTHR (default "2 4"), REPS (3), MODES (full,chunked,native).
# Wavs/summaries -> /srv/llm/benchmarks/speech/tts_runs/<set>/...; load probe -> reports/speech/data/tts/loadprobe.jsonl.
# MOS (UTMOS/DNSMOS, ~1-2 GiB RSS) runs inside the lock hold via mos_pending.sh (MOS=0 to skip).
set -euo pipefail
SIM=/home/tcl/projects/intelligent_wakeup-sim
cond=$1; lang=$2; sets=$3; shift 3
THR=${THR:-4}; LOADTHR=${LOADTHR:-2 4}; REPS=${REPS:-3}; MODES=${MODES:-full,chunked,native}
for c in "$@"; do
  script="cd /home/tcl/projects/aibox-speech-bench; export PYTHONPATH=.:$SIM/speech_eval/tts
.venv/bin/python -m ttsrun $c $lang $sets --threads $THR --condition $cond --modes $MODES"
  [[ ${MOS:-1} != 0 ]] && script+="
$SIM/speech_eval/tts/mos_pending.sh"      # MOS inside the same lock hold (>1 GiB RSS rule, TEAM.md memory safety)
  if [[ ${LOAD:-1} != 0 && $cond == idle ]]; then
    for t in $LOADTHR; do script+="
.venv/bin/python -m loadprobe $c $lang --threads $t --reps $REPS --condition $cond"; done
  fi
  LABEL="tts-$c-$lang" "$SIM/speech_eval/tts/run_cond.sh" "$cond" -- bash -ec "$script" 2>&1 \
    | grep -E '^RUN_DIR|^\{"engine|^\{"stamp|^\{"metric|^\[run_cond\]|Error|error' || true
done
