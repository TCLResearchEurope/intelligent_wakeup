#!/usr/bin/env bash
# Sweep for own-venv engines (owner: tts): KittenTTS 2 (kitten2-nano, kitten2-nano-int4, kitten2-mini), chatterbox-mtl.
#   speech_eval/tts/extsweep.sh COND LANG "TEXTSETS" CAND...     (env LIMIT=n items per set, THR=4)
# Per cand x set: cold run (model dir evicted, full set) then a warm 1-item run (warm load), then the round trip.
set -euo pipefail
SIM=/home/tcl/projects/intelligent_wakeup-sim; T=$SIM/speech_eval/tts
cond=$1; lang=$2; sets=$3; shift 3
THR=${THR:-4}
for c in "$@"; do
  py=/srv/llm/envs/kitten2/bin/python; [[ $c == chatterbox* ]] && py=/srv/llm/envs/chatterbox/bin/python
  script="cd $SIM"
  for s in $sets; do
    f=$T/texts/$s.jsonl; [[ -f $f ]] || f=/srv/llm/benchmarks/speech/tts/$s.jsonl
    script+="
run=\$($py $T/extrun.py $c $lang $f --threads $THR --condition $cond ${LIMIT:+--limit $LIMIT} --evict | tee /dev/stderr | sed -n 's/^RUN_DIR //p')
$py $T/extrun.py $c $lang $f --threads $THR --condition $cond-warmload --limit 1 >/dev/null
(cd /home/tcl/projects/aibox-speech-bench && PYTHONPATH=.:$T .venv/bin/python -m ttsrun --rt-only \$run $f $lang)"
  done
  script+="
$T/mos_pending.sh"
  LABEL="tts-$c-$lang" "$T/run_cond.sh" "$cond" -- bash -ec "$script" 2>&1 | grep -E '^RUN_DIR|^\{"|^\[run_cond\]|Error|error' || true
done
