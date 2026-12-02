#!/usr/bin/env bash
# queue 7 (owner: tts): Chatterbox Multilingual ceiling (10 items/lang) after the perth/pkg_resources fix.
cd /home/tcl/projects/intelligent_wakeup-sim
S=speech_eval/tts
until grep -q QUEUE5_DONE logs/speech-team/tts-queue5.log; do sleep 30; done
for l in de fr; do free -g | head -2; LIMIT=10 $S/extsweep.sh idle $l "tts-smoke-$l" chatterbox-mtl; done
LIMIT=10 $S/extsweep.sh idle zh "tts-assistant-zh" chatterbox-mtl
LIMIT=10 $S/extsweep.sh idle en "tts-assistant-en" chatterbox-mtl
echo QUEUE7_DONE
