#!/usr/bin/env bash
# Phase-2 TTS queue 3 (owner: tts): Piper 1.5 retrained voices (clean bases) after the lessac-base finding; then Chatterbox ceiling.
cd /home/tcl/projects/intelligent_wakeup-sim
S=speech_eval/tts
until grep -q QUEUE2_DONE logs/speech-team/tts-queue2.log; do sleep 30; done
LOADTHR=4 $S/sweep.sh idle de "tts-smoke-de tts-tn-de tts2-tnho-de" piper15-de-thorsten piper15-de-kerstin
LOADTHR=4 $S/sweep.sh idle fr "tts-smoke-fr tts-tn-fr tts2-tnho-fr" piper15-fr-siwis
LOADTHR=4 $S/sweep.sh idle en "tts-smoke-en tts-tn-en" piper15-en-joe
free -g | head -2
LIMIT=10 $S/extsweep.sh idle de "tts-smoke-de" chatterbox-mtl
LIMIT=10 $S/extsweep.sh idle fr "tts-smoke-fr" chatterbox-mtl
LIMIT=10 $S/extsweep.sh idle zh "tts-assistant-zh" chatterbox-mtl
LIMIT=10 $S/extsweep.sh idle en "tts-assistant-en" chatterbox-mtl
echo QUEUE3_DONE
