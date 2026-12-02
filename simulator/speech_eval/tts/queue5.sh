#!/usr/bin/env bash
# queue 5 (owner: tts): fixes (KittenTTS-2 mini voice names, Piper EN espeak "en" variant).
cd /home/tcl/projects/intelligent_wakeup-sim
S=speech_eval/tts
until grep -q QUEUE4_DONE logs/speech-team/tts-queue4.log; do sleep 30; done
$S/extsweep.sh idle de "tts-smoke-de tts-tn-de" kitten2-mini
$S/extsweep.sh idle fr "tts-smoke-fr tts-tn-fr" kitten2-mini
LOADTHR=4 $S/sweep.sh idle en "tts-smoke-en tts-tn-en" piper-en-kristin piper-en-cori
echo QUEUE5_DONE
