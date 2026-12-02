#!/usr/bin/env bash
# queue 4 (owner: tts): rerun sherpa Piper FR (espeak "fr" -> "fr-fr" fix) as lessac-base references.
cd /home/tcl/projects/intelligent_wakeup-sim
until grep -q QUEUE3_DONE logs/speech-team/tts-queue3.log; do sleep 30; done
LOADTHR=4 speech_eval/tts/sweep.sh idle fr "tts-smoke-fr tts-tn-fr tts2-tnho-fr" piper-fr-siwis piper-fr-upmc
echo QUEUE4_DONE
