#!/usr/bin/env bash
# Phase-2 TTS queue 1 (owner: tts): reduced candidate list (licence-clean first + flagged references), DE/FR first.
cd /home/tcl/projects/intelligent_wakeup-sim
S=speech_eval/tts
LOADTHR=4 $S/sweep.sh idle de "tts2-de tts2-tn-de tts2-tnho-de" piper-de-thorsten coqui-de-css10 supertonic3 piper-de-thorsten-int8
LOADTHR=4 $S/sweep.sh idle fr "tts2-fr tts2-tn-fr tts2-tnho-fr" kokoro-onnx-int8 piper-fr-siwis piper-fr-upmc coqui-fr-css10 supertonic3 piper-fr-siwis-int8
$S/extsweep.sh idle de "tts2-de tts2-tn-de" kitten2-nano kitten2-mini
$S/extsweep.sh idle fr "tts2-fr tts2-tn-fr" kitten2-nano kitten2-mini
LOADTHR=4 $S/sweep.sh idle zh "tts-smoke-zh tts-tn-zh" kokoro11 piper-zh-chaowen matcha-zh-en melo-zh
LOADTHR=4 $S/sweep.sh idle en "tts-smoke-en tts-tn-en" piper-en-joe kitten-nano kitten-mini supertonic3 matcha-en-ljs piper-en-kristin piper-en-cori
echo QUEUE1_DONE
