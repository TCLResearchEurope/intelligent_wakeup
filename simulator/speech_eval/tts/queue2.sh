#!/usr/bin/env bash
# Phase-2 TTS queue 2 (owner: tts), after the 18:14 OOM: data's DE/FR sets (tts-smoke/tn-{de,fr}) + my TN hold-out;
# every step (incl. MOS, TN grammar builds, KittenTTS/Chatterbox) inside bench.lock holds.
cd /home/tcl/projects/intelligent_wakeup-sim
S=speech_eval/tts
TN=/srv/llm/envs/tts-tn/bin/python
flock logs/speech-team/bench.lock bash -c "free -g | head -2; for l in de fr; do for m in nemo rules; do $TN -I $S/tn.py \$m \$l /srv/llm/benchmarks/speech/tts/tts-tn-\$l.jsonl $S/texts/tn/tts-tn-\$l.\$m.jsonl; done; done"
LOADTHR=4 $S/sweep.sh idle de "tts-smoke-de tts-tn-de tts2-tnho-de" piper-de-thorsten coqui-de-css10 supertonic3 piper-de-thorsten-int8
LOADTHR=4 $S/sweep.sh idle fr "tts-smoke-fr tts-tn-fr tts2-tnho-fr" kokoro-onnx-int8 piper-fr-siwis piper-fr-upmc coqui-fr-css10 supertonic3 piper-fr-siwis-int8
$S/extsweep.sh idle de "tts-smoke-de tts-tn-de" kitten2-nano kitten2-mini
$S/extsweep.sh idle fr "tts-smoke-fr tts-tn-fr" kitten2-nano kitten2-mini
LOADTHR=4 $S/sweep.sh idle zh "tts-smoke-zh tts-tn-zh" kokoro11 piper-zh-chaowen matcha-zh-en melo-zh
LOADTHR=4 $S/sweep.sh idle en "tts-smoke-en tts-tn-en" piper-en-joe kitten-nano kitten-mini supertonic3 matcha-en-ljs piper-en-kristin piper-en-cori
echo QUEUE2_DONE
