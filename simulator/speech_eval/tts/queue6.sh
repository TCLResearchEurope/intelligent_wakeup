#!/usr/bin/env bash
# queue 6 (owner: tts): TN-trick runs, 2-thread runs and LLM-decode runs for the top 2 per language.
cd /home/tcl/projects/intelligent_wakeup-sim
S=speech_eval/tts
until grep -q QUEUE5_DONE logs/speech-team/tts-queue5.log; do sleep 30; done
# --- TN front-ends (full mode only, no MOS / load probe)
X="MOS=0 LOAD=0 MODES=full"
env $X $S/sweep.sh idle en "tts-tn-en.nemo tts-tn-en.wetext tts-tn-en.rules" kokoro-onnx-int8 piper15-en-joe
env $X $S/sweep.sh idle zh "tts-tn-zh.wetext tts-tn-zh.nemo" kokoro11 melo-zh
env $X $S/sweep.sh idle de "tts-tn-de.nemo tts-tn-de.rules tts2-tnho-de.nemo tts2-tnho-de.rules" piper15-de-thorsten
env $X $S/sweep.sh idle fr "tts-tn-fr.nemo tts-tn-fr.rules tts2-tnho-fr.nemo tts2-tnho-fr.rules" kokoro-onnx-int8 piper15-fr-siwis
$S/extsweep.sh idle de "tn/tts-tn-de.nemo tn/tts-tn-de.rules tn/tts2-tnho-de.nemo tn/tts2-tnho-de.rules" kitten2-nano
$S/extsweep.sh idle fr "tn/tts-tn-fr.nemo tn/tts-tn-fr.rules tn/tts2-tnho-fr.nemo tn/tts2-tnho-fr.rules" kitten2-nano
# --- 2 threads (idle): quality-set run + load probe
THR=2 LOADTHR=2 MOS=0 MODES=full,chunked $S/sweep.sh idle en "tts-smoke-en" kokoro-onnx-int8 piper15-en-joe
THR=2 LOADTHR=2 MOS=0 MODES=full,chunked $S/sweep.sh idle zh "tts-smoke-zh" kokoro11 melo-zh
THR=2 LOADTHR=2 MOS=0 MODES=full,chunked $S/sweep.sh idle de "tts-smoke-de" piper15-de-thorsten
THR=2 LOADTHR=2 MOS=0 MODES=full,chunked $S/sweep.sh idle fr "tts-smoke-fr" kokoro-onnx-int8 piper15-fr-siwis
THR=2 $S/extsweep.sh idle de "tts-smoke-de" kitten2-nano
# --- LLM decoding in background (devops standard load), 4 threads
MOS=0 MODES=full,chunked $S/sweep.sh llm-decode en "tts-smoke-en" kokoro-onnx-int8 piper15-en-joe
MOS=0 MODES=full,chunked $S/sweep.sh llm-decode zh "tts-smoke-zh" kokoro11 melo-zh
MOS=0 MODES=full,chunked $S/sweep.sh llm-decode de "tts-smoke-de" piper15-de-thorsten
MOS=0 MODES=full,chunked $S/sweep.sh llm-decode fr "tts-smoke-fr" kokoro-onnx-int8 piper15-fr-siwis
$S/extsweep.sh llm-decode de "tts-smoke-de" kitten2-nano
$S/extsweep.sh llm-decode fr "tts-smoke-fr" kitten2-nano
echo QUEUE6_DONE
