#!/usr/bin/env bash
# Second measurement queue (owner: asr): architect's requests after batch 1.
cd /home/tcl/projects/intelligent_wakeup-sim
B=speech_eval/bench
T=reports/speech/data/asr/texts
# ZH/EN accuracy on 30-min subsets + noisy, segment mode, idle
$B/sweep_asr.sh idle "aishell1-test-30m wenet-test-meeting-30m ascend-test-30m smoke-noisy-zh" segment sensevoice paraformer qwen3asr zipformer
$B/sweep_asr.sh idle "ls-test-other-30m smoke-noisy-en" segment parakeet sensevoice qwen3asr
# product's cascade ZH path (voice_runtime KokoroTts + misaki ZH G2P), runtime thread default
$B/sweep_tts.sh idle "tts-smoke-zh tts-tn-zh tts-smoke-en" kokoro-misaki
# Kokoro EN thread sweep under LLM load (TTFA budget)
for t in 2 4 8; do THR=$t $B/sweep_tts.sh llm-decode "tts-smoke-en" kokoro-onnx; done
THR=4 $B/sweep_tts.sh llm-decode "tts-smoke-zh" kokoro10 matcha-zh melo
# Seed-TTS 100-item subsets (deterministic: sha1(id) order)
$B/sweep_tts.sh idle "$PWD/$T/seedtts-en-100.jsonl" kokoro-onnx piper-en supertonic
$B/sweep_tts.sh idle "$PWD/$T/seedtts-zh-100.jsonl" kokoro10 kokoro11 matcha-zh melo piper-zh
echo QUEUE2-DONE
