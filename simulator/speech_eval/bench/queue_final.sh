#!/usr/bin/env bash
# Final measurement queue (owner: asr), priority order; each step takes the bench lock separately.
cd /home/tcl/projects/intelligent_wakeup-sim
B=speech_eval/bench
T=$PWD/reports/speech/data/asr/texts
$B/sweep_asr.sh llm-decode "smoke-zh" "segment stream" qwen3asr sensevoice
ASR_ARGS="--threads 4" $B/sweep_asr.sh llm-decode "smoke-zh" "segment stream" qwen3asr sensevoice
ASR_ARGS="--threads 4" $B/sweep_asr.sh idle "smoke-zh" "segment stream" qwen3asr sensevoice
$B/sweep_tts.sh idle "tts-smoke-zh tts-tn-zh tts-smoke-en" kokoro-misaki
for t in 2 4 8; do THR=$t $B/sweep_tts.sh llm-decode "tts-smoke-en" kokoro-onnx; done
THR=4 $B/sweep_tts.sh llm-decode "tts-smoke-zh" kokoro-misaki matcha-zh melo kokoro10
$B/gpu_window.sh "$B/gpu_candidates.sh voxtral"
$B/gpu_window.sh "$B/gpu_candidates.sh qwen3asr17"
$B/gpu_window.sh "$B/gpu_candidates.sh qwen3tts17"
$B/sweep_asr.sh idle "smoke-en smoke-zh" "segment stream" zipformer
$B/sweep_asr.sh llm-decode "smoke-en" "segment stream" parakeet sensevoice qwen3asr
$B/sweep_asr.sh idle "aishell1-test-30m wenet-test-meeting-30m ascend-test-30m smoke-noisy-zh" segment sensevoice paraformer qwen3asr
$B/sweep_tts.sh idle "$T/seedtts-zh-100.jsonl" kokoro-misaki matcha-zh melo kokoro10
$B/sweep_tts.sh idle "$T/seedtts-en-100.jsonl" kokoro-onnx piper-en supertonic
echo QUEUE-DONE
