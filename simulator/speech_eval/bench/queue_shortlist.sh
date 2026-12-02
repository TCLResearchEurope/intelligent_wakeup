#!/usr/bin/env bash
# The shortlist measurement queue (owner: asr): each step takes the bench lock separately.
cd /home/tcl/projects/intelligent_wakeup-sim
B=speech_eval/bench
# architect priority: ZH primary (Qwen3-ASR-0.6B) vs SenseVoice under LLM decode, 8 and 4 threads
$B/sweep_asr.sh llm-decode "smoke-zh" "segment stream" qwen3asr sensevoice
ASR_ARGS="--threads 4" $B/sweep_asr.sh llm-decode "smoke-zh" "segment stream" qwen3asr sensevoice
ASR_ARGS="--threads 4" $B/sweep_asr.sh idle "smoke-zh" "segment stream" qwen3asr sensevoice
$B/sweep_asr.sh idle "smoke-en smoke-zh" "segment stream" zipformer qwen3asr parakeet3
$B/gpu_window.sh "$B/gpu_candidates.sh voxtral"
$B/gpu_window.sh "$B/gpu_candidates.sh qwen3asr17"
$B/gpu_window.sh "$B/gpu_candidates.sh qwen3tts17"
$B/sweep_asr.sh llm-decode "smoke-en smoke-zh" "segment stream" parakeet paraformer zipformer
$B/sweep_asr.sh llm-decode "smoke-en" "segment stream" sensevoice qwen3asr
$B/sweep_tts.sh llm-decode "tts-smoke-en tts-smoke-zh" kokoro-onnx kokoro10 melo matcha-zh piper-en piper-zh supertonic
echo QUEUE-DONE
