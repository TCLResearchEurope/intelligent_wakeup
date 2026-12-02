#!/usr/bin/env bash
# devops phase-2 measurement queue (after the 18:14 OOM: no memory-pressure steps). One bench-lock hold per step;
# each step waits until MemAvailable >= 10 GiB (TEAM.md: never below 8 GiB; every step here peaks <= 2 GiB RSS).
#   nohup setsid scripts/speech/devops_queue_p2.sh > logs/speech-team/devops/queue_p2.log 2>&1 < /dev/null &
set -uo pipefail
cd /home/tcl/projects/intelligent_wakeup-sim
L=logs/speech-team/bench.lock
avail() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
guard() { while [ "$(avail)" -lt 10 ]; do echo "waiting: MemAvailable $(avail) GiB < 10"; sleep 30; done; }
locked() { flock $L bash -c 'a=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo); [ "$a" -ge 10 ] || { echo "abort: MemAvailable $a GiB"; exit 3; }; exec "$@"' _ "$@" < /dev/null; }
for n in asr-multi-parakeet-tdt-0.6b-v3-int8 asr-multi-qwen3-asr-0.6b-int8 tts-de-piper-thorsten-medium-fp32 tts-fr-piper-siwis-medium-fp32; do
  guard; echo "== bundle_load $n $(date -Is) avail=$(avail)"; locked scripts/speech/bundle_load.sh $n idle 5 2>&1 | grep -E "^(cold|warm):|abort"
done
guard; echo "== cycles $(date -Is) avail=$(avail)"; locked speech_eval/soak/cycle_all.sh asr-en-parakeet-tdt-0.6b-v2-int8 tts-en-kokoro-82m-v1.0-int8 2>&1
guard; echo "== dictation soak $(date -Is) avail=$(avail)"
SOAK_INLOCK=1 locked speech_eval/soak/dictation_soak.sh dict_parakeet2_kokoro_65m 65 asr-en-parakeet-tdt-0.6b-v2-int8 tts-en-kokoro-82m-v1.0-int8 2>&1
echo "== queue done $(date -Is)"
