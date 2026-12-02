#!/usr/bin/env bash
# Inner part of offline_check.sh: runs as tcl inside a network namespace with only loopback. Args: OUT dir.
set -uo pipefail
OUT="$1"; ROOT=/home/tcl/projects/intelligent_wakeup-sim; S="$ROOT/scripts/speech"; cd "$ROOT"
export SVC_NOLOCK_OK=1 SVC_WHO=devops    # the bench lock is held by our parent (offline_check.sh)
echo "interfaces in netns: $(ls /sys/class/net | tr '\n' ' ')"
curl -s -m 5 -o /dev/null -w "curl https://huggingface.co -> %{http_code} %{errormsg}\n" https://huggingface.co || true
"$S/svc.sh" start omni
"$S/svc.sh" start gufo
# voice runtime under strace: every connect()/sendto() of it and its children (Voxtral worker via nix develop)
( for fd in $(ls /proc/$BASHPID/fd); do [ "$fd" -gt 2 ] && eval "exec $fd>&-" 2>/dev/null; done
  exec strace -f -qq -e trace=connect,sendto -s 128 -o "$OUT/voice.strace" \
    "$ROOT/.venv/bin/voice-runtime" --config config.toml >> "$OUT/voice-runtime.log" 2>&1 < /dev/null ) > /dev/null 2>&1 &
STRACE=$!
for i in $(seq 300); do "$S/svc.sh" health > /dev/null 2>&1 && break; sleep 1; done
echo "voice runtime healthy after ${i} s"
"$S/svc.sh" status; "$S/svc.sh" health
echo "== cases"
P="$ROOT/.venv/bin/python"
$P "$S/ws_case.py" --mode text --wav logs/cases/weather_browser.wav --wait 60 > "$OUT/case_text_weather.json"; echo "text/weather (needs web tool) rc=$?"
$P "$S/ws_case.py" --mode cascade --text "What time is it now?" --wait 60 > "$OUT/case_cascade_time.json"; echo "cascade/time (MCP time via uvx) rc=$?"
$P "$S/ws_case.py" --mode cascade --text "Tell me a short fun fact about owls." --wait 60 > "$OUT/case_cascade_plain.json"; echo "cascade/plain rc=$?"
$P "$S/ws_case.py" --mode cascade --wav logs/cases/weather_browser.wav --wait 60 > "$OUT/case_cascade_weather_voice.json"; echo "cascade/voice-weather rc=$?"
$P "$S/ws_case.py" --mode duplex --wav logs/cases/weather_browser.wav --wait 45 > "$OUT/case_duplex_weather.json"; echo "duplex/weather rc=$?"
sleep 25      # memory writes happen after 15 s idle
echo "== stopping inside netns"
"$S/svc.sh" stop all
kill "$STRACE" 2>/dev/null || true
