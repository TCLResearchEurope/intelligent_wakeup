#!/usr/bin/env bash
# Locked body of offline_check.sh. Arg: OUT dir.
set -uo pipefail
OUT="$1"; ROOT=/home/tcl/projects/intelligent_wakeup-sim; ALIAS=/home/tcl/projects/multiagent-voice-runtime
S="$ROOT/scripts/speech"; P="$ROOT/.venv/bin/python"; cd "$ROOT"
export SVC_WHO=devops

close_fds() { local f n; for f in /proc/$BASHPID/fd/*; do n=${f##*/}; (( n > 2 )) && eval "exec $n>&-"; done 2>/dev/null; true; }
traced() {  # name logfile cmd...   start a daemon under strace (connect/sendto of it and all children)
  local name=$1 logf=$2; shift 2
  ( cd "$ROOT" || exit 1; close_fds
    exec strace -f -qq --seccomp-bpf -e trace=connect,sendto -s 256 -o "$PH/$name.strace" "$@" >> "$logf" 2>&1 < /dev/null ) > /dev/null 2>&1 &
}
wait_h() { for i in $(seq "$2"); do curl -sf -m 2 "$1" > /dev/null && return 0; sleep 1; done; return 1; }

phase() {  # name
  PH="$OUT/$1"; rm -rf "$PH"; mkdir -p "$PH"
  echo "== phase $1 $(date -Is)"; env | grep -E "OFFLINE|PROXY|TELEMETRY|TRACK|NIX_CONFIG|POSTHOG" | sort | sed 's/^/   env /'
  "$S/svc.sh" stop all
  t0=$(date +%s)
  traced omni "$PH/omni.log" "$ALIAS/scripts/run-omni-server.sh"; wait_h 127.0.0.1:9060/health 180 || echo "omni FAILED to start"
  traced gufo "$PH/gufo.log" env HSA_CU_MASK=0:0-23 "$ROOT/scripts/run-router-llm.sh"; wait_h 127.0.0.1:8080/v1/models 400 || echo "gufo FAILED to start"
  traced voice "$PH/voice.log" "$ROOT/.venv/bin/voice-runtime" --config config.toml
  for i in $(seq 300); do "$S/svc.sh" health > /dev/null 2>&1 && break; sleep 1; done
  echo "stack healthy after $(( $(date +%s) - t0 )) s"; "$S/svc.sh" health
  $P "$S/ws_case.py" --mode cascade --text "Tell me a short fun fact about owls." --wait 60 > "$PH/case_cascade_plain.json"; echo "cascade/plain (LLM only) rc=$?"
  $P "$S/ws_case.py" --mode cascade --text "What time is it now?" --wait 60 > "$PH/case_cascade_time.json"; echo "cascade/time (MCP time server via uvx) rc=$?"
  $P "$S/ws_case.py" --mode text --wav logs/cases/weather_browser.wav --wait 60 > "$PH/case_text_weather.json"; echo "text/voice weather (Voxtral + web tool) rc=$?"
  $P "$S/ws_case.py" --mode duplex --wav logs/cases/weather_browser.wav --wait 45 > "$PH/case_duplex_weather.json"; echo "duplex/voice weather (MiniCPM-o + Parakeet + router) rc=$?"
  sleep 25                                    # memory writes (Mem0 -> gufo, fastembed) after 15 s idle
  "$S/svc.sh" stop all
  sleep 2
  for f in "$PH"/*.strace; do
    n=$(basename "$f" .strace)
    grep -E 'connect\(' "$f" | grep -E 'AF_INET' | grep -vE 'inet_addr\("127\.|"::1"|::ffff:127\.' \
      | grep -oE 'sin6?_port=htons\([0-9]+\), (sin_addr=inet_addr\("[^"]+"\)|sin6_flowinfo=[^,]+, inet_pton\(AF_INET6, "[^"]+"\))' \
      | sed -E 's/sin6?_port=htons\(([0-9]+)\), .*"([^"]+)".*/\2:\1/' | sort | uniq -c | sort -rn > "$PH/$n.remote_connects.txt"
    # DNS: queries go to systemd-resolved 127.0.0.53:53 (loopback) - decode the names from the sendto payloads
    grep -E 'sendto\(.*htons\(53\)|sendto\([0-9]+, "\\\\[0-9x]' "$f" | grep -oE '\\[0-9]{1,3}[a-z0-9-]+(\\[0-9]{1,3}[a-z0-9-]+)+' \
      | sed -E 's/\\[0-9]{1,3}/./g; s/^\.//' | sort | uniq -c | sort -rn > "$PH/$n.dns.txt"
    echo "-- $n: remote connects:"; sed 's/^/     /' "$PH/$n.remote_connects.txt"; echo "-- $n: DNS names:"; sed 's/^/     /' "$PH/$n.dns.txt"
  done
  grep -hiE "offline|connection|resolve|proxy|huggingface|posthog|error" "$PH/voice.log" | sort | uniq -c | sort -rn | head -30 > "$PH/voice_log_net_errors.txt"
}

( phase default )
(
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
         MEM0_TELEMETRY=False POSTHOG_DISABLED=1 DO_NOT_TRACK=1 ANONYMIZED_TELEMETRY=False \
         UV_OFFLINE=1 NIX_CONFIG=$'substitute = false\nconnect-timeout = 1' \
         HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9 \
         http_proxy=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9 all_proxy=http://127.0.0.1:9 \
         NO_PROXY=127.0.0.1,localhost,::1 no_proxy=127.0.0.1,localhost,::1
  phase offline
)
echo "== restore $(date -Is)"
"$S/svc.sh" restore-baseline
for f in "$OUT"/*/case_*.json; do echo "$(basename "$(dirname "$f")")/$(basename "$f"): $(python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print('ok' if d['ok'] else 'FAIL', d['errors'][:2], [t['name'] if 'name' in t else str(t)[:80] for t in d['tool_results']][:3])" "$f" 2>&1)"; done
