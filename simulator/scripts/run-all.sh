#!/usr/bin/env bash
# Start the whole stack, each piece in the background with its log in logs/:
#   1. llama-omni-server (MiniCPM-o 4.5 duplex)        :9060   logs/omni-server.log
#   2. gufo Qwen3.8 Flash-Next (router + ask_expert)   :8080   logs/router-llm.log
#   3. voice runtime (ASR + router + browser client)   :8765   logs/voice-runtime.log
# Already-running services are left alone. Stop everything with: scripts/run-all.sh stop
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs

if [[ "${1:-}" == "stop" ]]; then
  pkill -x voice-runtime || true
  pkill -x gufo || true
  pkill -x llama-omni-serv || true
  exit 0
fi

wait_for() {  # url name seconds
  for _ in $(seq 1 "$3"); do curl -sf "$1" >/dev/null && { echo "  $2 up"; return 0; }; sleep 1; done
  echo "  $2 did not come up; see logs/" >&2; return 1
}

# Order matters for memory: the omni server (~11 GiB) first, then Flash-Next (~82 GiB), which
# together use ~93 of the 100 GiB GTT. Do not start other GPU models alongside.
if ! curl -sf 127.0.0.1:9060/health >/dev/null; then
  echo "starting llama-omni-server"
  nohup scripts/run-omni-server.sh > logs/omni-server.log 2>&1 &
  wait_for 127.0.0.1:9060/health omni 120
fi
if ! curl -sf 127.0.0.1:8080/v1/models >/dev/null; then
  echo "starting gufo Flash-Next (CUs 0-23)"
  nohup scripts/run-router-llm.sh > logs/router-llm.log 2>&1 &
  wait_for 127.0.0.1:8080/v1/models router-llm 300
fi
if ! curl -sf 127.0.0.1:8765/ >/dev/null; then
  echo "starting voice runtime"
  CFG=(); [[ -f config.toml ]] && CFG=(--config config.toml)
  nohup uv run voice-runtime "${CFG[@]}" > logs/voice-runtime.log 2>&1 &
  wait_for 127.0.0.1:8765/ voice-runtime 120
fi
echo "open http://127.0.0.1:8765  (remote: ssh -L 8765:127.0.0.1:8765 <this-host>)"
