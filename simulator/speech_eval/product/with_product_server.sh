#!/usr/bin/env bash
# Run a command against a product-eval voice-runtime instance (port 8766, memory off, own DB),
# swapped in for the baseline voice-runtime (same GPU footprint: one Voxtral worker). Takes the
# bench lock itself and restores the baseline voice-runtime afterwards.
#
#   speech_eval/product/with_product_server.sh <cmd...>
set -uo pipefail
ROOT=/home/tcl/projects/intelligent_wakeup-sim
TEAM=$ROOT/logs/speech-team
SRV=/srv/llm/benchmarks/speech/product/server
mkdir -p "$SRV"
if [[ "${_PRODUCT_LOCKED:-}" != 1 ]]; then
  # -o: the lock fd is not inherited by this script, so daemons started below cannot keep the lock
  exec env _PRODUCT_LOCKED=1 flock -o "$TEAM/bench.lock" "$0" "$@"
fi
export SVC_WHO=product
# PRODUCT_CODE=baseline (default): voice_runtime from the worktree at the charter commit 10d5f2b
# (/srv/llm/benchmarks/speech/product/code-baseline, third_party symlinked) = the stack as found;
# PRODUCT_CODE=repo: the working tree (with the product fixes).
CODE="${PRODUCT_CODE:-baseline}"
PYP=""; [[ $CODE == baseline ]] && PYP=/srv/llm/benchmarks/speech/product/code-baseline
log() { printf '%s\tproduct\t%s\n' "$(date -Is)" "$*" >> "$TEAM/services.log"; }

"$ROOT/scripts/speech/svc.sh" stop voice
log "start product-eval voice-runtime :8766 (speech_eval/product/product.toml, memory off, code=$CODE)"
# own session/process group, so the server and its Voxtral worker can be stopped together
cd "$SRV"
env PYTHONPATH="$PYP" setsid "$ROOT/.venv/bin/voice-runtime" --config "$ROOT/speech_eval/product/product.toml" \
    >> "$SRV/voice-runtime.log" 2>&1 < /dev/null &
pid=$!          # setsid execs the server (fork only if it is a group leader -- it is not, being a bg job)
cd "$ROOT"
srv_pids() { pgrep -f -- "voice-runtime --config $ROOT/speech_eval/product/product.toml"; }
ok=0
for _ in $(seq 1 180); do
  if curl -sf -m 2 -o /dev/null 127.0.0.1:8766/ && pgrep -f 'voice_runtime/stt_worker.py' >/dev/null; then ok=1; break; fi
  sleep 1
done
sleep 25   # Voxtral worker loads its weights after spawning; text/cascade sessions await it anyway
rc=1
if [[ $ok == 1 ]]; then "$@"; rc=$?; else echo "product server did not come up" >&2; fi
log "stop product-eval voice-runtime pid=$pid ($(srv_pids | tr '\n' ' '))"
for p in $(srv_pids); do kill -TERM "$p" 2>/dev/null; done
for _ in $(seq 1 60); do [[ -z "$(srv_pids)" ]] && break; sleep 1; done
for p in $(srv_pids); do kill -KILL "$p" 2>/dev/null; done
pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
[[ -n "$pgid" ]] && kill -TERM -- "-$pgid" 2>/dev/null
for _ in $(seq 1 15); do pgrep -f 'voice_runtime/stt_worker.py' >/dev/null || break; sleep 1; done
pkill -f 'voice_runtime/stt_worker.py' 2>/dev/null || true
sleep 2
if [[ -n "$(srv_pids)" ]] || curl -sf -m 2 -o /dev/null 127.0.0.1:8766/; then
  log "WARNING: product-eval server still alive: $(srv_pids | tr '\n' ' ')"
else
  log "product-eval voice-runtime stopped"
fi
"$ROOT/scripts/speech/svc.sh" start voice
exit $rc
