#!/usr/bin/env bash
# Offline-operation check WITHOUT root (owner: devops). Takes the bench lock (~12 min); stack restored afterwards.
#   scripts/speech/offline_check.sh      -> reports/speech/data/devops/offline/{default,offline}/
#
# Phase "default": the stack exactly as deployed (network available), every process (omni, gufo, voice runtime and
#   all children: Voxtral worker via `nix develop`, MCP servers via `uvx`, …) started under
#   `strace -f -e trace=connect,sendto`; WS acceptance cases run. Every non-loopback connect() and every DNS query
#   = a network dependency of normal operation (hidden or not).
# Phase "offline": same, but with offline switches for every library found (HF_HUB_OFFLINE, …, telemetry off,
#   UV_OFFLINE, nix substitution off) and HTTP(S)/ALL_PROXY pointed at a dead local port, so stray HTTP clients fail
#   loudly. Cases must still pass (except tools that need the internet by design, e.g. weather).
#
# This is WEAKER evidence than a real no-network test: raw sockets that ignore proxies still reach the network
# (they are listed by strace, though), and nothing proves the absence of a code path that was not exercised.
# The real test for BU acceptance (needs root, run once):
#   sudo unshare --net -- sh -c 'ip link set lo up && exec sudo -u <user> -H scripts/speech/offline_inner.sh <out>'
# (see offline_inner.sh; not run here - root netns was not approved on this box).
set -uo pipefail
ROOT=/home/tcl/projects/intelligent_wakeup-sim
OUT="$ROOT/reports/speech/data/devops/offline"; mkdir -p "$OUT"
export SVC_WHO=devops
flock -o "$ROOT/logs/speech-team/bench.lock" "$ROOT/scripts/speech/offline_run.sh" "$OUT" < /dev/null 2>&1 \
  | tee "$OUT/offline_check.log"
