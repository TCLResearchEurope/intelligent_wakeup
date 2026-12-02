#!/usr/bin/env bash
# Service helper for the Intelligent Wakeup Sim stack (speech team). Owner: devops.
#
#   scripts/speech/svc.sh status  [all|gufo|omni|voice]     pid, uptime, health, RSS, GPU mem (fdinfo), CU mask
#   scripts/speech/svc.sh stop    <all|gufo|omni|voice>     SIGTERM, wait up to 60 s, then SIGKILL
#   scripts/speech/svc.sh start   <all|gufo|omni|voice>     start with the baseline command line, wait for health
#   scripts/speech/svc.sh restore-baseline                  start whatever is missing (omni -> gufo -> voice),
#                                                           then verify cmdlines vs logs/speech-team/baseline-services.txt
#   scripts/speech/svc.sh health                            exit 0 iff all three are healthy (no lock needed)
#   scripts/speech/svc.sh verify                            health + cmdline comparison with the baseline snapshot
#
# Who: set SVC_WHO=<teammate> (default: $USER). Every stop/start is appended to logs/speech-team/services.log.
#
# Locking: stop/start/restore-baseline must run while the caller holds the bench lock, e.g.
#   flock logs/speech-team/bench.lock sh -c 'SVC_WHO=asr scripts/speech/svc.sh stop gufo; <measure>; SVC_WHO=asr scripts/speech/svc.sh start gufo'
# svc.sh never takes bench.lock itself (that would deadlock under the caller's flock). It checks that the lock is
# held by *someone* (refuses otherwise; override with SVC_NOLOCK_OK=1) and serialises its own actions on
# logs/speech-team/svc.lock.
#
# Memory order matters: omni (~11 GiB GTT) must be loaded before gufo (~82 GiB); together 93+ of the 100 GiB GTT.
# `start all` / `restore-baseline` use that order. Starting omni while gufo runs usually still fits, but if GTT
# is short svc.sh refuses (needs SVC_FORCE=1).
set -uo pipefail
export LC_ALL=C

ROOT=/home/tcl/projects/intelligent_wakeup-sim
ALIAS=/home/tcl/projects/multiagent-voice-runtime      # omni was started via this symlinked path (baseline)
TEAM="$ROOT/logs/speech-team"
LOG="$TEAM/services.log"
BENCH_LOCK="$TEAM/bench.lock"
SVC_LOCK="$TEAM/svc.lock"
BASELINE="$TEAM/baseline-services.txt"
CARD=/sys/class/drm/card1/device
WHO="${SVC_WHO:-${USER:-unknown}}"

GUFO_BIN=/home/tcl/projects/gufo/build/release/gufo
OMNI_BIN="$ALIAS/third_party/llama.cpp-omni/build-hip/bin/llama-omni-server"

log() { printf '%s\t%s\t%s\n' "$(date -Is)" "$WHO" "$*" | tee -a "$LOG" >&2; }

# ---------------------------------------------------------------- discovery
pid_of() {   # newest pid of a service, empty if none
  case "$1" in
    gufo)  pgrep -n -x gufo ;;
    omni)  pgrep -n -f '^[^ ]*llama-omni-server( |$)' ;;
    voice) pgrep -n -f '^[^ ]*python[^ ]* [^ ]*/bin/voice-runtime --config config.toml *$' ;;   # baseline instance only
    stt)   pgrep -n -f '^[^ ]*python3 [^ ]*voice_runtime/stt_worker.py' ;;
  esac
}

healthy() {
  case "$1" in
    omni)  curl -sf -m 3 127.0.0.1:9060/health | grep -q '"status":"ok"' ;;
    gufo)  curl -sf -m 3 127.0.0.1:8080/v1/models | grep -q qwen3.8-flash-next ;;
    voice) curl -sf -m 3 -o /dev/null 127.0.0.1:8765/ || return 1   # + Voxtral worker with its weights on the GPU
           local sp; sp=$(pid_of stt); [[ -n "$sp" ]] && awk -v g="$(gpu_mem_gib "$sp")" 'BEGIN{exit !(g>=3)}' ;;
  esac
}

gpu_mem_gib() {  # sum of drm-memory-gtt+vram over unique DRM clients of a pid
  local pid=$1
  awk '/^drm-client-id:/{c=$2} /^drm-memory-(gtt|vram):/{m[c]+=$2} END{s=0; for(k in m) s+=m[k]; printf "%.2f", s/1048576}' \
    /proc/"$pid"/fdinfo/* 2>/dev/null || echo 0
}

# Daemons must not inherit the caller's lock fds (bench.lock under flock, svc.lock fd 9), or they hold the
# bench lock for their whole lifetime. Call inside the launching subshell, right before nohup.
close_fds() { local f n; for f in /proc/$BASHPID/fd/*; do n=${f##*/}; (( n > 2 )) && eval "exec $n>&-"; done 2>/dev/null; true; }

gtt_free_gib() { awk -v u="$(cat $CARD/mem_info_gtt_used)" -v t="$(cat $CARD/mem_info_gtt_total)" 'BEGIN{printf "%.1f",(t-u)/2^30}'; }

status_one() {
  local s=$1 pid h
  pid=$(pid_of "$s")
  if healthy "$s"; then h=healthy; else h=DOWN; fi
  if [[ -z "$pid" ]]; then printf '%-6s %-8s %s\n' "$s" "-" "$h"; return; fi
  local et rss cu
  et=$(ps -o etime= -p "$pid" | tr -d ' ')
  rss=$(awk '/^VmRSS/{printf "%.2f",$2/1048576}' /proc/"$pid"/status)
  cu=$(tr '\0' '\n' < /proc/"$pid"/environ 2>/dev/null | sed -n 's/^HSA_CU_MASK=//p')
  printf '%-6s pid=%-8s %-8s up=%-12s rss=%sGiB gpu=%sGiB cu_mask=%s\n' "$s" "$pid" "$h" "$et" "$rss" "$(gpu_mem_gib "$pid")" "${cu:-none}"
  if [[ $s == voice ]]; then
    local sp; sp=$(pid_of stt)
    [[ -n "$sp" ]] && printf '  stt    pid=%-8s rss=%sGiB gpu=%sGiB\n' "$sp" \
      "$(awk '/^VmRSS/{printf "%.2f",$2/1048576}' /proc/"$sp"/status)" "$(gpu_mem_gib "$sp")"
  fi
}

status() {
  local list=("$@"); [[ ${#list[@]} -eq 0 || ${list[0]} == all ]] && list=(omni gufo voice)
  for s in "${list[@]}"; do status_one "$s"; done
  printf 'GTT %s / %s GiB used; RAM available %s GiB\n' \
    "$(awk '{printf "%.1f",$1/2^30}' $CARD/mem_info_gtt_used)" "$(awk '{printf "%.1f",$1/2^30}' $CARD/mem_info_gtt_total)" \
    "$(awk '/MemAvailable/{printf "%.1f",$2/1048576}' /proc/meminfo)"
}

# ---------------------------------------------------------------- locking
need_lock() {
  [[ "${SVC_NOLOCK_OK:-0}" == 1 ]] && return 0
  if flock -n "$BENCH_LOCK" true 2>/dev/null; then
    echo "svc.sh: bench lock is not held. Run under: flock $BENCH_LOCK <cmd>  (or SVC_NOLOCK_OK=1)" >&2
    exit 3
  fi
}

# ---------------------------------------------------------------- actions
wait_health() {  # svc seconds
  local s=$1 n=$2 i
  for ((i = 0; i < n; i++)); do healthy "$s" && return 0; sleep 1; done
  return 1
}

stop_one() {
  local s=$1 pid i
  pid=$(pid_of "$s")
  if [[ -z "$pid" ]]; then log "stop $s: not running"; return 0; fi
  log "stop $s pid=$pid (SIGTERM)"
  kill -TERM "$pid" 2>/dev/null
  for ((i = 0; i < 60; i++)); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  if kill -0 "$pid" 2>/dev/null; then log "stop $s pid=$pid: still alive after 60 s, SIGKILL"; kill -KILL "$pid"; sleep 2; fi
  if [[ $s == voice ]]; then   # the STT worker is a child (via nix develop); make sure it is gone
    for ((i = 0; i < 15; i++)); do [[ -z "$(pid_of stt)" ]] && break; sleep 1; done
    local sp; sp=$(pid_of stt); [[ -n "$sp" ]] && { log "stop voice: killing leftover stt_worker $sp"; kill -TERM "$sp"; }
  fi
  sleep 1
  log "stop $s done; GTT free $(gtt_free_gib) GiB"
}

launch() {  # logfile cmd... : detached daemon, no inherited fds (locks, pipes), no lingering wrapper shell
  local logf=$1; shift
  ( cd "$ROOT" || exit 1; close_fds; exec nohup "$@" >> "$logf" 2>&1 < /dev/null ) > /dev/null 2>&1 &
  disown 2>/dev/null || true
}

start_one() {
  local s=$1 pid
  if healthy "$s"; then log "start $s: already healthy (pid $(pid_of "$s"))"; [[ $s == omni ]] && omni_warm; return 0; fi
  pid=$(pid_of "$s")
  if [[ -n "$pid" ]]; then log "start $s: pid $pid exists but unhealthy; waiting 30 s before giving up"; wait_health "$s" 30 && return 0; return 1; fi
  local need=0
  case $s in omni) need=11.5 ;; gufo) need=82 ;; esac
  if [[ $need != 0 && "${SVC_FORCE:-0}" != 1 ]] && awk -v f="$(gtt_free_gib)" -v n=$need 'BEGIN{exit !(f<n)}'; then
    log "start $s: refused, only $(gtt_free_gib) GiB GTT free (needs ~$need). Stop other GPU jobs or SVC_FORCE=1"; return 1
  fi
  case $s in
    omni)
      log "start omni"
      launch "$ROOT/logs/omni-server.log" "$ALIAS/scripts/run-omni-server.sh"
      wait_health omni 180 && omni_warm ;;
    gufo)
      # SVC_GUFO_CU_MASK: unset = baseline 0:0-23; "none" = 0:0-39 (all 40 CUs); else e.g. 0:0-31 (experiments only)
      local m="${SVC_GUFO_CU_MASK:-0:0-23}"
      log "start gufo (HSA_CU_MASK=$m)"
      # run-router-llm.sh replaces an empty mask with 0:0-23, so "none" = all 40 CUs of the 8060S enabled
      [[ $m == none ]] && m=0:0-39
      launch "$ROOT/logs/router-llm.log" env HSA_CU_MASK="$m" "$ROOT/scripts/run-router-llm.sh"
      wait_health gufo 400 ;;
    voice)
      log "start voice-runtime"
      launch "$ROOT/logs/voice-runtime.log" "$ROOT/.venv/bin/voice-runtime" --config config.toml
      wait_health voice 180 ;;
  esac
  local rc=$?
  if [[ $rc -eq 0 ]]; then log "start $s ok pid=$(pid_of "$s"); GTT free $(gtt_free_gib) GiB"; else log "start $s FAILED (see logs/)"; fi
  return $rc
}

omni_warm() {  # llama-omni-server loads MiniCPM-o (~11 GiB GTT) only on the first duplex session; do one so the
               # restored state equals the baseline (model resident). SVC_OMNI_WARM=0 skips.
  [[ "${SVC_OMNI_WARM:-1}" == 1 ]] || return 0
  local g; g=$(gpu_mem_gib "$(pid_of omni)")
  awk -v g="$g" 'BEGIN{exit !(g>=5)}' && return 0
  log "omni warm-up (duplex session on logs/cases/silence)"
  ( cd "$ROOT" && close_fds; timeout 300 "$ROOT/.venv/bin/python" scripts/duplex_probe.py --case logs/cases/silence --no-video \
      --tail 1 --out /dev/null > /dev/null 2>&1 < /dev/null )
  log "omni warm-up done; omni GPU $(gpu_mem_gib "$(pid_of omni)") GiB"
  return 0
}

cmdline_of() { tr '\0' ' ' < /proc/"$1"/cmdline; }

matches_baseline() {  # svc -> 0 if running with the baseline cmdline (and, for gufo, the baseline CU mask)
  local s=$1 pid cur want
  pid=$(pid_of "$s"); [[ -z "$pid" ]] && return 1
  cur=$(cmdline_of "$pid")
  case $s in
    omni)  want=$(grep -m1 'llama-omni-server ' "$BASELINE") ;;
    gufo)  want=$(grep -m1 'gufo serve ' "$BASELINE") ;;
    voice) want=$(grep -m1 'bin/voice-runtime ' "$BASELINE") ;;
  esac
  [[ "${cur% }" == "${want% }" ]] || return 1
  [[ $s != gufo ]] || tr '\0' '\n' < /proc/"$pid"/environ | grep -qx 'HSA_CU_MASK=0:0-23'
}

verify() {  # health + cmdline vs baseline snapshot
  local rc=0 s pid cur want
  for s in omni gufo voice stt; do
    pid=$(pid_of "$s")
    if [[ -z "$pid" ]]; then echo "verify $s: NOT RUNNING"; rc=1; continue; fi
    cur=$(cmdline_of "$pid")
    case $s in
      omni)  want=$(grep -m1 'llama-omni-server ' "$BASELINE") ;;
      gufo)  want=$(grep -m1 'gufo serve ' "$BASELINE") ;;
      voice) want=$(grep -m1 'bin/voice-runtime ' "$BASELINE") ;;
      stt)   want=$(grep -m1 'stt_worker.py ' "$BASELINE") ;;
    esac
    if [[ "${cur% }" == "${want% }" ]]; then echo "verify $s pid=$pid: cmdline matches baseline"
    else echo "verify $s pid=$pid: CMDLINE DIFFERS"; echo "   now:      $cur"; echo "   baseline: $want"; rc=1; fi
  done
  local g; g=$(pid_of gufo)
  if [[ -n "$g" ]]; then
    if tr '\0' '\n' < /proc/"$g"/environ | grep -qx 'HSA_CU_MASK=0:0-23'; then echo "verify gufo: HSA_CU_MASK=0:0-23"; else echo "verify gufo: CU MASK MISSING"; rc=1; fi
  fi
  for s in omni gufo voice; do if healthy "$s"; then echo "health $s: ok"; else echo "health $s: FAIL"; rc=1; fi; done
  return $rc
}

expand() { [[ "${1:-}" == all ]] && echo "$2" || echo "$1"; }

cmd="${1:-status}"; shift || true
case "$cmd" in
  status) status "$@" ;;
  health) r=0; for s in omni gufo voice; do if healthy $s; then echo "$s ok"; else echo "$s FAIL"; r=1; fi; done; exit $r ;;
  verify) verify ;;
  stop|start|restore-baseline)
    need_lock
    exec 9>>"$SVC_LOCK"; flock -w 900 9 || { echo "svc.sh: svc.lock busy" >&2; exit 4; }
    case "$cmd" in
      stop)  [[ -z "${1:-}" ]] && { echo "usage: svc.sh stop <all|gufo|omni|voice>" >&2; exit 2; }
             for s in $(expand "$1" "voice gufo omni"); do stop_one "$s"; done ;;
      start) [[ -z "${1:-}" ]] && { echo "usage: svc.sh start <all|gufo|omni|voice>" >&2; exit 2; }
             r=0; for s in $(expand "$1" "omni gufo voice"); do start_one "$s" || r=1; done; exit $r ;;
      restore-baseline)
             log "restore-baseline"
             unset SVC_GUFO_CU_MASK
             for s in voice gufo omni; do   # running with a non-baseline cmdline/CU mask -> restart it
               if [[ -n "$(pid_of "$s")" ]] && ! matches_baseline "$s"; then log "restore-baseline: $s differs from baseline, restarting"; stop_one "$s"; fi
             done
             r=0; for s in omni gufo voice; do start_one "$s" || r=1; done
             verify || r=1
             log "restore-baseline rc=$r"; exit $r ;;
    esac ;;
  *) sed -n '2,20p' "$0"; exit 2 ;;
esac
