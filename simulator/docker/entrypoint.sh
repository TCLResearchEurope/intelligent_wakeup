#!/bin/sh
# Intelligent Wakeup Simulator container entrypoint.
#   (default) | serve   boot checks, then the voice runtime on :8765
#   check [quick|full]  boot checks only (exit code 1 on failure)
#   shell               a shell inside the image
set -u
: "${IWSIM_LLM_URL:=http://host.docker.internal:8080/v1}"
: "${IWSIM_LLM_MODEL:=qwen3.8-flash-next}"
: "${IWSIM_SWITCH_BACKEND:=llama-swap}"
: "${IWSIM_SWAP_URL:=http://host.docker.internal:8080}"
: "${IWSIM_MEMORY:=true}"
: "${IWSIM_WEATHER:=true}"
: "${IWSIM_PTT_THREADS:=4}"
: "${IWSIM_TZ:=Europe/Warsaw}"
: "${IWSIM_CHECK:=auto}"            # auto = full on the first boot of this image (per data volume), then quick
: "${IWSIM_CHECK_STRICT:=1}"        # 1 = do not start the server when a check fails
export IWSIM_LLM_URL IWSIM_LLM_MODEL IWSIM_SWITCH_BACKEND IWSIM_SWAP_URL IWSIM_MEMORY IWSIM_WEATHER IWSIM_PTT_THREADS IWSIM_TZ
export IWSIM_CONFIG=/tmp/iwsim-config.toml IWSIM_CHECK_REPORT=/app/data/checks/boot-check.json
cd /app
python -c 'import os,sys; open(sys.argv[2],"w").write(os.path.expandvars(open(sys.argv[1]).read()))' \
    /app/docker/config.docker.toml "$IWSIM_CONFIG" || exit 1
mkdir -p /app/data/checks /app/data/logs

run_checks() {
    mode="$1"
    if [ "$mode" = auto ]; then
        id=$(sha256sum /opt/iwsim/MANIFEST.json 2>/dev/null | cut -c1-16)
        if [ -f "/app/data/checks/full-ok-$id" ]; then mode=quick; else mode=full; fi
    fi
    python /app/docker/iwsim_check.py --mode "$mode"
    rc=$?
    if [ $rc -eq 0 ] && [ "$mode" = full ] && [ -n "${id:-}" ]; then touch "/app/data/checks/full-ok-$id"; fi
    return $rc
}

case "${1:-serve}" in
    check)
        run_checks "${2:-full}"; exit $? ;;
    shell)
        exec /bin/bash ;;
    serve)
        if [ "$IWSIM_CHECK" != off ]; then
            if ! run_checks "$IWSIM_CHECK"; then
                if [ "$IWSIM_CHECK_STRICT" = 1 ]; then
                    echo "boot checks failed: not starting (set IWSIM_CHECK_STRICT=0 to start anyway)" >&2
                    exit 1
                fi
                echo "boot checks failed: starting anyway (IWSIM_CHECK_STRICT=0)" >&2
            fi
        fi
        exec python -m voice_runtime.server --config "$IWSIM_CONFIG" --port "${IWSIM_PORT:-8765}" ;;
    *)
        exec "$@" ;;
esac
