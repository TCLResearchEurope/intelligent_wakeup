#!/bin/sh
# Intelligent Wakeup Simulator container entrypoint.
#   (default) | serve   boot checks, then the voice runtime on :8765
#   check [quick|full]  boot checks only (exit code 1 on failure)
#   shell               a shell inside the image
set -u
: "${IWSIM_LLM_URL:=http://iwsim-llm:8080/v1}"     # k8s Service; any OpenAI-compatible endpoint works
: "${IWSIM_LLM_MODEL:=gemma-4-26b-a4b-it}"
: "${IWSIM_LLM_LABEL:=Gemma 4 26B-A4B}"
: "${IWSIM_MEMORY:=true}"
: "${IWSIM_WEATHER:=true}"
: "${IWSIM_PTT_THREADS:=4}"
: "${IWSIM_TZ:=Europe/Warsaw}"
: "${IWSIM_CHECK:=auto}"            # auto = full on the first boot of this image (per data volume), then quick
: "${IWSIM_CHECK_STRICT:=1}"        # 1 = do not start the server when a check fails
: "${IWSIM_HTTPS_PORT:=8443}"       # also serve HTTPS (self-signed) so the mic works on a non-localhost URL; 0 = off
: "${IWSIM_TLS_DIR:=/app/data/tls}" # cert.pem + key.pem; generated once if missing (kept on the data volume)
export IWSIM_LLM_URL IWSIM_LLM_MODEL IWSIM_LLM_LABEL IWSIM_MEMORY IWSIM_WEATHER IWSIM_PTT_THREADS IWSIM_TZ
export IWSIM_CONFIG=/tmp/iwsim-config.toml IWSIM_CHECK_REPORT=/app/data/checks/boot-check.json
cd /app
python -c 'import os,sys; open(sys.argv[2],"w").write(os.path.expandvars(open(sys.argv[1]).read()))' \
    /app/docker/config.docker.toml "$IWSIM_CONFIG" || exit 1
mkdir -p /app/data/checks /app/data/logs

tls_args() {
    [ "$IWSIM_HTTPS_PORT" != 0 ] || return 0
    if [ ! -s "$IWSIM_TLS_DIR/cert.pem" ] || [ ! -s "$IWSIM_TLS_DIR/key.pem" ]; then
        mkdir -p "$IWSIM_TLS_DIR"
        san="DNS:localhost,DNS:iwsim,DNS:iwsim.default.svc,DNS:iwsim.default.svc.cluster.local,IP:127.0.0.1"
        for ip in $(hostname -i 2>/dev/null) ${IWSIM_TLS_EXTRA_SAN:-}; do
            case "$ip" in *:*) ;; [0-9]*) san="$san,IP:$ip" ;; *) san="$san,DNS:$ip" ;; esac
        done
        openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -subj "/CN=iwsim" -addext "subjectAltName=$san" \
            -keyout "$IWSIM_TLS_DIR/key.pem" -out "$IWSIM_TLS_DIR/cert.pem" 2>/dev/null \
            || { echo "TLS: openssl failed, HTTPS off" >&2; return 0; }
        chmod 600 "$IWSIM_TLS_DIR/key.pem"
        echo "TLS: generated self-signed cert ($san)" >&2
    fi
    echo "--https-port $IWSIM_HTTPS_PORT --tls-cert $IWSIM_TLS_DIR/cert.pem --tls-key $IWSIM_TLS_DIR/key.pem"
}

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
        exec python -m voice_runtime.server --config "$IWSIM_CONFIG" --port "${IWSIM_PORT:-8765}" $(tls_args) ;;
    *)
        exec "$@" ;;
esac
