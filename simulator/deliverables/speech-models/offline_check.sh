#!/usr/bin/env bash
# Offline check for one bundle, no root (owner: devops).
#   deliverables/speech-models/offline_check.sh <bundle-name|dir> [outdir]
# Runs the bundle's selftest (manifest "selftest") under strace with:
#   * offline env (HF_HUB_OFFLINE, TRANSFORMERS_OFFLINE, ...), HTTP(S)/ALL_PROXY -> dead local port,
#   * an empty throw-away HOME / XDG_CACHE_HOME (no hidden per-user cache such as ~/.cache/huggingface),
#   * strace -f -e trace=%network,openat: every socket()/connect()/sendto() and every opened file is logged.
# PASS = selftest ok AND no non-loopback connect/sendto AND no AF_INET/AF_INET6 socket() AND no opened file
#        outside {weights dir, python env / site-packages, repo (bundle runtime + venv .pth paths), /usr /lib /etc /proc /sys /dev /tmp}.
# Weaker than a network namespace (needs root, not used here) but catches every syscall-level network attempt
# on the exercised path. Output: <outdir>/{strace.txt,report.txt} (default reports/speech/data/devops/bundles/<name>/offline).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
B="$1"; [ -d "$B" ] || B="$HERE/$B"; B=$(cd "$B" && pwd); NAME=$(basename "$B")
ROOT=$(cd "$HERE/../.." && pwd)
OUT="${2:-$ROOT/reports/speech/data/devops/bundles/$NAME/offline}"; mkdir -p "$OUT"
PY="${PYTHON:-$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]+"/manifest.json"))["runtime"].get("python_bin",""))' "$B")}"
PY="${PY:-$ROOT/.venv/bin/python}"
TMPH=$(mktemp -d); trap 'rm -rf "$TMPH"' EXIT
mapfile -t META < <("$PY" -c '
import json,sys,os
m=json.load(open(sys.argv[1]+"/manifest.json")); w=os.environ.get("SPEECH_BUNDLES_ROOT")
wd=os.path.join(w,m["name"]) if w else m["weights_dir"]; st=m.get("selftest",{})
inp=st.get("input",""); inp=os.path.join(wd,inp[1:]) if inp.startswith("@") else inp
print(wd); print(m["task"]); print(inp); print(st.get("expect_contains",""))' "$B")
WDIR=${META[0]}; TASK=${META[1]}; INPUT=${META[2]}; EXPECT=${META[3]:-}
if [ "$TASK" = asr ]; then ARGS=(--json "$INPUT"); else ARGS=(--json -o "$TMPH/out.wav" "$INPUT"); fi
env -i PATH=/usr/bin:/bin HOME="$TMPH" XDG_CACHE_HOME="$TMPH/.cache" LANG=C.UTF-8 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    DO_NOT_TRACK=1 http_proxy=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9 HTTP_PROXY=http://127.0.0.1:9 \
    HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9 no_proxy= \
    ${SPEECH_BUNDLES_ROOT:+SPEECH_BUNDLES_ROOT=$SPEECH_BUNDLES_ROOT} \
  strace -f -qq -e trace=%network,openat -o "$OUT/strace.txt" "$PY" "$B/run.py" "${ARGS[@]}" > "$OUT/result.json" 2> "$OUT/stderr.txt"
RC=$?
PYENV=$("$PY" -c 'import sys;print(sys.prefix)'); PYBASE=$("$PY" -c 'import sys;print(sys.base_prefix)')
"$PY" - "$OUT" "$RC" "$TASK" "$EXPECT" "$WDIR" "$PYENV" "$PYBASE" "$HERE" "$TMPH" "$NAME" <<'EOF'
import json, re, sys, os
out, rc, task, expect, wdir, pyenv, pybase, deliv, tmph, name = sys.argv[1:]
lines = open(f"{out}/strace.txt", errors="replace").read().splitlines()
inet_sock = [l for l in lines if re.search(r"socket\(AF_INET6?,", l)]
conn = [l for l in lines if re.search(r"\b(connect|sendto|sendmsg)\(", l)]
nonlo = [l for l in conn if ("AF_INET" in l and not re.search(r"127\.0\.0\.1|::1\b|inet_addr\(\"127\.", l))]
allowed = [os.path.realpath(p) for p in (wdir, pyenv, pybase, os.path.dirname(os.path.dirname(deliv)), tmph)] + \
          ["/usr/", "/lib", "/etc/", "/proc/", "/sys/", "/dev/", "/tmp/", "/opt/"]
opened = set()
for l in lines:
    m = re.search(r'openat\([^"]*"([^"]+)"[^)]*\)\s*=\s*(\d+)', l)
    if m:
        opened.add(m.group(1))
outside = sorted(p for p in opened if p.startswith("/") and
                 not any(os.path.realpath(p).startswith(a) or p.startswith(a) for a in allowed))
weights_opened = sorted(p for p in opened if os.path.realpath(p).startswith(os.path.realpath(wdir)))
res = open(f"{out}/result.json").read().strip()
ok_out = False
try:
    j = json.loads(res.splitlines()[-1])
    ok_out = (expect.lower() in j.get("text", "").lower()) if task == "asr" else (j.get("audio_s", 0) > 0.5)
except Exception:
    j = None
passed = rc == "0" and ok_out and not nonlo and not inet_sock and not outside
rep = {"bundle": name,
       "pass": passed, "rc": int(rc), "selftest_ok": ok_out, "af_inet_sockets": len(inet_sock),
       "non_loopback_connects": len(nonlo), "files_opened": len(opened),
       "weights_files_opened": weights_opened, "files_outside_allowed": outside[:50],
       "result": j}
json.dump(rep, open(f"{out}/report.json", "w"), indent=1, ensure_ascii=False)
print(f"offline_check {rep['bundle']}: {'PASS' if passed else 'FAIL'} rc={rc} selftest={ok_out} "
      f"inet_sockets={len(inet_sock)} non_loopback_connects={len(nonlo)} files_outside={len(outside)}")
for p in outside[:20]:
    print("  outside:", p)
for l in (inet_sock + nonlo)[:20]:
    print("  net:", l)
sys.exit(0 if passed else 1)
EOF
