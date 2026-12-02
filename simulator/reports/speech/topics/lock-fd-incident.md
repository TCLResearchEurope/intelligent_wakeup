# Topic: the bench-lock fd leak (operational lesson)

Author: architect (from devops' incident note). Source: `logs/speech-team/devops.md` 2026-11-26 12:30, fix 92342e0.

What happened: `svc.sh start voice` was run inside `flock bench.lock …`. The started voice-runtime daemon inherited the
open lock file descriptor and kept the lock after the script exited, so every teammate's locked job queued for ~25 min
(12:03–12:29) until the daemon was stopped. Fix: svc.sh closes inherited fds before starting daemons; rule: start
long-lived processes from inside a lock only with `flock -o` (or close fds).

Why it matters beyond this team: `iwsim-speechd` will be started by a BU's init system next to other services that use
advisory locks or pass fds. The daemon should close all inherited fds except stdio at start (or be spawned with
`close_fds`), and its own model-load / device locks must not be inheritable (`O_CLOEXEC`). Added as a requirement in
the packaging notes of `docs/speech-interface.md`.
