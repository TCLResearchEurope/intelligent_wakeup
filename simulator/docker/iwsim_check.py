#!/usr/bin/env python3
"""Intelligent Wakeup Simulator container: boot checks (integrity, dependencies, data, services).

  iwsim_check.py --make-manifest          # at image build: hash every shipped file into MANIFEST.json
  iwsim_check.py [--mode quick|full]      # at boot (entrypoint) or by hand: `docker run ... check`

Sections
  integrity     every file in the manifest exists with its size; sha256 for code always, for weights in full mode
  dependencies  Python version, every pinned package in both environments, native libs, CPU features, RAM, disk
  data          speech bundles (manifest + weights; full mode runs each bundle's own selftest), Replay recording,
                embedding model cache, writable data volume
  services      LLM endpoint and model switch (llama-swap) -- reachable or not; never fatal: they run outside

Each check is ok / warn / fail. Exit code 1 if anything failed. Report: JSON + HTML next to it.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import html
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
from importlib import metadata
from pathlib import Path

IWSIM = Path(os.environ.get("IWSIM_HOME", "/opt/iwsim"))
APP = Path(os.environ.get("IWSIM_APP", "/app"))
MANIFEST = IWSIM / "MANIFEST.json"
# what the image ships, hashed at build time
TREES = [APP / "voice_runtime", APP / "deliverables" / "speech-models", APP / "docker", IWSIM / "replay",
         Path("/srv/llm/speech-bundles"), Path(os.environ.get("FASTEMBED_CACHE_PATH", "/opt/fastembed_cache"))]
SKIP_PARTS = {"__pycache__", ".locks"}
SMALL = 4 << 20                 # quick mode still hashes files up to 4 MiB (code, configs, tokens)
KITTEN_PY = "/srv/llm/envs/kitten2/bin/python"

results: list[dict] = []


def check(section: str, name: str):
    def deco(fn):
        t0 = time.perf_counter()
        try:
            status, detail = fn()
        except Exception as e:          # a crashing check is a failed check, with the reason
            status, detail = "fail", f"{type(e).__name__}: {e}"
        results.append({"section": section, "name": name, "status": status, "detail": detail,
                        "ms": round((time.perf_counter() - t0) * 1000)})
        return fn
    return deco


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def shipped_files() -> list[Path]:
    out = []
    for root in TREES:
        if root.is_file():
            out.append(root)
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file() and not p.is_symlink() and not SKIP_PARTS & set(p.parts):
                out.append(p)
    return out


def make_manifest() -> int:
    files = shipped_files()
    with cf.ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        digests = list(ex.map(sha256, files))
    info = {"built": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "python": platform.python_version(),
            "git_commit": os.environ.get("IWSIM_GIT_COMMIT", ""), "base_image": os.environ.get("IWSIM_BASE_IMAGE", ""),
            "version": os.environ.get("IWSIM_VERSION", "")}
    man = {"image": info, "files": {str(p): [p.stat().st_size, d] for p, d in zip(files, digests)}}
    MANIFEST.write_text(json.dumps(man, indent=0))
    total = sum(v[0] for v in man["files"].values())
    print(f"manifest: {len(files)} files, {total / 2**30:.2f} GiB -> {MANIFEST}")
    return 0


# ---------------------------------------------------------------------------------------------------- checks
def run_checks(mode: str, cfg: dict) -> None:
    man = json.loads(MANIFEST.read_text()) if MANIFEST.is_file() else None

    @check("integrity", "manifest")
    def _():
        if not man:
            return "fail", f"{MANIFEST} missing: the image was not built by docker/build.sh"
        i = man["image"]
        return "ok", f"{len(man['files'])} files · built {i['built']} · commit {i['git_commit'][:10] or '?'} · {i['version']}"

    @check("integrity", "files" if mode == "quick" else "files (sha256 of everything)")
    def _():
        if not man:
            return "fail", "no manifest"
        items = list(man["files"].items())
        missing, size_bad = [], []
        to_hash = []
        for p, (size, digest) in items:
            q = Path(p)
            if not q.is_file():
                missing.append(p)
            elif q.stat().st_size != size:
                size_bad.append(p)
            elif mode == "full" or size <= SMALL:
                to_hash.append((q, digest))
        with cf.ThreadPoolExecutor(os.cpu_count() or 4) as ex:
            bad = [str(q) for (q, d), got in zip(to_hash, ex.map(lambda t: sha256(t[0]), to_hash)) if got != d]
        problems = missing + size_bad + bad
        if problems:
            return "fail", (f"{len(missing)} missing, {len(size_bad)} wrong size, {len(bad)} changed: "
                            + ", ".join(problems[:8]) + (" …" if len(problems) > 8 else ""))
        hashed = sum(q.stat().st_size for q, _ in to_hash)
        return "ok", f"{len(items)} present with the right size; sha256 verified for {len(to_hash)} ({hashed / 2**20:.0f} MiB)"

    # ------------------------------------------------------------------ dependencies
    @check("dependencies", "python")
    def _():
        want = (man or {}).get("image", {}).get("python")
        got = platform.python_version()
        return ("ok" if not want or want == got else "fail"), f"{sys.executable} {got}" + (f" (built with {want})" if want and want != got else "")

    def pinned(req: Path) -> list[tuple[str, str]]:
        out = []
        for line in req.read_text().splitlines():
            line = line.split("#")[0].strip()
            if "==" in line:
                n, v = line.split("==", 1)
                out.append((n.strip(), v.strip()))
        return out

    @check("dependencies", "main environment (pinned packages)")
    def _():
        reqs = pinned(APP / "docker" / "requirements-main.txt")
        bad = []
        for n, v in reqs:
            try:
                got = metadata.version(n)
            except metadata.PackageNotFoundError:
                got = None
            if got != v:
                bad.append(f"{n} {got or 'missing'} (want {v})")
        return ("fail", "; ".join(bad[:10])) if bad else ("ok", f"{len(reqs)} packages at the pinned versions")

    @check("dependencies", "main environment (imports)")
    def _():
        import aiohttp, fastembed, httpx, kokoro_onnx, mem0, numpy, onnxruntime, qdrant_client, sherpa_onnx  # noqa: F401,E401
        prov = onnxruntime.get_available_providers()
        return "ok", f"sherpa-onnx {sherpa_onnx.__version__} · onnxruntime {onnxruntime.__version__} ({', '.join(prov)}) · numpy {numpy.__version__}"

    @check("dependencies", "KittenTTS environment")
    def _():
        if not os.access(KITTEN_PY, os.X_OK):
            return "fail", f"{KITTEN_PY} missing"
        reqs = APP / "docker" / "requirements-kitten.txt"
        code = ("import sys,importlib.metadata as m\n"
                "bad=[]\n"
                "for l in open(sys.argv[1]):\n"
                " l=l.split('#')[0].strip()\n"
                " if '==' not in l: continue\n"
                " n,v=l.split('==',1)\n"
                " try: g=m.version(n)\n"
                " except m.PackageNotFoundError: g=None\n"
                " if g!=v: bad.append(f'{n} {g} (want {v})')\n"
                "import kittenml, onnxruntime, torch\n"
                "print('BAD:'+'; '.join(bad) if bad else f'ok torch {torch.__version__} kittenml {m.version(\"kittenml\")}')\n")
        r = subprocess.run([KITTEN_PY, "-c", code, str(reqs)], capture_output=True, text=True, timeout=120)
        out = (r.stdout.strip().splitlines() or [""])[-1]
        if r.returncode or out.startswith("BAD:"):
            return "fail", out[4:] if out.startswith("BAD:") else (r.stderr.strip().splitlines() or ["error"])[-1]
        return "ok", out[3:]

    @check("dependencies", "MCP time server")
    def _():
        servers = cfg.get("mcp_servers", [])
        missing = [s["command"] for s in servers if not shutil.which(s["command"])]
        return ("fail", "not found: " + ", ".join(missing)) if missing else ("ok", ", ".join(s["name"] for s in servers) or "none configured")

    @check("dependencies", "CPU")
    def _():
        flags = set()
        try:
            for line in open("/proc/cpuinfo"):
                if line.startswith("flags"):
                    flags = set(line.split(":", 1)[1].split())
                    break
        except OSError:
            pass
        model = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
        n = os.cpu_count() or 0
        extra = [f for f in ("avx512f", "avx512_vnni", "avx_vnni", "avx512_bf16") if f in flags]
        detail = f"{model} · {n} logical CPUs · avx2 {'yes' if 'avx2' in flags else 'NO'} · {' '.join(extra) or 'no AVX-512/VNNI'}"
        if "avx2" not in flags:
            return "fail", detail + " — the int8 speech models need AVX2"
        return ("warn" if n < 8 else "ok"), detail + (" — fewer than 8 CPUs: give Docker more (WSL: .wslconfig processors=)" if n < 8 else "")

    @check("dependencies", "memory")
    def _():
        mi = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo") if l.split(":")[0] in ("MemTotal", "MemAvailable")}
        tot, av = mi["MemTotal"] / 2**20, mi["MemAvailable"] / 2**20
        d = f"{tot:.1f} GiB total, {av:.1f} GiB available"
        if av < 3:
            return "fail", d + " — push-to-talk needs about 1.5–2.5 GiB (raise the Docker/WSL memory limit)"
        return ("warn" if av < 6 else "ok"), d + (" — tight; WSL: .wslconfig memory=" if av < 6 else "")

    @check("dependencies", "disk (data volume)")
    def _():
        d = APP / "data"
        free = shutil.disk_usage(d if d.exists() else APP).free / 2**30
        return ("warn" if free < 2 else "ok"), f"{free:.1f} GiB free under {d}"

    # ------------------------------------------------------------------ data
    ptt = cfg.get("ptt", {})
    bdir = Path(ptt.get("bundles_dir", "deliverables/speech-models"))
    bdir = bdir if bdir.is_absolute() else APP / bdir
    bundles = sorted(set(ptt.get("asr", {}).values()) | set(ptt.get("tts", {}).values()))

    def selftest(name: str) -> tuple[str, str]:
        m = json.loads((bdir / name / "manifest.json").read_text())
        st = m.get("selftest") or {}
        wd = m["weights_dir"]
        inp = st.get("input", "")
        inp = os.path.join(wd, inp[1:]) if inp.startswith("@") else inp
        py = m["runtime"].get("python_bin") or sys.executable
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HOME": tmp}
            args = [py, str(bdir / name / "run.py"), "--json"]
            args += [inp] if m["task"] == "asr" else ["-o", f"{tmp}/out.wav", inp]
            t0 = time.perf_counter()
            r = subprocess.run(args, capture_output=True, text=True, timeout=300, env=env)
            dt = time.perf_counter() - t0
            if r.returncode:
                return "fail", f"{name}: exit {r.returncode}: {(r.stderr.strip().splitlines() or [''])[-1][:200]}"
            if m["task"] == "asr":
                text = ""
                for line in r.stdout.splitlines():
                    try:
                        text = json.loads(line).get("text", text)
                    except ValueError:
                        pass
                exp = st.get("expect_contains", "")
                ok = exp.lower() in text.lower() if exp else bool(text)
                return ("ok" if ok else "fail"), f"{name}: “{text[:60]}” in {dt:.1f} s" + ("" if ok else f" (expected “{exp}”)")
            size = os.path.getsize(f"{tmp}/out.wav") if os.path.exists(f"{tmp}/out.wav") else 0
            return ("ok" if size > 10_000 else "fail"), f"{name}: {size / 1024:.0f} KiB of audio in {dt:.1f} s"

    @check("data", "speech bundles (push-to-talk)")
    def _():
        if not bundles:
            return "fail", "no [ptt] asr/tts bundles in the config"
        bad = []
        for b in bundles:
            mf = bdir / b / "manifest.json"
            if not mf.is_file():
                bad.append(f"{b}: no manifest")
                continue
            m = json.loads(mf.read_text())
            for fe in m.get("files", []):
                p = Path(m["weights_dir"]) / fe["path"]
                if not p.is_file() or p.stat().st_size != fe["size"]:
                    bad.append(f"{b}: {fe['path']}")
        return ("fail", "; ".join(bad[:8])) if bad else ("ok", f"{len(bundles)} bundles: " + ", ".join(bundles))

    if mode == "full":
        with cf.ThreadPoolExecutor(2) as ex:          # two at a time: each loads a model on the CPU
            for b, (st, d) in zip(bundles, ex.map(selftest, bundles)):
                results.append({"section": "data", "name": f"selftest {b}", "status": st, "detail": d, "ms": 0})

    @check("data", "Replay recording")
    def _():
        rd = Path(os.environ.get("IWSIM_REPLAY_DIR", IWSIM / "replay"))
        tl = json.loads((rd / "timeline.json").read_text())
        page = rd / "speech-replay.html"
        audio = [p for p in (rd / "audio").glob("*") if p.is_file()]
        if not page.is_file():
            return "fail", f"{page} missing"
        return "ok", f"{len(tl.get('turns', tl.get('events', [])))} turns · {len(audio)} audio files · {rd}"

    @check("data", "embedding model (memory)")
    def _():
        c = Path(os.environ.get("FASTEMBED_CACHE_PATH", "/opt/fastembed_cache"))
        onnx = list(c.rglob("*.onnx"))
        return ("ok", f"{onnx[0].relative_to(c)}") if onnx else ("fail", f"no ONNX model under {c}")

    @check("data", "data volume writable")
    def _():
        d = APP / "data"
        d.mkdir(parents=True, exist_ok=True)
        t = d / ".write-test"
        t.write_text("x")
        t.unlink()
        persistent = os.path.ismount(d)
        return ("ok" if persistent else "warn"), f"{d}" + (" (volume)" if persistent else " — not a volume: chats and memories are lost with the container (-v iwsim-data:/app/data)")

    # ------------------------------------------------------------------ services (outside the container)
    def get(url: str, timeout: float = 4) -> tuple[int, str]:
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.status, r.read(200_000).decode(errors="replace")
        except urllib.error.HTTPError as e:
            return e.code, ""
        except (urllib.error.URLError, OSError) as e:      # unreachable: the service runs outside, so only a warning
            return 0, str(getattr(e, "reason", e))

    llm = cfg.get("llm", {}).get("base_url", "")
    backend = os.environ.get("IWSIM_SWITCH_BACKEND", "local")
    swap = os.environ.get("IWSIM_SWAP_URL", "").rstrip("/")

    @check("services", "model switch backend")
    def _():
        if backend != "llama-swap":
            return "ok", f"{backend}" + (" (one LLM, no video)" if backend == "fixed" else "")
        code, body = get(swap + "/v1/models")
        if code != 200:
            return "warn", f"llama-swap at {swap}: {'HTTP %s' % code if code else 'unreachable (' + body + ')'} — start it on the host (start-models.ps1)"
        ids = [m.get("id") for m in json.loads(body).get("data", [])]
        _, run = get(swap + "/running")
        running = [f"{m.get('model')} ({m.get('state')})" for m in json.loads(run or "{}").get("running", [])]
        want = [os.environ.get("IWSIM_QWEN_ID", "qwen3.8-flash-next"), os.environ.get("IWSIM_H3_ID", "minimax-h3")]
        miss = [w for w in want if w not in ids]
        return ("warn" if miss else "ok"), (f"llama-swap {swap}: models {', '.join(ids)}" + (f" · missing {', '.join(miss)}" if miss else "")
                                            + f" · running: {', '.join(running) or 'none (loads on first use)'}")

    @check("services", "LLM endpoint")
    def _():
        if backend == "llama-swap":
            return "ok", f"{llm} via llama-swap — not probed (a request would load the model)"
        code, body = get(llm.rstrip("/") + "/models")
        if code != 200:
            return "warn", f"{llm}: {'HTTP %s' % code if code else 'unreachable (' + body + ')'} — chat needs an LLM (IWSIM_LLM_URL)"
        ids = [m.get("id") for m in json.loads(body).get("data", [])]
        return "ok", f"{llm}: {', '.join(ids)}"


# ---------------------------------------------------------------------------------------------------- report
def report(path: Path, mode: str, t0: float) -> int:
    worst = "fail" if any(r["status"] == "fail" for r in results) else "warn" if any(r["status"] == "warn" for r in results) else "ok"
    doc = {"status": worst, "mode": mode, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.perf_counter() - t0, 1),
           "host": platform.node(), "checks": results}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False))
    mark = {"ok": "  ok ", "warn": " WARN", "fail": " FAIL"}
    print(f"Intelligent Wakeup Simulator · boot checks ({mode}) · {doc['seconds']} s")
    sec = None
    for r in results:
        if r["section"] != sec:
            sec = r["section"]
            print(f"\n[{sec}]")
        print(f"{mark[r['status']]}  {r['name']:<38} {r['detail']}")
    print(f"\nresult: {worst.upper()} · report {path}")
    rows = "".join(f"<tr class='{r['status']}'><td>{html.escape(r['section'])}</td><td>{html.escape(r['name'])}</td>"
                   f"<td><b>{r['status']}</b></td><td>{html.escape(str(r['detail']))}</td></tr>" for r in results)
    path.with_suffix(".html").write_text(f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Intelligent Wakeup Sim checks</title><style>
:root{{--bg:#fff;--ink:#1d1d1f;--line:#e5e5ea;--ok:#1f8a4c;--warn:#b26a00;--fail:#c62828}}
@media (prefers-color-scheme:dark){{:root{{--bg:#111214;--ink:#ececf1;--line:#2c2d31;--ok:#5bd08b;--warn:#f0b14a;--fail:#ff6b6b}}}}
body{{background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,sans-serif;margin:24px 16px}} table{{border-collapse:collapse;width:100%}}
td{{border-bottom:1px solid var(--line);padding:7px 8px;vertical-align:top}} td:nth-child(4){{word-break:break-word}}
tr.ok b{{color:var(--ok)}} tr.warn b{{color:var(--warn)}} tr.fail b{{color:var(--fail)}}</style>
<h1>Intelligent Wakeup Simulator · boot checks</h1><p><b>{worst.upper()}</b> · {mode} · {doc['at']} · {doc['seconds']} s</p>
<table>{rows}</table>""")
    return 1 if worst == "fail" else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-manifest", action="store_true")
    ap.add_argument("--mode", choices=("quick", "full"), default="quick")
    ap.add_argument("--config", default=os.environ.get("IWSIM_CONFIG", "/tmp/iwsim-config.toml"))
    ap.add_argument("--report", default=os.environ.get("IWSIM_CHECK_REPORT", str(APP / "data/checks/boot-check.json")))
    a = ap.parse_args()
    if a.make_manifest:
        return make_manifest()
    t0 = time.perf_counter()
    cfg = tomllib.loads(Path(a.config).read_text()) if Path(a.config).is_file() else {}
    run_checks(a.mode, cfg)
    return report(Path(a.report), a.mode, t0)


if __name__ == "__main__":
    sys.exit(main())
