#!/usr/bin/env python3
"""
This code was developed by TCL Research Europe.

Intelligent Wakeup Simulator container: boot checks (integrity, dependencies, data, services).

  iwsim_check.py --make-manifest          # at image build: hash every shipped file into
                                          # MANIFEST.json
  iwsim_check.py [--mode quick|full]      # at boot (entrypoint) or by hand: `docker run ... check`

Sections
  integrity     every file in the manifest exists with its size; sha256 for code always, for
                weights in full mode
  dependencies  Python version, every pinned package, native libs, CPU features, RAM, disk
  data          speech bundles: Parakeet v3 EN ASR + Kokoro EN TTS (manifest + weights; full mode
                runs each bundle's own selftest), embedding model cache, writable data volume
  services      LLM endpoint -- reachable or not; never fatal: it runs outside

Each check is ok / warn / fail. Exit code 1 if anything failed. Report: JSON + HTML next to it.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import html
import json
import importlib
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
TREES = [
    APP / "voice_runtime",
    APP / "deliverables" / "speech-models",
    APP / "docker",
    Path("/srv/llm/speech-bundles"),
    Path(os.environ.get("FASTEMBED_CACHE_PATH", "/opt/fastembed_cache")),
]
SKIP_PARTS = {"__pycache__", ".locks"}
SMALL = 4 << 20  # quick mode still hashes files up to 4 MiB (code, configs, tokens)

results: list[dict] = []


def check(section: str, name: str):
    """Make a decorator that runs a check function at once and records its result.

    The decorated function must return (status, detail) with status "ok", "warn" or "fail"; an
    exception counts as "fail" with the exception as detail.

    Args:
        section: Report section (integrity, dependencies, data, services).
        name: Check name shown in the report.

    Returns:
        The decorator; it appends the result to `results` and returns the function unchanged.
    """

    def deco(fn):
        t0 = time.perf_counter()
        try:
            status, detail = fn()
        except Exception as e:  # a crashing check is a failed check, with the reason
            status, detail = "fail", f"{type(e).__name__}: {e}"
        results.append(
            {
                "section": section,
                "name": name,
                "status": status,
                "detail": detail,
                "ms": round((time.perf_counter() - t0) * 1000),
            }
        )
        return fn

    return deco


def sha256(p: Path) -> str:
    """Compute a file's SHA-256 in 4 MiB blocks.

    Args:
        p: File to hash.

    Returns:
        The hex digest.
    """
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def shipped_files() -> list[Path]:
    """List every file the image ships under TREES (no symlinks, __pycache__ or .locks).

    Returns:
        The file paths, sorted within each tree.
    """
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
    """Hash every shipped file and write MANIFEST.json with sizes, digests and image info.

    Returns:
        Exit code 0.
    """
    files = shipped_files()
    with cf.ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        digests = list(ex.map(sha256, files))
    info = {
        "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(),
        "git_commit": os.environ.get("IWSIM_GIT_COMMIT", ""),
        "base_image": os.environ.get("IWSIM_BASE_IMAGE", ""),
        "version": os.environ.get("IWSIM_VERSION", ""),
    }
    man = {
        "image": info,
        "files": {str(p): [p.stat().st_size, d] for p, d in zip(files, digests)},
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(man, indent=0))
    total = sum(v[0] for v in man["files"].values())
    print(f"manifest: {len(files)} files, {total / 2**30:.2f} GiB -> {MANIFEST}")
    return 0


# ------------------------------------------------------------------------------------------ checks
def run_checks(mode: str, cfg: dict) -> None:
    """Run all boot checks, appending each result to `results`.

    Args:
        mode: "quick" (hash only small files) or "full" (hash everything, run bundle selftests).
        cfg: Parsed simulator TOML config (ptt bundles, MCP servers, LLM URL).
    """
    man = json.loads(MANIFEST.read_text()) if MANIFEST.is_file() else None

    @check("integrity", "manifest")
    def _():
        if not man:
            return (
                "fail",
                f"{MANIFEST} missing: the image was not built by docker/build.sh",
            )
        i = man["image"]
        return (
            "ok",
            f"{len(man['files'])} files · built {i['built']} · "
            f"commit {i['git_commit'][:10] or '?'} · {i['version']}",
        )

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
            bad = [
                str(q)
                for (q, d), got in zip(to_hash, ex.map(lambda t: sha256(t[0]), to_hash))
                if got != d
            ]
        problems = missing + size_bad + bad
        if problems:
            return "fail", (
                f"{len(missing)} missing, {len(size_bad)} wrong size, {len(bad)} changed: "
                + ", ".join(problems[:8])
                + (" …" if len(problems) > 8 else "")
            )
        hashed = sum(q.stat().st_size for q, _ in to_hash)
        return (
            "ok",
            f"{len(items)} present with the right size; "
            f"sha256 verified for {len(to_hash)} ({hashed / 2**20:.0f} MiB)",
        )

    # ------------------------------------------------------------------ dependencies
    @check("dependencies", "python")
    def _():
        want = (man or {}).get("image", {}).get("python")
        got = platform.python_version()
        return (
            "ok" if not want or want == got else "fail"
        ), f"{sys.executable} {got}" + (
            f" (built with {want})" if want and want != got else ""
        )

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
        return (
            ("fail", "; ".join(bad[:10]))
            if bad
            else ("ok", f"{len(reqs)} packages at the pinned versions")
        )

    @check("dependencies", "main environment (imports)")
    def _():
        mods = {
            name: importlib.import_module(name)
            for name in (
                "aiohttp",
                "fastembed",
                "httpx",
                "kokoro_onnx",
                "mem0",
                "numpy",
                "onnxruntime",
                "qdrant_client",
                "sherpa_onnx",
            )
        }
        ort = mods["onnxruntime"]
        prov = ort.get_available_providers()
        return (
            "ok",
            f"sherpa-onnx {mods['sherpa_onnx'].__version__} · "
            f"onnxruntime {ort.__version__} ({', '.join(prov)}) · "
            f"numpy {mods['numpy'].__version__}",
        )

    @check("dependencies", "MCP time server")
    def _():
        servers = cfg.get("mcp_servers", [])
        missing = [s["command"] for s in servers if not shutil.which(s["command"])]
        return (
            ("fail", "not found: " + ", ".join(missing))
            if missing
            else ("ok", ", ".join(s["name"] for s in servers) or "none configured")
        )

    @check("dependencies", "CPU")
    def _():
        flags = set()
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("flags"):
                        flags = set(line.split(":", 1)[1].split())
                        break
        except OSError:
            pass
        model = next(
            (
                l.split(":", 1)[1].strip()
                for l in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
                if l.startswith("model name")
            ),
            "?",
        )
        n = os.cpu_count() or 0
        extra = [
            f
            for f in ("avx512f", "avx512_vnni", "avx_vnni", "avx512_bf16")
            if f in flags
        ]
        detail = (
            f"{model} · {n} logical CPUs · avx2 {'yes' if 'avx2' in flags else 'NO'} · "
            f"{' '.join(extra) or 'no AVX-512/VNNI'}"
        )
        if "avx2" not in flags:
            return "fail", detail + " — the int8 speech models need AVX2"
        return ("warn" if n < 8 else "ok"), detail + (
            " — fewer than 8 CPUs: give Docker more (WSL: .wslconfig processors=)"
            if n < 8
            else ""
        )

    @check("dependencies", "memory")
    def _():
        mi = {
            l.split(":")[0]: int(l.split()[1])
            for l in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines()
            if l.split(":")[0] in ("MemTotal", "MemAvailable")
        }
        tot, av = mi["MemTotal"] / 2**20, mi["MemAvailable"] / 2**20
        d = f"{tot:.1f} GiB total, {av:.1f} GiB available"
        if av < 3:
            return (
                "fail",
                d + " — push-to-talk needs about 1.5–2.5 GiB "
                "(raise the Docker/WSL memory limit)",
            )
        return ("warn" if av < 6 else "ok"), d + (
            " — tight; WSL: .wslconfig memory=" if av < 6 else ""
        )

    @check("dependencies", "disk (data volume)")
    def _():
        d = APP / "data"
        free = shutil.disk_usage(d if d.exists() else APP).free / 2**30
        return ("warn" if free < 2 else "ok"), f"{free:.1f} GiB free under {d}"

    # ------------------------------------------------------------------ data
    ptt = cfg.get("ptt", {})
    bdir = Path(ptt.get("bundles_dir", "deliverables/speech-models"))
    bdir = bdir if bdir.is_absolute() else APP / bdir
    bundles = [b for b in (ptt.get("asr", ""), ptt.get("tts", "")) if b]

    def selftest(name: str) -> tuple[str, str]:
        m = json.loads((bdir / name / "manifest.json").read_text())
        st = m.get("selftest") or {}
        wd = m["weights_dir"]
        inp = st.get("input", "")
        inp = os.path.join(wd, inp[1:]) if inp.startswith("@") else inp
        py = m["runtime"].get("python_bin") or sys.executable
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HOME": tmp,
            }
            args = [py, str(bdir / name / "run.py"), "--json"]
            args += [inp] if m["task"] == "asr" else ["-o", f"{tmp}/out.wav", inp]
            t0 = time.perf_counter()
            r = subprocess.run(
                args, capture_output=True, text=True, timeout=300, env=env, check=False
            )
            dt = time.perf_counter() - t0
            if r.returncode:
                return (
                    "fail",
                    f"{name}: exit {r.returncode}: "
                    f"{(r.stderr.strip().splitlines() or [''])[-1][:200]}",
                )
            if m["task"] == "asr":
                text = ""
                for line in r.stdout.splitlines():
                    try:
                        text = json.loads(line).get("text", text)
                    except ValueError:
                        pass
                exp = st.get("expect_contains", "")
                ok = exp.lower() in text.lower() if exp else bool(text)
                return (
                    "ok" if ok else "fail"
                ), f"{name}: “{text[:60]}” in {dt:.1f} s" + (
                    "" if ok else f" (expected “{exp}”)"
                )
            size = (
                os.path.getsize(f"{tmp}/out.wav")
                if os.path.exists(f"{tmp}/out.wav")
                else 0
            )
            return (
                "ok" if size > 10_000 else "fail"
            ), f"{name}: {size / 1024:.0f} KiB of audio in {dt:.1f} s"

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
        return (
            ("fail", "; ".join(bad[:8]))
            if bad
            else ("ok", f"{len(bundles)} bundles: " + ", ".join(bundles))
        )

    if mode == "full":
        with cf.ThreadPoolExecutor(
            2
        ) as ex:  # two at a time: each loads a model on the CPU
            for b, (st, d) in zip(bundles, ex.map(selftest, bundles)):
                results.append(
                    {
                        "section": "data",
                        "name": f"selftest {b}",
                        "status": st,
                        "detail": d,
                        "ms": 0,
                    }
                )

    @check("data", "embedding model (memory)")
    def _():
        c = Path(os.environ.get("FASTEMBED_CACHE_PATH", "/opt/fastembed_cache"))
        onnx = list(c.rglob("*.onnx"))
        return (
            ("ok", f"{onnx[0].relative_to(c)}")
            if onnx
            else ("fail", f"no ONNX model under {c}")
        )

    @check("data", "data volume writable")
    def _():
        d = APP / "data"
        d.mkdir(parents=True, exist_ok=True)
        t = d / ".write-test"
        t.write_text("x")
        t.unlink()
        persistent = os.path.ismount(d)
        return ("ok" if persistent else "warn"), f"{d}" + (
            " (volume)"
            if persistent
            else " — not a volume: chats and memories are lost with the container "
            "(-v iwsim-data:/app/data)"
        )

    # ------------------------------------------------------------- services (outside the container)
    def get(url: str, timeout: float = 4) -> tuple[int, str]:
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.status, r.read(200_000).decode(errors="replace")
        except urllib.error.HTTPError as e:
            return e.code, ""
        except (
            urllib.error.URLError,
            OSError,
        ) as e:  # unreachable: the service runs outside, so only a warning
            return 0, str(getattr(e, "reason", e))

    llm = cfg.get("llm", {}).get("base_url", "")

    @check("services", "LLM endpoint")
    def _():
        code, body = get(llm.rstrip("/") + "/models")
        if code != 200:
            return (
                "warn",
                f"{llm}: {f'HTTP {code}' if code else 'unreachable (' + body + ')'} "
                "— chat needs an LLM (IWSIM_LLM_URL)",
            )
        ids = [m.get("id") for m in json.loads(body).get("data", [])]
        return "ok", f"{llm}: {', '.join(ids)}"


# ------------------------------------------------------------------------------------------ report
def report(path: Path, mode: str, t0: float) -> int:
    """Print the check results and write them as JSON to path and as HTML next to it.

    Args:
        path: JSON report path; the HTML report gets the same name with .html.
        mode: Check mode, shown in the report.
        t0: perf_counter() value at the start of the checks, for the duration.

    Returns:
        Exit code: 1 if any check failed, 0 otherwise (warnings included).
    """
    worst = (
        "fail"
        if any(r["status"] == "fail" for r in results)
        else "warn"
        if any(r["status"] == "warn" for r in results)
        else "ok"
    )
    doc = {
        "status": worst,
        "mode": mode,
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": round(time.perf_counter() - t0, 1),
        "host": platform.node(),
        "checks": results,
    }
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
    rows = "".join(
        f"<tr class='{r['status']}'><td>{html.escape(r['section'])}</td>"
        f"<td>{html.escape(r['name'])}</td>"
        f"<td><b>{r['status']}</b></td><td>{html.escape(str(r['detail']))}</td></tr>"
        for r in results
    )
    path.with_suffix(".html").write_text(
        '<!doctype html><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        "<title>Intelligent Wakeup Sim checks</title><style>\n"
        ":root{--bg:#fff;--ink:#1d1d1f;--line:#e5e5ea;--ok:#1f8a4c;--warn:#b26a00;--fail:#c62828}\n"
        "@media (prefers-color-scheme:dark){:root{--bg:#111214;--ink:#ececf1;--line:#2c2d31;"
        "--ok:#5bd08b;--warn:#f0b14a;--fail:#ff6b6b}}\n"
        "body{background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,sans-serif;"
        "margin:24px 16px} table{border-collapse:collapse;width:100%}\n"
        "td{border-bottom:1px solid var(--line);padding:7px 8px;vertical-align:top} "
        "td:nth-child(4){word-break:break-word}\n"
        "tr.ok b{color:var(--ok)} tr.warn b{color:var(--warn)} "
        "tr.fail b{color:var(--fail)}</style>\n"
        "<h1>Intelligent Wakeup Simulator · boot checks</h1>"
        f"<p><b>{worst.upper()}</b> · {mode} · {doc['at']} · {doc['seconds']} s</p>\n"
        f"<table>{rows}</table>"
    )
    return 1 if worst == "fail" else 0


def main() -> int:
    """Parse the command line and build the manifest or run the checks.

    Returns:
        Exit code: 0 if all checks passed (or the manifest was written), 1 if any check failed.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-manifest", action="store_true")
    ap.add_argument("--mode", choices=("quick", "full"), default="quick")
    ap.add_argument(
        "--config", default=os.environ.get("IWSIM_CONFIG", "/tmp/iwsim-config.toml")
    )
    ap.add_argument(
        "--report",
        default=os.environ.get(
            "IWSIM_CHECK_REPORT", str(APP / "data/checks/boot-check.json")
        ),
    )
    a = ap.parse_args()
    if a.make_manifest:
        return make_manifest()
    t0 = time.perf_counter()
    cfg = (
        tomllib.loads(Path(a.config).read_text(encoding="utf-8"))
        if Path(a.config).is_file()
        else {}
    )
    run_checks(a.mode, cfg)
    return report(Path(a.report), a.mode, t0)


if __name__ == "__main__":
    sys.exit(main())
