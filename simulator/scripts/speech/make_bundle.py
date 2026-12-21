#!/usr/bin/env python3
"""
This code was developed by TCL Research Europe.

Assemble / verify a speech-model bundle (owner: devops). Stdlib only.

A bundle = repo dir `deliverables/speech-models/<name>/` (manifest.json, run.py, README.md) +
weights dir `/srv/llm/speech-bundles/<name>/` (manifest `weights_dir`). The manifest's
`build.sources` list says where each weight file comes from:

    "build": {"sources": [
        {"src": "/srv/llm/models/asr/.../encoder.int8.onnx", "dst": "encoder.int8.onnx"},
        {"src": "/srv/llm/models/asr/silero_vad.onnx", "dst": "silero_vad.onnx"}]}

    # copy, hash, write manifest.files
    scripts/speech/make_bundle.py deliverables/speech-models/<name>
    # hardlink instead of copy
    scripts/speech/make_bundle.py --link deliverables/speech-models/<name>
    # re-hash weights vs manifest
    scripts/speech/make_bundle.py --verify deliverables/speech-models/<name>
    # every bundle
    scripts/speech/make_bundle.py --verify-all

Assembly also: writes run.py (shim to _runtime/speechbundle.py) if missing, copies manifest.json
and the licence text (`licence.text_file`, if given) into the weights dir so the weights dir is
self-describing, and refuses to overwrite an existing weight file with different content unless
--force.
Exit code != 0 on any missing file / checksum mismatch.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DELIV = os.path.join(REPO, "deliverables", "speech-models")
RUN_PY = '''#!/usr/bin/env python3
"""
This code was developed by TCL Research Europe.

Run this bundle: see README.md here and ../README.md. `run.py --help`."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "_runtime"))
from speechbundle import main  # noqa: E402

sys.exit(main(HERE))
'''


def sha256(path: str) -> str:
    """Compute a file's SHA-256 in 4 MiB blocks.

    Args:
        path: File to hash.

    Returns:
        The hex digest.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load(bdir: str) -> tuple[str, dict]:
    """Load a bundle's manifest.json.

    Args:
        bdir: Bundle directory.

    Returns:
        (path of manifest.json, parsed manifest).
    """
    mp = os.path.join(bdir, "manifest.json")
    with open(mp, encoding="utf-8") as f:
        return mp, json.load(f)


def assemble(bdir: str, link: bool, force: bool) -> int:
    """Copy or hardlink the build sources into the weights dir and update the manifest.

    Also hashes the weight files into manifest "files", copies the manifest and licence text into
    the weights dir, writes run.py if missing and regenerates README.md.

    Args:
        bdir: Bundle directory (deliverables/speech-models/<name>).
        link: Hardlink the weight files instead of copying (falls back to copying).
        force: Replace existing weight files whose content differs.

    Returns:
        Exit code: 0 on success, 1 for a missing source or a refused overwrite, 2 if the bundle
        dir, weights dir and manifest name do not match.
    """
    mp, man = load(bdir)
    wdir = man["weights_dir"]
    if (
        os.path.basename(os.path.normpath(wdir)) != man["name"]
        or os.path.basename(os.path.normpath(bdir)) != man["name"]
    ):
        print(
            f"name mismatch: dir {bdir} / weights_dir {wdir} / name {man['name']}",
            file=sys.stderr,
        )
        return 2
    os.makedirs(wdir, exist_ok=True)
    files = []
    for s in man["build"]["sources"]:
        src, dst = s["src"], os.path.join(wdir, s["dst"])
        srcs = sorted(glob.glob(src)) if any(c in src for c in "*?[") else [src]
        if not srcs or not all(os.path.exists(x) for x in srcs):
            print(f"MISSING source {src}", file=sys.stderr)
            return 1
        for x in srcs:
            d = (
                os.path.join(dst, os.path.basename(x))
                if len(srcs) > 1 or s["dst"].endswith("/")
                else dst
            )
            if os.path.isdir(x):
                if os.path.exists(d) and force:
                    shutil.rmtree(d)
                if not os.path.exists(d):
                    shutil.copytree(
                        x, d, copy_function=os.link if link else shutil.copy2
                    )
                continue
            os.makedirs(os.path.dirname(d), exist_ok=True)
            if os.path.exists(d):
                if os.path.samefile(x, d) or (
                    os.path.getsize(x) == os.path.getsize(d) and sha256(x) == sha256(d)
                ):
                    continue
                if not force:
                    print(
                        f"REFUSE: {d} exists with different content (use --force)",
                        file=sys.stderr,
                    )
                    return 1
                os.unlink(d)
            if link:
                try:
                    os.link(x, d)
                    continue
                except OSError:
                    pass
            shutil.copy2(x, d)
    for root, _dirs, fs in os.walk(wdir):
        for f in sorted(fs):
            p = os.path.join(root, f)
            rel = os.path.relpath(p, wdir)
            if rel in ("manifest.json",) or rel.startswith("LICENSE.bundle"):
                continue
            files.append({"path": rel, "size": os.path.getsize(p), "sha256": sha256(p)})
    files.sort(key=lambda e: e["path"])
    man["files"] = files
    man["size_mib"] = round(sum(f["size"] for f in files) / 2**20, 1)
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, ensure_ascii=False)
        f.write("\n")
    shutil.copy2(mp, os.path.join(wdir, "manifest.json"))
    lt = man.get("licence", {}).get("text_file")
    if lt:
        shutil.copy2(
            lt if os.path.isabs(lt) else os.path.join(wdir, lt),
            os.path.join(wdir, "LICENSE.bundle.txt"),
        )
    rp = os.path.join(bdir, "run.py")
    if not os.path.exists(rp):
        with open(rp, "w", encoding="utf-8") as f:
            f.write(RUN_PY)
    os.chmod(rp, 0o755)
    readme(bdir)
    print(f"bundle {man['name']}: {len(files)} files, {man['size_mib']} MiB -> {wdir}")
    return 0


def readme(bdir: str) -> None:
    """(Re)generate <bundle>/README.md from the manifest.

    Hand-written notes go in manifest "notes".
    """
    _mp, m = load(bdir)
    n, t = m["name"], m["task"]
    lic = m["licence"]
    ex = (
        (
            "$P run.py in.wav                      # -> text\n"
            "$P run.py --long --partials talk.wav  "
            "# dictation, VAD chunks, partial text on stderr\n"
            "$P run.py --json --stdin < wavs.txt   # stay loaded, JSON per file"
        )
        if t == "asr"
        else (
            '$P run.py -o out.wav "Text to speak."\n'
            "$P run.py --json --stdin -o outdir/ < lines.txt   # one wav per line"
        )
    )
    lines = (
        [f"# {n}", ""]
        + (
            [
                f"> **DEPRECATED - do not ship.** {m['licence'].get('runtime_note', '')}",
                "",
            ]
            if m.get("deprecated")
            else []
        )
        + [
            f"{t.upper()} · language **{m['language']}** · {m['model']} · quant **{m['quant']}** · "
            f"{m['runtime']['device'].upper()} · {m.get('size_mib', '?')} MiB on disk",
            "",
            "## Run",
            "",
            "```sh",
            f"cd deliverables/speech-models/{n}; P=../../../.venv/bin/python   "
            "# or any env with the packages below",
            ex,
            "$P run.py --verify                   # sha256 of the weights",
            "```",
            "",
            f"Weights: `{m['weights_dir']}` (override `--weights DIR` or `$SPEECH_BUNDLES_ROOT`). "
            f"Threads: {m.get('recommended_threads')} (`--threads`). "
            f"Input: {m.get('input', '')}. Output: {m.get('output', '')}.",
            "",
            "Runtime: `"
            + m["runtime"]["engine"]
            + "`, Python "
            + m["runtime"].get("python", "")
            + ", "
            + ", ".join(
                f"{k}=={v}" if v[0].isdigit() else f"{k}{v}"
                for k, v in m["runtime"].get("packages", {}).items()
            )
            + ".",
            "",
            "## Licence",
            "",
            f"**{lic['spdx']}**. {lic['attribution']}",
        ]
    )
    if lic.get("runtime_note") and not m.get("deprecated"):
        lines += ["", f"Note: {lic['runtime_note']}"]
    lines += [
        "",
        f"Source: {m.get('source_url', '')}"
        + (f" (upstream {m['upstream_url']})" if m.get("upstream_url") else ""),
    ]
    if m.get("metrics"):
        lines += [
            "",
            "## Measured (this box: Ryzen AI MAX+ 395, CPU)",
            "",
            "| metric | value | condition | raw data |",
            "|---|---|---|---|",
        ]
        for x in m["metrics"]:
            lines.append(
                f"| {x['name']} | {x['value']} {x.get('unit', '')} | "
                f"{x.get('condition', '')} | `{x.get('source', '')}` |"
            )
    if m["runtime"].get("python_bin") or m["runtime"].get("env_note"):
        lines += [
            "",
            f"Python env: `{m['runtime'].get('python_bin', '')}` — "
            f"{m['runtime'].get('env_note', '')}",
        ]
    if m["runtime"].get("ort_note"):
        lines += ["", f"ONNX Runtime: {m['runtime']['ort_note']}"]
    if m.get("notes"):
        lines += ["", "## Notes", ""] + [f"- {x}" for x in m["notes"]]
    lines += [
        "",
        "Offline check: `../offline_check.sh "
        + n
        + "`. Format and tools: `../README.md`.",
        "",
    ]
    with open(os.path.join(bdir, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def verify(bdir: str) -> int:
    """Re-hash a bundle's weight files against its manifest, printing each problem.

    Args:
        bdir: Bundle directory.

    Returns:
        Exit code: 0 if all files match, 1 if any is missing or changed or the manifest lists no
        files.
    """
    _mp, man = load(bdir)
    wdir, bad = man["weights_dir"], 0
    for fe in man.get("files", []):
        p = os.path.join(wdir, fe["path"])
        if not os.path.isfile(p):
            print(f"MISSING {p}")
            bad += 1
        elif os.path.getsize(p) != fe["size"] or sha256(p) != fe["sha256"]:
            print(f"BAD     {p}")
            bad += 1
    if not man.get("files"):
        print(f"{man['name']}: no files in manifest (not assembled)")
        bad += 1
    print(f"{man['name']}: {len(man.get('files', []))} files, {bad} problems")
    return 1 if bad else 0


def main() -> int:
    """Parse the command line and assemble, verify or regenerate the README of each bundle.

    Returns:
        Exit code: 0 if every bundle succeeded, otherwise the bitwise OR of the per-bundle codes.
    """
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("bundles", nargs="*", help="deliverables/speech-models/<name> dirs")
    ap.add_argument(
        "--link", action="store_true", help="hardlink weights instead of copying"
    )
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--verify-all", action="store_true")
    ap.add_argument(
        "--readme",
        action="store_true",
        help="only regenerate README.md from the manifest",
    )
    a = ap.parse_args()
    if a.verify_all:
        a.bundles = sorted(
            d
            for d in glob.glob(os.path.join(DELIV, "*"))
            if os.path.isfile(os.path.join(d, "manifest.json"))
        )
        a.verify = True
    rc = 0
    for b in a.bundles:
        if a.readme:
            readme(b)
            continue
        rc |= verify(b) if a.verify else assemble(b, a.link, a.force)
    return rc


if __name__ == "__main__":
    sys.exit(main())
