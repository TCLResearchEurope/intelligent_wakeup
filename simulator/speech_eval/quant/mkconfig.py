"""Write a copy of the runtime config.toml with a few keys overridden (for quant/device variants).

  python3 speech_eval/quant/mkconfig.py OUT.toml voxtral.model=/srv/.../Q6_K.gguf voxtral.hsa_cu_mask=0:36-39
Keys are section.key; values are written as TOML strings unless they parse as int/float/bool.
The base is $IWSIM_SIM/config.toml (the live box's settings).
"""
import os
import re
import sys
from pathlib import Path

SIM = Path(os.environ.get("IWSIM_SIM", Path(__file__).resolve().parents[2]))


def lit(v: str) -> str:
    if v in ("true", "false") or re.fullmatch(r"-?\d+(\.\d+)?", v):
        return v
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def main() -> None:
    out, kvs = sys.argv[1], sys.argv[2:]
    lines = (SIM / "config.toml").read_text().splitlines()
    for kv in kvs:
        key, val = kv.split("=", 1)
        sec, k = key.split(".", 1)
        line = f"{k} = {lit(val)}"
        try:
            i = next(n for n, s in enumerate(lines) if s.strip().split("#")[0].strip() == f"[{sec}]")
        except StopIteration:
            lines += ["", f"[{sec}]", line]
            continue
        j = i + 1
        while j < len(lines) and not lines[j].lstrip().startswith("["):
            if re.match(rf"\s*{re.escape(k)}\s*=", lines[j]):
                lines[j] = line
                break
            j += 1
        else:
            lines.insert(i + 1, line)
            continue
        if lines[j] != line:
            lines.insert(i + 1, line)
    Path(out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
