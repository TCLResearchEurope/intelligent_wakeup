"""Phase-2 TTS runner: tts_bench (aibox-speech-bench) + extra languages/engines, no edits to the bench repo.

Run from the bench repo venv (it has sherpa-onnx, kokoro-onnx, asr_bench):
    cd /home/tcl/projects/aibox-speech-bench && PYTHONPATH=.:/home/tcl/projects/intelligent_wakeup-sim/speech_eval/tts \
      .venv/bin/python -m ttsrun CAND LANG TEXTSET [--threads 4] [--condition idle] [--tag x]

CAND is a key of cands.CANDS (engine/model/voice per language). Adds over tts_bench:
  * kokoro-onnx in any espeak language (fr -> fr-fr, ff_siwis), sherpa Supertonic language tag
    (GenerationConfig.extra = {"lang": xx}), sherpa Pocket TTS (reference voice wav);
  * DE/FR round-trip ASR (Parakeet-TDT 0.6B v3 int8) and a multilingual scorer (rescore.py) that is run on
    the result (tts_bench itself scores with the English normaliser for non-zh).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from tts_bench import engines as E
from tts_bench import runner as R

from cands import CANDS, RT_ASR

HERE = os.path.dirname(os.path.abspath(__file__))

R.RT_ASR.update({k: (v, "nemo_transducer" if "parakeet" in v else "paraformer") for k, v in RT_ASR.items()})


import engines2  # noqa: E402,F401  (registers extra engines)

R.ENGINES.update(E.ENGINES)


def textset(name: str) -> str:
    for d in ("/srv/llm/benchmarks/speech/tts", f"{HERE}/texts", f"{HERE}/texts/tn"):
        p = os.path.join(d, name + ".jsonl")
        if os.path.exists(p):
            return p
    if os.path.exists(name):
        return name
    raise SystemExit(f"no text set {name}")


def rt_only(run: str, texts: str, lang: str) -> None:
    """Round trip (+ DE/FR rescore) for a run made outside this venv (extrun.py)."""
    from pathlib import Path
    out = Path(run)
    items = R.load_texts(textset(texts))
    rows = [json.loads(x) for x in open(out / "items.jsonl")]
    by_id = {r["id"]: r for r in rows}
    items = [it for it in items if it["id"] in by_id]
    rows = [by_id[it["id"]] for it in items]
    import soundfile as sf
    sr = sf.info(str(out / "wav" / f"{rows[0]['id']}.wav")).samplerate
    rt = R.roundtrip(out, items, rows, sr, lang, RT_ASR.get(lang, ""))
    with open(out / "items.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    s = json.load(open(out / "summary.json"))
    s["roundtrip"] = rt
    json.dump(s, open(out / "summary.json", "w"), indent=1, ensure_ascii=False)
    if lang in ("de", "fr"):
        import subprocess
        subprocess.run(["/srv/llm/envs/tts-tn/bin/python", "-I", os.path.join(HERE, "rescore.py"), str(out),
                        textset(texts), lang], check=False)
    print(json.dumps(rt, ensure_ascii=False)[:300])


def main() -> None:
    if sys.argv[1:2] == ["--rt-only"]:
        return rt_only(*sys.argv[2:5])
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("lang")
    ap.add_argument("texts", nargs="+")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--condition", default="idle")
    ap.add_argument("--tag", default="")
    ap.add_argument("--modes", default="full,chunked,native")
    ap.add_argument("--rt-asr", default="")
    a = ap.parse_args()
    c = CANDS[a.cand]
    if a.lang not in c["voices"]:
        raise SystemExit(f"{a.cand} has no {a.lang}")
    model, voice = c["model"], c["voices"][a.lang]
    if isinstance(voice, dict):           # per-language model dir
        model, voice = voice["model"], voice.get("voice", "")
    for t in a.texts:
        out = R.run(c["engine"], textset(t), model, voice, a.threads, a.lang, "cpu", c.get("kind", ""),
                    a.tag or a.cand, a.condition, a.rt_asr or RT_ASR.get(a.lang, ""), tuple(a.modes.split(",")))
        s = json.load(open(out / "summary.json"))
        s["cand"], s["threads"] = a.cand, a.threads
        json.dump(s, open(out / "summary.json", "w"), indent=1, ensure_ascii=False)
        if a.lang in ("de", "fr") and "full" in a.modes:
            import subprocess
            subprocess.run(["/srv/llm/envs/tts-tn/bin/python", "-I", os.path.join(HERE, "rescore.py"), str(out),
                            textset(t), a.lang], check=False)
        print("RUN_DIR", out, flush=True)


if __name__ == "__main__":
    main()
