# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Build the TTS evaluation text sets (JSONL) from Seed-TTS-eval + our hand-written text banks.

    uv run speech_eval/data/tts_sets.py

Output: $SPEECH_DATA/tts/<set>.jsonl and a copy in speech_eval/data/manifests/tts/ (small).
One item per line:
    {"id", "set", "lang", "category", "text",            # text to synthesize (written form)
     "spoken",                                            # expected verbalization (for round-trip WER/CER);
                                                          #   Seed-TTS sets: = text (their protocol)
     "prompt_audio", "prompt_text",                       # zero-shot voice-cloning prompt (Seed-TTS only)
     "ref_audio"}                                         # ground-truth recording if any (Seed-TTS zh/en wavs)
Sets:
  seedtts-en (1088), seedtts-zh (2020), seedtts-zh-hard (400)   Seed-TTS-eval, verbatim
  tts-assistant-{en,zh}   short assistant replies + question/emphasis/list prosody  (ours)
  tts-tn-{en,zh}          text-normalization hard cases with expected spoken form    (ours)
  tts-long-{en,zh}        long paragraphs for streaming TTS / TTFA / chunking        (ours)
  tts-smoke-{en,zh}       fixed quick subset: 20 Seed-TTS + all assistant + 20 TN + 2 long
  tts-soak-{en,zh}        150 EN / 60+ ZH sentences for TTS soak loops (assistant + TN + Seed-TTS)
  tts-assistant-{de,fr}   100 short assistant replies (team-written, phase 2)
  tts-tn-{de,fr}          42 normalisation cases (numbers, dates, times, currency, units, abbreviations ...)
  tts-smoke-{de,fr}       30 assistant + 20 TN (sha1 order)
"""
import csv
import hashlib
import json
import os
import tarfile
from pathlib import Path

ROOT = Path(os.environ.get("SPEECH_DATA", "/srv/llm/benchmarks/speech"))
HERE = Path(__file__).resolve().parent
OUT, REPO_OUT = ROOT / "tts", HERE / "manifests" / "tts"
SEED_TAR = ROOT / "raw" / "seedtts" / "seedtts_testset.tar"
SEED_DIR = ROOT / "tts" / "seedtts_testset"


def h(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def write(name: str, items: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True); REPO_OUT.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps({**it, "set": name}, ensure_ascii=False) + "\n" for it in items)
    (OUT / f"{name}.jsonl").write_text(text)
    (REPO_OUT / f"{name}.jsonl").write_text(text)
    chars = sum(len(it["text"]) for it in items)
    print(f"  {name}: {len(items)} items, {chars} chars")


def seedtts() -> dict[str, list[dict]]:
    if not SEED_DIR.exists():
        with tarfile.open(SEED_TAR) as t:
            t.extractall(ROOT / "tts", filter="data")
    sets = {}
    for lang, lst, name in (("en", "en/meta.lst", "seedtts-en"), ("zh", "zh/meta.lst", "seedtts-zh"),
                            ("zh", "zh/hardcase.lst", "seedtts-zh-hard")):
        items = []
        for line in open(SEED_DIR / lst, encoding="utf-8"):
            f = line.rstrip("\n").split("|")
            if len(f) < 4:
                continue
            uid, ptext, pwav, text = f[:4]
            ref = SEED_DIR / lang / "wavs" / f"{uid}.wav"
            items.append({"id": uid, "lang": lang, "category": "hardcase" if "hard" in name else "seedtts",
                          "text": text, "spoken": text, "prompt_audio": str(SEED_DIR / lang / pwav),
                          "prompt_text": ptext, "ref_audio": str(ref) if ref.exists() else None})
        sets[name] = items
        write(name, items)
    return sets


def tsv(path: Path, lang: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return [{"id": r["id"], "lang": lang, "category": r["category"], "text": r["written"],
                 "spoken": r["spoken"], "prompt_audio": None, "prompt_text": None, "ref_audio": None}
                for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)]


def main() -> None:
    seed = seedtts()
    for lang in ("en", "zh"):
        items = tsv(HERE / "text" / f"tts_{lang}.tsv", lang)
        assistant = [i for i in items if not i["category"].startswith(("tn_", "mixed_"))]
        tn = [i for i in items if i["category"].startswith(("tn_", "mixed_"))]
        longf = [{**json.loads(l), "lang": lang, "prompt_audio": None, "prompt_text": None, "ref_audio": None}
                 for l in open(HERE / "text" / f"longform_{lang}.jsonl", encoding="utf-8")]
        for it in longf:
            it["spoken"] = it["text"]
        write(f"tts-assistant-{lang}", assistant)
        write(f"tts-tn-{lang}", tn)
        write(f"tts-long-{lang}", longf)
        s = sorted(seed[f"seedtts-{lang}"], key=lambda i: h("smoke" + i["id"]))[:20]
        t = sorted(tn, key=lambda i: h("smoke" + i["id"]))[:20]
        write(f"tts-smoke-{lang}", s + assistant + t + longf[:2])
        # soak prompt list for devops: EN 150 / ZH 60 sentences, fixed order (sha1)
        n_seed = (150 if lang == "en" else 60) - len(assistant) - len(tn)
        extra = sorted(seed[f"seedtts-{lang}"], key=lambda i: h("soak" + i["id"]))[:max(0, n_seed)]
        write(f"tts-soak-{lang}", assistant + tn + extra if lang == "en" else (assistant + tn)[:60 - len(extra)] + extra)

    # phase 2: DE / FR (team-written text banks, no Seed-TTS / long-form equivalents)
    for lang in ("de", "fr"):
        items = tsv(HERE / "text" / f"tts_{lang}.tsv", lang)
        for it in items:
            it["written_by"] = "team"
        assistant = [i for i in items if not i["category"].startswith(("tn_", "mixed_"))]
        tn = [i for i in items if i["category"].startswith(("tn_", "mixed_"))]
        write(f"tts-assistant-{lang}", assistant)
        write(f"tts-tn-{lang}", tn)
        a = sorted(assistant, key=lambda i: h("smoke" + i["id"]))[:30]
        t = sorted(tn, key=lambda i: h("smoke" + i["id"]))[:20]
        write(f"tts-smoke-{lang}", a + t)


if __name__ == "__main__":
    main()
