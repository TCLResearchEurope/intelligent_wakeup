"""Multilingual round-trip scorer for TTS runs (DE/FR; tts_bench scores non-zh with Whisper's English normaliser).

    /srv/llm/envs/tts-tn/bin/python -I speech_eval/tts/rescore.py RUN_DIR TEXTSET_JSONL LANG

Normalisation (both sides): NFKC, lowercase, digits -> words with num2words (decimal comma/point, %, EUR/$ signs,
degree), apostrophes and hyphens -> space, other punctuation dropped. WER = word edit distance / ref words.
Writes RUN_DIR/rt_ml.json and adds "roundtrip_ml" to RUN_DIR/summary.json.
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata

from num2words import num2words

SYM = {"de": {"%": " prozent ", "€": " euro ", "$": " dollar ", "°": " grad ", "&": " und ", "+": " plus "},
       "fr": {"%": " pour cent ", "€": " euros ", "$": " dollars ", "°": " degrés ", "&": " et ", "+": " plus "},
       "en": {"%": " percent ", "€": " euros ", "$": " dollars ", "°": " degrees ", "&": " and ", "+": " plus "}}


def _num(m: re.Match, lang: str) -> str:
    s = m.group(0)
    try:
        if re.fullmatch(r"\d{1,3}([. ]\d{3})+", s) and lang in ("de", "fr"):     # 74.500 / 74 500 thousands
            return " " + num2words(int(re.sub(r"[. ]", "", s)), lang=lang) + " "
        if re.fullmatch(r"\d+[.,]\d+", s):
            return " " + num2words(float(s.replace(",", ".")), lang=lang) + " "
        return " " + num2words(int(s), lang=lang) + " "
    except Exception:            # noqa: BLE001
        return " " + " ".join(num2words(int(c), lang=lang) for c in s if c.isdigit()) + " "


def norm(text: str, lang: str) -> list[str]:
    t = unicodedata.normalize("NFKC", text).lower()
    for k, v in SYM.get(lang, {}).items():
        t = t.replace(k, v)
    t = re.sub(r"\d{1,3}(?:[. ]\d{3})+(?![\d])|\d+[.,]\d+|\d+", lambda m: _num(m, lang), t)
    t = re.sub(r"[’'`\-‐–—]", " ", t)
    t = re.sub(r"[^\w\s]", " ", t)
    return t.split()


def edits(r: list[str], h: list[str]) -> int:
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)]


def main(run: str, textset: str, lang: str) -> dict:
    refs = {}
    for line in open(textset):
        if line.strip():
            r = json.loads(line)
            refs[r["id"]] = r
    errs = words = cerrs = chars = 0
    cats: dict[str, list[int]] = {}
    per = []
    for line in open(f"{run}/items.jsonl"):
        it = json.loads(line)
        ref = norm(refs[it["id"]].get("spoken") or refs[it["id"]]["text"], lang)
        hyp = norm(it.get("rt_hyp", ""), lang)
        e = edits(ref, hyp)
        errs, words = errs + e, words + len(ref)
        rc, hc = list("".join(ref)), list("".join(hyp))
        cerrs, chars = cerrs + edits(rc, hc), chars + len(rc)
        c = cats.setdefault(it.get("category", ""), [0, 0])
        c[0] += e
        c[1] += len(ref)
        per.append({"id": it["id"], "err": e, "n": len(ref), "ref": " ".join(ref), "hyp": " ".join(hyp)})
    res = {"metric": "WER", "scorer": "rescore.py v1 (+CER without spaces, robust to German compounds; num2words, NFKC, punct/apostrophe/hyphen split)",
           "error_pct": round(100 * errs / max(1, words), 2), "words": words,
           "cer_pct": round(100 * cerrs / max(1, chars), 2),
           "by_category": {k: round(100 * v[0] / max(1, v[1]), 1) for k, v in sorted(cats.items())},
           "bad_items": [p["id"] for p in per if p["n"] and p["err"] / p["n"] >= 0.2]}
    json.dump({"summary": res, "items": per}, open(f"{run}/rt_ml.json", "w"), indent=1, ensure_ascii=False)
    s = json.load(open(f"{run}/summary.json"))
    s["roundtrip_ml"] = res
    json.dump(s, open(f"{run}/summary.json", "w"), indent=1, ensure_ascii=False)
    return res


if __name__ == "__main__":
    print(json.dumps(main(*sys.argv[1:4]), ensure_ascii=False))
