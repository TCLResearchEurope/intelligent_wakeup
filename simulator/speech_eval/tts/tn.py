"""Text-normalisation front-ends for TTS (owner: tts). Runs in /srv/llm/envs/tts-tn (num2words, WeTextProcessing,
nemo_text_processing/pynini).

    /srv/llm/envs/tts-tn/bin/python -I speech_eval/tts/tn.py METHOD LANG IN.jsonl OUT.jsonl
METHOD: nemo | wetext | rules | nemo+rules
  nemo    NVIDIA nemo_text_processing TN (Apache-2.0), cased, grammars cached as .far in CACHE
  wetext  WeTextProcessing 1.3.0 (Apache-2.0; PyPI ships zh/en/ja only)
  rules   small regex + num2words (LGPL-2.1) normaliser in this file (de/fr/en): times, dates, currency, units,
          %, degrees, ordinals, ranges, scores, fractions, phone/code digit strings, letters+digits, abbreviations.
          NOTE: written while looking at tts2-tn-{de,fr} -> its gain on those sets is optimistic.
Rewrites `text` (keeps `spoken`, adds `text_raw`) and writes OUT.timing.json (init s, per-item ms).
"""
from __future__ import annotations

import json
import re
import sys
import time

from num2words import num2words

CACHE = "/srv/llm/models/tts/p2/tn-cache"

ABBR = {
    "de": [(r"\bz\.\s?B\.", "zum Beispiel"), (r"\bDr\.", "Doktor"), (r"\bca\.", "circa"), (r"\bStd\.", "Stunden"),
           (r"\bMin\.", "Minuten"), (r"\bNr\.", "Nummer"), (r"\bbzw\.", "beziehungsweise"), (r"\bu\.\s?a\.", "unter anderem"),
           (r"\bHr\.", "Herr"), (r"\bFr\.", "Frau"), (r"\busw\.", "und so weiter"), (r"\bd\.\s?h\.", "das heißt")],
    "fr": [(r"\bMme\b\.?", "madame"), (r"\bMlle\b\.?", "mademoiselle"), (r"\bM\.", "monsieur"), (r"\bDr\b\.?", "docteur"),
           (r"\benv\.", "environ"), (r"\bp\. ?ex\.", "par exemple"), (r"\bn°", "numéro")],
    "en": [(r"\bMr\.", "mister"), (r"\bMrs\.", "missus"), (r"\bDr\.", "doctor"), (r"\bapprox\.", "approximately"),
           (r"\bmin\.", "minutes"), (r"\be\.g\.", "for example"), (r"\bvs\.", "versus"), (r"\betc\.", "et cetera")],
}
UNITS = {
    "de": {"km/h": "Kilometer pro Stunde", "km": "Kilometer", "kg": "Kilogramm", "g": "Gramm", "ml": "Milliliter", "l": "Liter",
           "m": "Meter", "cm": "Zentimeter", "mm": "Millimeter", "h": "Stunden", "min": "Minuten", "kWh": "Kilowattstunden",
           "W": "Watt", "GB": "Gigabyte", "MB": "Megabyte"},
    "fr": {"km/h": "kilomètres heure", "km": "kilomètres", "kg": "kilogrammes", "g": "grammes", "ml": "millilitres", "l": "litres",
           "m": "mètres", "cm": "centimètres", "mm": "millimètres", "min": "minutes", "kWh": "kilowattheures", "W": "watts",
           "Go": "gigaoctets", "Mo": "mégaoctets"},
    "en": {"km/h": "kilometers per hour", "km": "kilometers", "kg": "kilograms", "g": "grams", "ml": "milliliters",
           "l": "liters", "m": "meters", "cm": "centimeters", "mm": "millimeters", "min": "minutes", "kWh": "kilowatt hours",
           "W": "watts", "GB": "gigabytes", "MB": "megabytes", "mph": "miles per hour"},
}
MONTHS = {"de": ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober", "November", "Dezember"],
          "fr": ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre"]}
WORD = {"de": {"pct": "Prozent", "deg": "Grad", "C": "Celsius", "minus": "minus", "to": "bis", "score": "zu", "eur": "Euro",
               "cent": "", "half": "einen halben", "oclock": "Uhr", "and": "und"},
        "fr": {"pct": "pour cent", "deg": "degrés", "C": "Celsius", "minus": "moins", "to": "à", "score": "à", "eur": "euros",
               "cent": "", "half": "un demi-", "oclock": "heures", "and": "et"},
        "en": {"pct": "percent", "deg": "degrees", "C": "Celsius", "minus": "minus", "to": "to", "score": "to", "eur": "euros",
               "cent": "cents", "half": "half a", "oclock": "", "and": "and"}}


def n2w(x, lang, to="cardinal"):
    return num2words(x, lang=lang, to=to)


def _int(s: str) -> int:
    return int(re.sub(r"[.\s ]", "", s))


def digits(s: str, lang: str) -> str:
    return " ".join(n2w(int(c), lang) for c in s if c.isdigit())


def rules(text: str, lang: str) -> str:
    W = WORD[lang]
    t = text
    for pat, rep in ABBR.get(lang, []):
        t = re.sub(pat, rep, t)
    # times: 14:05 Uhr / 14h05 / 7h
    if lang == "de":
        t = re.sub(r"\b(\d{1,2}):(\d{2})\s*Uhr\b", lambda m: f"{n2w(int(m[1]), lang)} Uhr" + (f" {n2w(int(m[2]), lang)}" if int(m[2]) else ""), t)
    if lang == "fr":
        t = re.sub(r"\b(\d{1,2})\s?h(?:\s?(\d{2}))?\b", lambda m: f"{n2w(int(m[1]), lang)} heure{'s' if int(m[1]) > 1 else ''}" + (f" {n2w(int(m[2]), lang)}" if m[2] and int(m[2]) else ""), t)
    # scores 2:1 / 2-1 (after times)
    t = re.sub(r"\b(\d{1,2})\s?[:\-]\s?(\d{1,2})\b(?!\s*(?:Uhr|h\b))(?=[\s.,!?]|$)" if lang != "de" else r"\b(\d{1,2}):(\d{1,2})\b",
               lambda m: f"{n2w(int(m[1]), lang)} {W['score']} {n2w(int(m[2]), lang)}", t)
    # dates
    if lang == "de":
        mon = "|".join(MONTHS["de"])
        t = re.sub(rf"\b(\d{{1,2}})\.\s?({mon})\b", lambda m: f"{n2w(int(m[1]), lang, 'ordinal')}n {m[2]}", t)
        t = re.sub(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})?", lambda m: f"{n2w(int(m[1]), lang, 'ordinal')}n {n2w(int(m[2]), lang, 'ordinal')}n" + (f" {n2w(int(m[3]), lang, 'year')}" if m[3] else ""), t)
    if lang == "fr":
        t = re.sub(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\b(?!\s*(?:l|litre))", lambda m: f"{'premier' if int(m[1]) == 1 else n2w(int(m[1]), lang)} {MONTHS['fr'][int(m[2]) - 1]}" + (f" {n2w(int(m[3]), lang)}" if m[3] else "") if 1 <= int(m[2]) <= 12 else m[0], t)
    # years after month names / "in 1998"
    t = re.sub(r"\b(1[1-9]\d\d|20\d\d)\b(?![.,]\d)", lambda m: n2w(int(m[1]), lang, "year"), t)
    # fractions
    t = re.sub(r"\b1/2\s+", f"{W['half']} " if lang != "fr" else W["half"], t)
    t = re.sub(r"\b(\d+)/(\d+)\b", lambda m: f"{n2w(int(m[1]), lang)} {n2w(int(m[2]), lang, 'ordinal')}", t)
    # currency
    t = re.sub(r"(\d[\d.\s ]*?),(\d{2})\s?€", lambda m: f"{n2w(_int(m[1]), lang)} {W['eur']} {n2w(int(m[2]), lang)}", t)
    t = re.sub(r"(\d[\d.\s ]*\d|\d)\s?€", lambda m: f"{n2w(_int(m[1]), lang)} {W['eur']}", t)
    # negative, degrees, percent
    t = re.sub(r"(?<![\w])-(\d)", lambda m: f"{W['minus']} {m[1]}", t)
    t = re.sub(r"\s?°\s?C\b", f" {W['deg']} {W['C']}", t)
    t = re.sub(r"\s?%", f" {W['pct']}", t)
    # units after a number
    for u in sorted(UNITS[lang], key=len, reverse=True):
        t = re.sub(rf"(\d)\s?{re.escape(u)}(?![\w/])", lambda m, u=u: f"{m[1]} {UNITS[lang][u]}", t)
    # ranges 9-17
    t = re.sub(r"\b(\d+)\s?[-–]\s?(\d+)\b", lambda m: f"{m[1]} {W['to']} {m[2]}", t)
    # letters + digits (flight / product codes): LH 452 -> L H vier fünf zwei
    t = re.sub(r"\b([A-Z]{2,3})\s?(\d{2,4})\b", lambda m: " ".join(m[1]) + " " + digits(m[2], lang), t)
    # phone numbers (leading 0, groups) and digit codes (groups of 3)
    t = re.sub(r"\b0\d{1,4}(?:[\s/-]\d{2,})+\b", lambda m: digits(m[0], lang) if lang != "fr" else " ".join(
        (n2w(int(g), lang) if not g.startswith("0") else " ".join(n2w(int(c), lang) for c in g)) for g in re.split(r"[\s/-]", m[0])), t)
    t = re.sub(r"\b\d{3}\s\d{3}\b", lambda m: digits(m[0], lang), t)
    # ordinals: German "3." before a lowercase word / French 3e
    if lang == "de":
        t = re.sub(r"\b(\d{1,2})\.(?=\s+[a-zäöü])", lambda m: n2w(int(m[1]), lang, "ordinal"), t)
    if lang == "fr":
        t = re.sub(r"\b(\d+)(?:e|ème|er|re)\b", lambda m: n2w(int(m[1]), lang, "ordinal"), t)
    # remaining numbers: thousands sep, decimals, integers
    sep = r"[.\s ]" if lang in ("de", "fr") else r","
    dec = "," if lang in ("de", "fr") else "."
    t = re.sub(rf"\b\d{{1,3}}(?:{sep}\d{{3}})+\b(?!{re.escape(dec)}\d)", lambda m: n2w(_int(m[0]) if lang != "en" else int(m[0].replace(",", "")), lang), t)
    t = re.sub(rf"\b(\d+){re.escape(dec)}(\d+)\b", lambda m: f"{n2w(int(m[1]), lang)} {'komma' if lang == 'de' else 'virgule' if lang == 'fr' else 'point'} {digits(m[2], lang) if lang != 'fr' else n2w(int(m[2]), lang)}", t)
    t = re.sub(r"\b\d+\b", lambda m: n2w(int(m[0]), lang), t)
    return re.sub(r"\s{2,}", " ", t).strip()


def build(method: str, lang: str):
    if method.startswith("nemo"):
        from nemo_text_processing.text_normalization.normalize import Normalizer
        n = Normalizer(input_case="cased", lang=lang, cache_dir=CACHE, overwrite_cache=False)
        f = lambda s: n.normalize(s, punct_post_process=True)  # noqa: E731
        if method == "nemo+rules":
            return lambda s: rules(f(s), lang)
        return f
    if method == "wetext":
        if lang == "zh":
            from tn.chinese.normalizer import Normalizer
            n = Normalizer(remove_erhua=False, cache_dir=CACHE + "/wetext")
        else:
            from tn.english.normalizer import Normalizer
            n = Normalizer(cache_dir=CACHE + "/wetext")
        return n.normalize
    if method == "rules":
        return lambda s: rules(s, lang)
    raise SystemExit(method)


def main(method: str, lang: str, src: str, dst: str) -> None:
    import logging
    import os
    logging.disable(logging.WARNING)
    os.makedirs(CACHE + "/wetext", exist_ok=True)
    t0 = time.perf_counter()
    f = build(method, lang)
    init = time.perf_counter() - t0
    rows, ms = [], []
    for line in open(src):
        if not line.strip():
            continue
        r = json.loads(line)
        t = time.perf_counter()
        out = f(r["text"])
        ms.append(1000 * (time.perf_counter() - t))
        rows.append({**r, "text_raw": r["text"], "text": out, "tn": method})
    with open(dst, "w") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    ms.sort()
    timing = {"method": method, "lang": lang, "src": src, "init_s": round(init, 2), "n": len(ms),
              "item_ms_p50": round(ms[len(ms) // 2], 2), "item_ms_max": round(ms[-1], 2)}
    json.dump(timing, open(dst.replace(".jsonl", ".timing.json"), "w"), indent=1)
    print(json.dumps(timing))


if __name__ == "__main__":
    main(*sys.argv[1:5])
