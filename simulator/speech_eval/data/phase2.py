# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "soundfile>=0.12", "soxr", "pyarrow"]
# ///
"""Phase-2 licence-clean ASR acceptance sets for EN / DE / FR / ZH (asr_bench manifest format).

    uv run speech_eval/data/prepare.py fleurs cv          # base sets fleurs-{en,zh,de,fr}, cv-{en,zh,de,fr}
    uv run speech_eval/data/phase2.py short cmd           # short-<lang>, cmd-<lang>
    uv run speech_eval/data/phase2.py voxpopuli long      # vp-{en,de,fr}, long-<lang>

Sets (all sources CC0 / CC BY 4.0, every segment carries `license` and `acceptance`):
  short-<lang>  ~300 utts: 150 FLEURS test (one recording per sentence) + 150 Common Voice test (one per speaker),
                1-20 s, sha1("p2short"+id) order.
  cmd-<lang>    200 utts <= 6 s, short command-/turn-like Common Voice test utterances (<= 10 words, ZH <= 16
                chars), questions/exclamations first; disjoint from short-<lang>. These are REAL read sentences,
                not real assistant commands (no licence-clean real command corpus exists for DE/FR/ZH).
  long-<lang>   2-10 min recordings built by concatenating consecutive same-speaker utterances with 0.4 s
                silence; reference text keeps casing + punctuation (`text`), see build_long().
Selection is deterministic (sha1 order); re-running reproduces the same sets bit-exactly.
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare as P  # noqa: E402

LANGS = ("en", "de", "fr", "zh")
LIC = {"fleurs": "CC-BY-4.0", "cv": "CC0-1.0", "vp": "CC0-1.0"}


def tag(u: dict, lic: str) -> dict:
    u = dict(u)
    u.update(license=lic, acceptance=True)
    return u


def nwords(text: str, lang: str) -> int:
    if lang == "zh":
        return len(re.sub(r"[\s\W]", "", text))
    return len(text.split())


# ---------------------------------------------------------------------------- short-<lang>
def short_pick(lang: str) -> tuple[list[dict], set[str]]:
    fl = P.load_manifest(f"fleurs-{lang}")
    cv = P.load_manifest(f"cv-{lang}")
    out, seen_sent = [], set()
    for u in sorted(fl, key=lambda u: P.h("p2short" + u["id"])):
        sid = u["id"].split("_")[0]                # FLEURS sentence id: each sentence read by ~2-3 speakers
        if sid in seen_sent or not (1.0 <= u["dur"] <= 20.0):
            continue
        seen_sent.add(sid)
        out.append(tag(u, LIC["fleurs"]))
        if len(out) == 150:
            break
    spk, n = set(), 0
    for u in sorted(cv, key=lambda u: P.h("p2short" + u["id"])):
        if u["speaker"] in spk or not (1.0 <= u["dur"] <= 20.0) or u.get("down_votes", 0) > 0:
            continue
        spk.add(u["speaker"])
        out.append(tag(u, LIC["cv"]))
        n += 1
        if n == 150:
            break
    return out, {u["id"] for u in out}


def build_short() -> None:
    for lang in LANGS:
        utts, _ = short_pick(lang)
        P.write_manifest(f"short-{lang}", utts, copy_to_repo=True)


# ---------------------------------------------------------------------------- cmd-<lang>
def build_cmd(n: int = 200) -> None:
    for lang in LANGS:
        _, used = short_pick(lang)
        cv = [u for u in P.load_manifest(f"cv-{lang}") if u["id"] not in used]
        maxw = 16 if lang == "zh" else 10
        ok = [u for u in cv if 0.8 <= u["dur"] <= 6.0 and u.get("down_votes", 0) == 0
              and 1 <= nwords(u["text"], lang) <= maxw]
        q = [u for u in ok if u["text"].strip()[-1:] in "?!？！"]
        rest = [u for u in ok if u not in q]
        out, spk = [], collections.Counter()
        for pool in (q, rest):
            for u in sorted(pool, key=lambda u: P.h("p2cmd" + u["id"])):
                if len(out) >= n:
                    break
                if spk[u["speaker"]] >= 2:          # at most 2 utts per CV speaker
                    continue
                spk[u["speaker"]] += 1
                u = tag(u, LIC["cv"])
                u["cmd_proxy"] = True                # real read speech of command-like length, not a real command
                u["question"] = u["text"].strip()[-1:] in "?？"
                out.append(u)
        P.write_manifest(f"cmd-{lang}", out, copy_to_repo=True)


# ---------------------------------------------------------------------------- VoxPopuli base sets
def build_voxpopuli() -> None:
    """vp-{en,de,fr}: VoxPopuli test (facebook/voxpopuli parquet, CC0), raw_text = cased + punctuated."""
    for lang in ("en", "de", "fr"):
        f = P.RAW / "voxpopuli" / f"{lang}-test.parquet"
        if not f.exists():
            print(f"  vp-{lang}: missing"); continue
        name, utts = f"vp-{lang}", []
        for r in P.parquet_rows([f]):
            wav = P.AUDIO / name / f"{P.safe(r['audio_id'])}.wav"
            dur = P.write_wav(wav, P.decode(r["audio"]["bytes"])) if not wav.exists() else sf.info(wav).duration
            speech, idx = r["audio_id"].rsplit("_", 1)
            utts.append({"id": r["audio_id"], "audio": str(wav), "dur": dur, "text": r["raw_text"],
                         "text_norm": r["normalized_text"], "speaker": r["speaker_id"], "gender": r["gender"],
                         "rec": speech, "seg_idx": int(idx), "lang": lang, "src": name,
                         "license": LIC["vp"], "acceptance": True})
        P.write_manifest(name, utts)


# ---------------------------------------------------------------------------- long-<lang> (dictation)
GAP = 0.5        # s of digital silence inserted between concatenated utterances
MIN_LONG, MAX_LONG = 120.0, 600.0


def _concat(name: str, rid: str, us: list[dict], meta: dict) -> dict:
    """Write one long wav from utterance wavs `us` (in order) and return its manifest recording."""
    gap = np.zeros(int(GAP * P.SR), np.float32)
    parts, segs, t = [], [], 0.0
    for k, u in enumerate(us):
        x, sr = sf.read(u["audio"], dtype="float32")
        assert sr == P.SR
        if k:
            parts.append(gap); t += GAP
        parts.append(x)
        s = {kk: v for kk, v in u.items() if kk not in ("dur", "audio", "rec")}
        s.update(start=round(t, 3), end=round(t + len(x) / P.SR, 3), source_audio=u["audio"])
        s.setdefault("entities", []); s.setdefault("cond", "clean"); s.setdefault("synthetic", False)
        segs.append(s)
        t += len(x) / P.SR
    wav = P.AUDIO / name / f"{P.safe(rid)}.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(wav, np.clip(np.concatenate(parts), -1, 1), P.SR, subtype="PCM_16")
    sep = "" if us[0]["lang"] == "zh" else " "
    rec = {"id": rid, "set": name, "lang": us[0]["lang"], "src": us[0]["src"], "audio": str(wav),
           "mixdown": False, "dur": round(t, 3), "text": sep.join(u["text"].strip() for u in us),
           "built": "concat", "gap_s": GAP, "license": us[0]["license"], "acceptance": True, "segments": segs}
    rec.update(meta)
    return rec


def _write_long(name: str, recs: list[dict]) -> None:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sorted(recs, key=lambda r: r["id"]))
    (P.MAN / f"{name}.jsonl").write_text(text)
    (P.REPO_MAN / f"{name}.jsonl").write_text(text)
    n = sum(len(r["segments"]) for r in recs)
    tot = sum(r["dur"] for r in recs)
    print(f"  {name}: {len(recs)} recordings, {n} utts, {tot/60:.1f} min audio, "
          f"{min(r['dur'] for r in recs)/60:.1f}-{max(r['dur'] for r in recs)/60:.1f} min each")
    st = json.loads((P.MAN / "stats.json").read_text())
    st[name] = {"recordings": len(recs), "utts": n, "hours": round(tot / 3600, 3), "lang": recs[0]["lang"]}
    (P.MAN / "stats.json").write_text(json.dumps(st, indent=1, sort_keys=True))


def long_vp(lang: str, name: str) -> list[dict]:
    """One VoxPopuli plenary speech (one speaker) -> one recording: its test segments in original order
    (segment index), split into <= 10 min parts; parts < 2 min dropped. Segments that VoxPopuli did not
    keep in the test split are simply absent (`missing_segs` counts the index gaps)."""
    speeches = collections.defaultdict(list)
    for u in P.load_manifest(f"vp-{lang}"):
        speeches[u["rec"]].append(u)
    recs = []
    for key in sorted(speeches):
        us = sorted(speeches[key], key=lambda u: u["seg_idx"])
        chunks, cur, t = [], [], 0.0
        for u in us:
            if cur and t + GAP + u["dur"] > MAX_LONG:
                chunks.append(cur); cur, t = [], 0.0
            t += (GAP if cur else 0) + u["dur"]
            cur.append(u)
        chunks.append(cur)
        for k, c in enumerate(chunks):
            if sum(u["dur"] for u in c) + GAP * (len(c) - 1) < MIN_LONG:
                continue
            idx = [u["seg_idx"] for u in c]
            recs.append(_concat(name, f"vp_{key}_{k}", c,
                                {"speaker": c[0]["speaker"], "single_speaker": True,
                                 "missing_segs": (max(idx) - min(idx) + 1) - len(idx)}))
    return recs


def long_fleurs(lang: str, minutes: float = 36.0) -> list[dict]:
    """FLEURS test sentences (no speaker ids, sentences are unrelated Wikipedia sentences) -> recordings of
    3/5/8 min (cycled), one gender per recording, one reading per sentence; MULTI-speaker concatenation."""
    by_sent = collections.defaultdict(list)
    for u in P.load_manifest(f"fleurs-{lang}"):
        by_sent[u["id"].split("_")[0]].append(u)
    order = sorted(by_sent, key=lambda s: P.h("p2long" + s))
    used, recs, total, k = set(), [], 0.0, 0
    while total < minutes * 60:
        target = (180, 300, 480)[k % 3]
        pref = ("female", "male")[k % 2]          # fall back to the other gender (FLEURS de_de: all "male")
        if not any(u["gender"] == pref for sid in order if sid not in used for u in by_sent[sid]):
            pref = ("male", "female")[k % 2]
        gender = pref
        cur, t = [], 0.0
        for sid in order:
            if sid in used:
                continue
            cand = sorted((u for u in by_sent[sid] if u["gender"] == gender and 1.0 <= u["dur"] <= 30.0),
                          key=lambda u: P.h("p2long" + u["id"]))
            if not cand:
                continue
            used.add(sid); cur.append(tag(cand[0], LIC["fleurs"])); t += cand[0]["dur"] + GAP
            if t >= target:
                break
        if t < MIN_LONG:
            break
        recs.append(_concat(f"long-fleurs-{lang}", f"fleurs_{lang}_{k:02d}_{gender}", cur,
                            {"single_speaker": False, "gender": gender}))
        total += t; k += 1
    return recs


def long_lspc(minutes: float = 45.0) -> list[dict]:
    """long-en: LibriSpeech test-clean audio (CC BY 4.0, already in ls-test-clean) with LibriSpeech-PC
    (OpenSLR 145, CC BY 4.0) punctuated + cased text. One recording = consecutive utterances of one
    speaker reading one book chapter, <= 10 min parts, >= 2 min kept; chapters in sha1 order until `minutes`.
    Utterances that LibriSpeech-PC dropped (~8 %) are absent (`missing_segs`)."""
    ls = {u["id"]: u for u in P.load_manifest("ls-test-clean")}
    chap = collections.defaultdict(list)
    for line in open(P.RAW / "librispeech-pc" / "x" / "test-clean.json"):
        r = json.loads(line)
        uid = Path(r["audio_filepath"]).stem
        if uid not in ls:
            continue
        u = dict(ls[uid])
        u.update(text=r["text"], text_upper=ls[uid]["text"], src="lspc-test-clean", license="CC-BY-4.0",
                 acceptance=True, lang="en")
        chap[uid.rsplit("-", 1)[0]].append(u)
    recs, total = [], 0.0
    for key in sorted(chap, key=lambda c: P.h("p2long" + c)):
        if total >= minutes * 60:
            break
        us = sorted(chap[key], key=lambda u: u["id"])
        chunks, cur, t = [], [], 0.0
        for u in us:
            if cur and t + GAP + u["dur"] > MAX_LONG:
                chunks.append(cur); cur, t = [], 0.0
            t += (GAP if cur else 0) + u["dur"]
            cur.append(u)
        chunks.append(cur)
        for k, c in enumerate(chunks):
            d = sum(u["dur"] for u in c) + GAP * (len(c) - 1)
            if d < MIN_LONG:
                continue
            idx = [int(u["id"].rsplit("-", 1)[1]) for u in c]
            recs.append(_concat("long-en", f"lspc_{key}_{k}", c,
                                {"speaker": c[0]["speaker"], "single_speaker": True,
                                 "missing_segs": (max(idx) - min(idx) + 1) - len(idx)}))
            total += d
    return recs


def build_long() -> None:
    _write_long("long-en", long_lspc())
    for lang, name in (("en", "long-en-vp"), ("de", "long-de"), ("fr", "long-fr")):
        _write_long(name, long_vp(lang, name))
    for lang in LANGS:
        recs = long_fleurs(lang)
        _write_long(f"long-fleurs-{lang}", recs)
        if lang == "zh":      # no licence-clean single-speaker punctuated ZH long-form found: alias, same audio
            _write_long("long-zh", [dict(r, set="long-zh") for r in recs])


if __name__ == "__main__":
    for a in sys.argv[1:]:
        fn = globals().get(f"build_{a}")
        if fn is None:
            raise SystemExit(f"unknown step {a}")
        print(f"build {a}")
        fn()
