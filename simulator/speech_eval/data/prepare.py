# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "soundfile>=0.12", "soxr", "pyarrow"]
# ///
"""Convert downloaded raw sources into 16 kHz mono PCM16 wavs + asr_bench-format manifests.

    uv run speech_eval/data/prepare.py librispeech fleurs ...     # one or more sources, or "all"
    uv run speech_eval/data/prepare.py smoke                       # (re)build smoke-en / smoke-zh
    uv run speech_eval/data/prepare.py std                         # fixed <set>-30m subsets

Raw data (untrusted) is only *read* here: parquet via pyarrow, audio via libsndfile, TSV/text as text.
Output (SPEECH_DATA, default /srv/llm/benchmarks/speech):
    audio/<set>/<utt>.wav
    manifests/<set>.jsonl        asr_bench format, one recording per line:
        {"id", "set", "lang", "src", "audio": null, "mixdown": false,
         "segments": [{"id", "start": 0, "end": dur, "text", "speaker", "entities": [],
                       "audio": wav, "meeting_time", "lang", "src", "cond", "synthetic", ...}]}
A "recording" groups one speaker's utterances; `meeting_time` places them on a synthetic timeline
(1 s gaps) so asr_bench's stream mode can rebuild a continuous mic signal, as it does for AMI.
Every selection is deterministic: utterances are ordered by sha1(id) and taken greedily.
"""
from __future__ import annotations

import collections
import csv
import glob
import hashlib
import io
import json
import os
import re
import sys
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

ROOT = Path(os.environ.get("SPEECH_DATA", "/srv/llm/benchmarks/speech"))
RAW, AUDIO, MAN = ROOT / "raw", ROOT / "audio", ROOT / "manifests"
SR = 16000
REPO_MAN = Path(__file__).resolve().parent / "manifests"


def h(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def to16k(x: np.ndarray, sr: int) -> np.ndarray:
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        x = soxr.resample(x, sr, SR, quality="HQ")
    return x.astype(np.float32)


def decode(data: bytes) -> np.ndarray:
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return to16k(x, sr)


def write_wav(path: Path, x: np.ndarray) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        sf.write(path, np.clip(x, -1, 1), SR, subtype="PCM_16")
        return len(x) / SR
    return sf.info(path).duration


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)[:120]


def write_manifest(name: str, utts: list[dict], gap: float = 1.0, copy_to_repo: bool = False) -> None:
    """utts: dicts with id, audio, dur, text, speaker, lang, src (+ optional fields)."""
    MAN.mkdir(parents=True, exist_ok=True)
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for u in utts:
        groups[f"{u['src']}_{u.get('rec') or u.get('speaker') or 'spk'}"].append(u)
    lines = []
    for key in sorted(groups):
        us = sorted(groups[key], key=lambda u: (u.get("meeting_time", 0.0), u["id"]))
        t, segs = 0.0, []
        for u in us:
            s = {k: v for k, v in u.items() if k not in ("dur",)}
            # real-session utterances keep their true time; others get a synthetic 1 s-gap timeline
            s.update(start=0.0, end=round(u["dur"], 3), meeting_time=round(u.get("meeting_time", t), 3))
            s.setdefault("entities", [])
            s.setdefault("cond", "clean")
            s.setdefault("synthetic", False)
            segs.append(s)
            t += u["dur"] + gap
        lines.append({"id": key, "set": name, "lang": us[0]["lang"], "src": us[0]["src"], "audio": None,
                      "mixdown": False, "segments": segs})
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lines)
    (MAN / f"{name}.jsonl").write_text(text)
    if copy_to_repo:
        REPO_MAN.mkdir(parents=True, exist_ok=True)
        (REPO_MAN / f"{name}.jsonl").write_text(text)
    n = len(utts)
    hrs = sum(u["dur"] for u in utts) / 3600
    spk = len({u.get("speaker") for u in utts})
    print(f"  {name}: {n} utts, {spk} speakers, {hrs:.2f} h")
    stats = MAN / "stats.json"
    st = json.loads(stats.read_text()) if stats.exists() else {}
    st[name] = {"utts": n, "speakers": spk, "hours": round(hrs, 3), "lang": utts[0]["lang"] if utts else None}
    stats.write_text(json.dumps(st, indent=1, sort_keys=True))


def load_manifest(name: str) -> list[dict]:
    out = []
    for line in open(MAN / f"{name}.jsonl"):
        r = json.loads(line)
        for s in r["segments"]:
            u = dict(s)
            u["dur"] = s["end"] - s["start"]
            for k in ("start", "end", "meeting_time"):
                u.pop(k, None)
            out.append(u)
    return out


def pick(utts: list[dict], seconds: float, min_dur: float = 0.5, max_dur: float = 30.0,
         salt: str = "") -> list[dict]:
    """Deterministic greedy pick in sha1(salt+id) order until `seconds` of speech."""
    out, tot = [], 0.0
    for u in sorted(utts, key=lambda u: h(salt + u["id"])):
        if not (min_dur <= u["dur"] <= max_dur):
            continue
        if tot >= seconds:
            break
        out.append(u)
        tot += u["dur"]
    return out


def parquet_rows(files, columns=None):
    import pyarrow.parquet as pq
    for f in files:
        pf = pq.ParquetFile(f)
        for i in range(pf.num_row_groups):
            for row in pf.read_row_group(i, columns=columns).to_pylist():
                yield row


# ---------------------------------------------------------------------------- sources
def prep_librispeech() -> None:
    for split in ("test-clean", "test-other"):
        f = RAW / "librispeech" / f"{split}.parquet"
        if not f.exists():
            print(f"  {split}: missing"); continue
        name = f"ls-{split}"
        utts = []
        for r in parquet_rows([f]):
            wav = AUDIO / name / f"{safe(r['id'])}.wav"
            dur = write_wav(wav, decode(r["audio"]["bytes"])) if not wav.exists() else sf.info(wav).duration
            utts.append({"id": r["id"], "audio": str(wav), "dur": dur, "text": r["text"],
                         "speaker": str(r["speaker_id"]), "lang": "en", "src": name})
        write_manifest(name, utts)


def prep_fleurs() -> None:
    for code, lang, name in (("en_us", "en", "fleurs-en"), ("cmn_hans_cn", "zh", "fleurs-zh"),
                             ("de_de", "de", "fleurs-de"), ("fr_fr", "fr", "fleurs-fr")):
        d = RAW / "fleurs" / code
        if not (d / "test.tar.gz").exists():
            print(f"  {name}: missing"); continue
        meta = {}
        with open(d / "test.tsv", newline="") as fh:
            for row in csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
                # id, file, raw transcription, normalized, chars, n_samples, gender
                meta[row[1]] = row
        utts = []
        with tarfile.open(d / "test.tar.gz") as tf:
            for m in tf:
                base = os.path.basename(m.name)
                if not m.isfile() or base not in meta:
                    continue
                row = meta[base]
                uid = f"{row[0]}_{base[:-4]}"
                wav = AUDIO / name / f"{safe(uid)}.wav"
                dur = write_wav(wav, decode(tf.extractfile(m).read())) if not wav.exists() else sf.info(wav).duration
                # FLEURS has no speaker ids; sentence id + gender is the closest grouping available
                utts.append({"id": uid, "audio": str(wav), "dur": dur, "text": row[2], "text_norm": row[3],
                             "speaker": f"{row[6].lower()}_{row[0]}", "gender": row[6].lower(),
                             "lang": lang, "src": name})
        write_manifest(name, utts)


def prep_aishell1() -> None:
    files = sorted(glob.glob(str(RAW / "aishell1" / "test-*.parquet")))
    trn = RAW / "aishell1" / "aishell_transcript_v0.8.txt"
    if len(files) < 3 or not trn.exists():
        print("  aishell1: missing"); return
    # the parquet mirror carries no ids: map text -> official test utterance id (speakers S0764-S0916)
    by_text: dict[str, list[str]] = collections.defaultdict(list)
    for line in open(trn, encoding="utf-8"):
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        uid, txt = parts
        spk = int(uid[7:11]) if uid[7:11].isdigit() else 0
        if 764 <= spk <= 916:
            by_text["".join(txt.split())].append(uid)
    name = "aishell1-test"
    utts, unmatched = [], 0
    for i, r in enumerate(parquet_rows(files)):
        txt = "".join(r["answer"].split())
        ids = by_text.get(txt)
        if ids:
            uid = ids.pop(0)
        else:
            unmatched += 1; uid = f"AUDIOBENCH{i:05d}"
        wav = AUDIO / name / f"{safe(uid)}.wav"
        dur = write_wav(wav, decode(r["context"]["bytes"])) if not wav.exists() else sf.info(wav).duration
        utts.append({"id": uid, "audio": str(wav), "dur": dur, "text": r["answer"],
                     "speaker": uid[6:11] if ids is not None else "unknown", "lang": "zh", "src": name})
    print(f"  aishell1: {unmatched} rows without an official id")
    write_manifest(name, utts)


def prep_wenetspeech() -> None:
    for sub in ("test_net", "test_meeting"):
        files = sorted(glob.glob(str(RAW / "wenetspeech" / f"{sub}-*.parquet")))
        if not files:
            print(f"  {sub}: missing"); continue
        name = f"wenet-{sub.replace('_', '-')}"
        utts = []
        for r in parquet_rows(files, columns=["sid", "text", "begin_time", "audio"]):
            uid = r["sid"]
            wav = AUDIO / name / f"{safe(uid)}.wav"
            dur = write_wav(wav, decode(r["audio"]["bytes"])) if not wav.exists() else sf.info(wav).duration
            # no speaker labels in WenetSpeech: group by source recording (sid minus _Snnnnn)
            utts.append({"id": uid, "audio": str(wav), "dur": dur, "text": r["text"],
                         "speaker": re.sub(r"_S\d+$", "", uid), "orig_begin": r["begin_time"],
                         "lang": "zh", "src": name})
        write_manifest(name, utts)


def prep_cv() -> None:
    for f, lang, name in ((RAW / "cv" / "en-test-0.parquet", "en", "cv-en"),
                          (RAW / "cv" / "zh-CN-test.parquet", "zh", "cv-zh"),
                          (RAW / "cv" / "de-test-0.parquet", "de", "cv-de"),     # CV 17.0 test shard 0 of 8
                          (RAW / "cv" / "fr-test-0.parquet", "fr", "cv-fr")):    # CV 17.0 test shard 0 of 8
        if not f.exists():
            print(f"  {name}: missing"); continue
        utts = []
        for r in parquet_rows([f]):
            uid = Path(r["path"].replace("\\", "/")).stem
            wav = AUDIO / name / f"{safe(uid)}.wav"
            dur = write_wav(wav, decode(r["audio"]["bytes"])) if not wav.exists() else sf.info(wav).duration
            utts.append({"id": uid, "audio": str(wav), "dur": dur, "text": r["sentence"],
                         "speaker": r["client_id"][:16], "gender": r.get("gender") or "",
                         "age": r.get("age") or "", "accent": r.get("accents") or r.get("accent") or "",
                         "up_votes": r["up_votes"], "down_votes": r["down_votes"], "lang": lang, "src": name})
        write_manifest(name, utts)


def prep_slurp() -> None:
    files = sorted(glob.glob(str(RAW / "slurp" / "test-*.parquet")))
    if len(files) < 2:
        print("  slurp: missing"); return
    name = "slurp-test"
    utts = []
    for r in parquet_rows(files):
        a = r["audio"]
        uid = Path(a.get("path") or str(r["id"])).stem
        wav = AUDIO / name / f"{safe(uid)}.wav"
        dur = write_wav(wav, decode(a["bytes"])) if not wav.exists() else sf.info(wav).duration
        # SLURP files: audio-<ts>[-headset].flac; headset = close-talk, otherwise far-field
        cond = "close" if "headset" in uid else "far"
        utts.append({"id": uid, "audio": str(wav), "dur": dur, "text": r["transcript"],
                     "speaker": f"slurp{r['id']}", "intent": r["intent"], "slurp_id": r["id"],
                     "cond": cond, "lang": "en", "src": name})
    write_manifest(name, utts)


def prep_ascend() -> None:
    f = RAW / "ascend" / "test.parquet"
    if not f.exists():
        print("  ascend: missing"); return
    name = "ascend-test"
    utts = []
    for r in parquet_rows([f]):
        uid = Path(r["audio"]["path"]).stem
        wav = AUDIO / name / f"{safe(uid)}.wav"
        dur = write_wav(wav, decode(r["audio"]["bytes"])) if not wav.exists() else sf.info(wav).duration
        # scored as "zh" (mixed error rate: CJK chars + latin words); utterance language in cs_lang
        utts.append({"id": uid, "audio": str(wav), "dur": dur, "text": r["transcription"],
                     "speaker": f"ses{r['session_id']}_spk{r['original_speaker_id']}", "cs_lang": r["language"],
                     "topic": r["topic"], "cond": "conversational", "lang": "zh", "src": name})
    write_manifest(name, utts)


def _textgrid(path: Path) -> list[tuple[str, float, float, str]]:
    """Minimal Praat TextGrid (long format) reader -> [(tier, xmin, xmax, text)] for non-empty intervals."""
    out, tier, xmin, xmax = [], None, None, None
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line.startswith("name ="):
            tier = line.split("=", 1)[1].strip().strip('"')
        elif line.startswith("xmin ="):
            xmin = float(line.split("=", 1)[1])
        elif line.startswith("xmax ="):
            xmax = float(line.split("=", 1)[1])
        elif line.startswith("text =") and tier is not None:
            t = line.split("=", 1)[1].strip()
            t = t[1:-1] if t.startswith('"') and t.endswith('"') else t
            if t.strip():
                out.append((tier, xmin, xmax, t))
    return out


def prep_aishell4() -> None:
    """AISHELL-4 test: 20 real meeting sessions (8-ch circular array, 3 room sizes L/M/S), channel 0.
    aishell4-test         per-utterance wavs (segment mode; stream mode rebuilds the true session timeline)
    aishell4-test-stream  one recording per session = the continuous channel-0 wav (true far-field stream)
    Segments overlapping another speaker are flagged overlap=true; tags like <sil> <%> <$> are removed."""
    base = RAW / "aishell4"
    flacs = sorted((base / "wav").glob("*.flac"))
    if len(flacs) < 20 or any(Path(str(f) + ".part").exists() for f in flacs):
        print("  aishell4: download incomplete"); return
    name = "aishell4-test"
    utts, stream = [], []
    for fl in flacs:
        sess = fl.stem
        full = AUDIO / f"{name}-stream" / f"{sess}.wav"
        if not full.exists():
            full.parent.mkdir(parents=True, exist_ok=True)
            with sf.SoundFile(fl) as f, sf.SoundFile(full, "w", SR, 1, "PCM_16") as w:
                assert f.samplerate == SR, f.samplerate
                for blk in f.blocks(blocksize=SR * 60, dtype="float32", always_2d=True):
                    w.write(blk[:, 0])
        x, _ = sf.read(full, dtype="float32")
        ivs = _textgrid(base / "TextGrid" / f"{sess}.TextGrid")
        segs = []
        for i, (spk, a, b, t) in enumerate(sorted(ivs, key=lambda v: v[1])):
            text = re.sub(r"<[^>]*>", "", t).strip()
            if not text or b - a < 0.3:
                continue
            ov = any(o[0] != spk and o[1] < b and o[2] > a for o in ivs)
            uid = f"{sess}_{spk}_{i:04d}"
            wav = AUDIO / name / f"{safe(uid)}.wav"
            dur = write_wav(wav, x[int(a * SR):int(b * SR)])
            room = sess[0]
            u = {"id": uid, "audio": str(wav), "dur": dur, "text": text, "speaker": f"{sess}_{spk}", "rec": sess,
                 "meeting_time": a, "overlap": ov, "room": {"L": "large", "M": "medium", "S": "small"}.get(room, room),
                 "cond": "far", "lang": "zh", "src": name}
            utts.append(u)
            segs.append({"id": uid, "start": round(a, 3), "end": round(b, 3), "text": text, "speaker": spk,
                         "entities": [], "overlap": ov, "cond": "far", "lang": "zh", "src": name, "synthetic": False})
        stream.append({"id": sess, "set": f"{name}-stream", "lang": "zh", "src": name, "audio": str(full),
                       "mixdown": False, "segments": segs})
    write_manifest(name, utts)
    write_manifest(f"{name}-nonoverlap", [u for u in utts if not u["overlap"]])
    (MAN / f"{name}-stream.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in stream))
    hrs = sum(sf.info(r["audio"]).duration for r in stream) / 3600
    print(f"  {name}-stream: {len(stream)} sessions, {hrs:.2f} h audio")


# ---------------------------------------------------------------------------- fixed 30-min subsets
STD = ["ls-test-clean", "ls-test-other", "fleurs-en", "cv-en", "slurp-test", "aishell1-test", "fleurs-zh",
       "cv-zh", "wenet-test-net", "wenet-test-meeting", "ascend-test", "aishell4-test-nonoverlap"]


def build_std(minutes: float = 30) -> None:
    """<set>-30m: fixed 30-min subsets (sha1 order, 0.5-30 s utts) that run in a few minutes under the lock."""
    for name in STD:
        if not (MAN / f"{name}.jsonl").exists():
            print(f"  {name}-30m: base not prepared"); continue
        us = load_manifest(name)
        if name == "ascend-test":                 # keep the code-switched part well represented
            us = [u for u in us if u["dur"] >= 1.0]
        write_manifest(f"{name}-{int(minutes)}m", pick(us, minutes * 60, salt="std"), copy_to_repo=True)


# ---------------------------------------------------------------------------- smoke
SMOKE = {   # set -> seconds of speech in the smoke subset (~13.5 min per language)
    "en": {"ls-test-clean": 180, "ls-test-other": 150, "fleurs-en": 180, "cv-en": 150, "slurp-test": 150},
    "zh": {"aishell1-test": 180, "fleurs-zh": 180, "cv-zh": 150, "wenet-test-net": 150, "wenet-test-meeting": 150},
}


RESTRICTED = {"slurp-test", "wenet-test-net", "wenet-test-meeting"}


def build_smoke() -> None:
    for lang, parts in SMOKE.items():
        utts = []
        for name, secs in parts.items():
            if not (MAN / f"{name}.jsonl").exists():
                print(f"  smoke-{lang}: {name} not prepared yet, skipped")
                continue
            us = load_manifest(name)
            if name == "slurp-test":            # one recording per SLURP prompt, mixed close/far
                seen, uniq = set(), []
                for u in sorted(us, key=lambda u: h("smoke" + u["id"])):
                    if u["slurp_id"] not in seen:
                        seen.add(u["slurp_id"]); uniq.append(u)
                us = uniq
            utts += pick(us, secs, max_dur=20.0, salt="smoke")
        write_manifest(f"smoke-{lang}", utts, copy_to_repo=True)
        # same picks without non-commercial / restricted-terms sources (SLURP audio CC BY-NC, WenetSpeech)
        write_manifest(f"smoke-{lang}-open", [u for u in utts if u["src"] not in RESTRICTED], copy_to_repo=True)


PREP = {"librispeech": prep_librispeech, "fleurs": prep_fleurs, "aishell1": prep_aishell1,
        "wenetspeech": prep_wenetspeech, "cv": prep_cv, "slurp": prep_slurp, "ascend": prep_ascend,
        "aishell4": prep_aishell4}

if __name__ == "__main__":
    args = sys.argv[1:] or ["all"]
    for a in args:
        if a == "smoke":
            build_smoke()
            continue
        if a == "std":
            build_std()
            continue
        for k, fn in PREP.items():
            if a in ("all", k):
                print(f"prepare {k}")
                fn()
