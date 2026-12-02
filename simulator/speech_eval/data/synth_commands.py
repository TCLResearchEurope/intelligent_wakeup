"""SYNTHETIC voice-assistant command sets (EN/ZH) from text/commands_{en,zh}.tsv.

    nice -n 19 uv run --with soundfile --with soxr --with pyarrow python speech_eval/data/synth_commands.py

Every command is rendered with 2 voices (picked by sha1(id)), TTS input = the "spoken" column
(already verbalized, so the reference transcript matches the audio), 16 kHz PCM16 wav.
  EN: Kokoro-82M v1.0 via kokoro-onnx (espeak-ng G2P), 10 EN voices (US/UK, f/m)
  ZH: Kokoro-82M v1.0 multi-lang via sherpa-onnx (lexicon + jieba), 7 ZH voices
Manifests: cmd-synth-en, cmd-synth-zh (segments carry "synthetic": true, "tts_voice", "category").
These are a *stopgap* for entity coverage (numbers, dates, names, units, code-switch): TTS speech is
cleaner and more regular than real users, so absolute WER is optimistic. Real recordings of the same
prompts should replace them (see 02-test-data.md, "recording protocol").
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import AUDIO, SR, h, write_manifest  # noqa: E402

HERE = Path(__file__).resolve().parent
EN_VOICES = ["af_heart", "af_bella", "af_nicole", "af_sarah", "am_adam", "am_michael", "am_fenrir",
             "bf_emma", "bm_george", "bm_lewis"]
# zf_xiaoni (sid 46) excluded: its tones are badly off (SenseVoice CER 43 % on it vs 3-14 % for the
# others, datacheck run 2026-11-26), i.e. the audio no longer matches the reference text.
ZH_SIDS = {45: "zf_xiaobei", 47: "zf_xiaoxiao", 48: "zf_xiaoyi", 49: "zm_yunjian",
           50: "zm_yunxi", 51: "zm_yunxia", 52: "zm_yunyang"}
ZHD = "/srv/llm/models/tts/kokoro-multi-lang-v1_0"


def rows(lang: str) -> list[dict]:
    with open(HERE / "text" / f"commands_{lang}.tsv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def two(options: list, key: str) -> list:
    i = int(h(key)[:8], 16) % len(options)
    j = (i + 1 + int(h(key + "b")[:8], 16) % (len(options) - 1)) % len(options)
    return [options[i], options[j]]


def save(name: str, uid: str, x: np.ndarray, sr: int) -> tuple[str, float]:
    x = soxr.resample(np.asarray(x, np.float32), sr, SR, quality="HQ") if sr != SR else np.asarray(x, np.float32)
    x = np.concatenate([np.zeros(int(0.3 * SR), np.float32), x, np.zeros(int(0.3 * SR), np.float32)])
    p = AUDIO / name / f"{uid}.wav"
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(p, np.clip(x * (0.5 / max(1e-6, np.abs(x).max())), -1, 1), SR, subtype="PCM_16")
    return str(p), len(x) / SR


def en() -> None:
    from kokoro_onnx import Kokoro
    k = Kokoro("/srv/llm/models/tts/kokoro-onnx/kokoro-v1.0.onnx", "/srv/llm/models/tts/kokoro-onnx/voices-v1.0.bin")
    utts = []
    for r in rows("en"):
        text = r["spoken"][0].upper() + r["spoken"][1:] + ("?" if r["written"].endswith("?") else ".")
        for v in two(EN_VOICES, r["id"]):
            lang = "en-gb" if v.startswith("b") else "en-us"
            a, sr = k.create(text, voice=v, speed=1.0, lang=lang)
            uid = f"{r['id']}_{v}"
            path, dur = save("cmd-synth-en", uid, a, sr)
            utts.append({"id": uid, "audio": path, "dur": dur, "text": r["spoken"], "written": r["written"],
                         "category": r["category"], "speaker": v, "tts_voice": f"kokoro-v1.0:{v}",
                         "synthetic": True, "lang": "en", "src": "cmd-synth-en"})
    write_manifest("cmd-synth-en", utts, copy_to_repo=True)


def zh() -> None:
    import sherpa_onnx
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                model=f"{ZHD}/model.onnx", voices=f"{ZHD}/voices.bin", tokens=f"{ZHD}/tokens.txt",
                data_dir=f"{ZHD}/espeak-ng-data", dict_dir=f"{ZHD}/dict",
                lexicon=f"{ZHD}/lexicon-us-en.txt,{ZHD}/lexicon-zh.txt"),
            num_threads=8),
        rule_fsts=f"{ZHD}/phone-zh.fst,{ZHD}/date-zh.fst,{ZHD}/number-zh.fst")
    tts = sherpa_onnx.OfflineTts(cfg)
    # sherpa's Kokoro silently drops English words missing from its lexicon: skip those prompts
    import re
    lex = {l.split(None, 1)[0].lower() for l in open(f"{ZHD}/lexicon-us-en.txt", encoding="utf-8") if l.strip()}
    utts = []
    for r in rows("zh"):
        oov = [w for w in re.findall(r"[a-z]+", r["spoken"].lower()) if w not in lex]
        if oov:
            print(f"  skip {r['id']}: OOV {oov}")
            continue
        text = r["spoken"] + ("？" if r["written"].endswith(("？", "?")) else "。")
        for sid in two(list(ZH_SIDS), r["id"]):
            a = tts.generate(text, sid=sid, speed=1.0)
            uid = f"{r['id']}_{ZH_SIDS[sid]}"
            path, dur = save("cmd-synth-zh", uid, a.samples, a.sample_rate)
            utts.append({"id": uid, "audio": path, "dur": dur, "text": r["spoken"], "written": r["written"],
                         "category": r["category"], "speaker": ZH_SIDS[sid],
                         "tts_voice": f"kokoro-multi-lang-v1.0:{ZH_SIDS[sid]}", "synthetic": True,
                         "lang": "zh", "src": "cmd-synth-zh"})
    write_manifest("cmd-synth-zh", utts, copy_to_repo=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["en", "zh"]
    if "en" in which:
        en()
    if "zh" in which:
        zh()
