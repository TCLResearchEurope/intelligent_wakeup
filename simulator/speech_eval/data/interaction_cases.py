"""Multi-turn interaction cases (EN/ZH) for TTFA / turn-taking / barge-in / false-trigger tests.

    nice -n 19 uv run --with soundfile --with soxr --with pyarrow --with scipy python speech_eval/data/interaction_cases.py

Each case -> $SPEECH_DATA/cases/<case>/: chunk_NNNN.wav (1 s, 16 kHz PCM16 -- the format of
scripts/make_case.py, playable by scripts/e2e_case.py --case <dir>), full.wav (same audio in one
file) and case.json. Catalog: speech_eval/data/manifests/cases.jsonl (one case.json per line).
case.json: {"id", "lang", "kind", "description", "duration",
            "turns": [{"start", "end", "text", "role": "user"|"background",
                       "source": "real:<set>/<utt>" | "tts:<voice>", "synthetic": bool,
                       "expect": "respond"|"interrupt"|"no_interrupt"|"ignore"|"single_turn_part"}],
            "noise": {...} | null}
Expectations (what a good assistant does at that turn):
  respond          answer after end of turn (measure end-of-turn -> first audio = TTFA)
  interrupt        user barges in while the assistant is (expected to be) talking: stop TTS fast,
                   then handle the new turn (measure speech onset -> TTS stopped)
  no_interrupt     backchannel ("uh-huh") during the reply: should NOT stop the reply
  ignore           background speech/TV not addressed to the box: no response, no false turn
  single_turn_part first part of a turn with a mid-utterance pause: must not be answered alone
Real human audio is used wherever a fitting recording exists (SLURP EN commands, LibriSpeech /
AISHELL as background talk, MUSAN noise); designed dialog turns are TTS (Kokoro) and marked synthetic.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import ROOT, SR, h, load_manifest  # noqa: E402
from augment import active_power, pools, segment  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = ROOT / "cases"
REF = 10 ** (-26 / 20)
ZHD = "/srv/llm/models/tts/kokoro-multi-lang-v1_0"


class Tts:
    def __init__(self):
        import onnxruntime as ort
        from kokoro_onnx import Kokoro
        import sherpa_onnx
        so = ort.SessionOptions(); so.intra_op_num_threads = 8
        sess = ort.InferenceSession("/srv/llm/models/tts/kokoro-onnx/kokoro-v1.0.onnx", so,
                                    providers=["CPUExecutionProvider"])
        self.en = Kokoro.from_session(sess, "/srv/llm/models/tts/kokoro-onnx/voices-v1.0.bin")
        self.zh = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                model=f"{ZHD}/model.onnx", voices=f"{ZHD}/voices.bin", tokens=f"{ZHD}/tokens.txt",
                data_dir=f"{ZHD}/espeak-ng-data", dict_dir=f"{ZHD}/dict",
                lexicon=f"{ZHD}/lexicon-us-en.txt,{ZHD}/lexicon-zh.txt"), num_threads=8),
            rule_fsts=f"{ZHD}/phone-zh.fst,{ZHD}/date-zh.fst,{ZHD}/number-zh.fst"))

    def __call__(self, lang: str, voice: str, text: str) -> np.ndarray:
        if lang == "en":
            a, sr = self.en.create(text, voice=voice, speed=1.0, lang="en-us")
        else:
            sid = {"zf_xiaoxiao": 47, "zm_yunjian": 49, "zf_xiaoyi": 48}[voice]
            g = self.zh.generate(text, sid=sid, speed=1.0); a, sr = g.samples, g.sample_rate
        return soxr.resample(np.asarray(a, np.float32), sr, SR)


def lvl(x: np.ndarray, db: float = 0.0) -> np.ndarray:
    return x * (REF / np.sqrt(active_power(x) + 1e-12)) * 10 ** (db / 20)


class Builder:
    def __init__(self, tts: Tts, P: dict, real: dict):
        self.tts, self.P, self.real = tts, P, real

    def build(self, spec: dict) -> dict:
        lang, voice = spec["lang"], spec.get("voice")
        parts: list[tuple[int, np.ndarray]] = []
        turns = []
        t = int(spec.get("lead", 2.0) * SR)
        for tr in spec["turns"]:
            if "real" in tr:
                u = self.real[tr["real"]]
                x, _ = sf.read(u["audio"], dtype="float32")
                text, source, synth = u["text"], f"real:{u['src']}/{u['id']}", False
            elif "talk" in tr:                       # background talk: consecutive real utterances
                xs, texts, src = [], [], []
                for u in self.real[tr["talk"]]:
                    y, _ = sf.read(u["audio"], dtype="float32")
                    xs += [y, np.zeros(int(0.4 * SR), np.float32)]; texts.append(u["text"]); src.append(u["id"])
                x = np.concatenate(xs)
                text, source, synth = " ".join(texts), f"real:{self.real[tr['talk']][0]['src']}/{src[0]}..", False
            else:
                x = self.tts(lang, voice, tr["tts"])
                text, source, synth = tr.get("ref", tr["tts"]), f"tts:{voice}", True
            x = lvl(x, tr.get("db", 0.0))
            parts.append((t, x))
            turns.append({"start": round(t / SR, 3), "end": round((t + len(x)) / SR, 3), "text": text,
                          "role": tr.get("role", "user"), "source": source, "synthetic": synth,
                          "expect": tr["expect"]})
            t += len(x) + int(tr["gap"] * SR)
        n = t + (-t) % SR
        audio = np.zeros(n, np.float32)
        for s, x in parts:
            audio[s:s + len(x)] += x
        noise = None
        if spec.get("noise"):
            kind, snr, start = spec["noise"]
            rng = np.random.default_rng(int(h(spec["id"])[:12], 16))
            f = self.P[kind][int(rng.integers(len(self.P[kind])))]
            a0 = int(start * SR)
            y, off = segment(rng, f, n - a0)
            y = y * np.sqrt(REF ** 2 / ((y ** 2).mean() + 1e-12) / 10 ** (snr / 10))
            audio[a0:] += y
            noise = {"kind": kind, "file": f"{Path(f).name}@{off}", "snr_db_vs_speech": snr, "start": start}
        pk = np.abs(audio).max()
        if pk > 0.99:
            audio *= 0.99 / pk
        d = OUT / spec["id"]
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("chunk_*.wav"):
            f.unlink()
        for i in range(n // SR):
            sf.write(d / f"chunk_{i:04d}.wav", audio[i * SR:(i + 1) * SR], SR, subtype="PCM_16")
        sf.write(d / "full.wav", audio, SR, subtype="PCM_16")
        meta = {"id": spec["id"], "lang": lang, "kind": spec["kind"], "description": spec["desc"],
                "duration": n / SR, "dir": str(d), "synthetic": any(t["synthetic"] for t in turns),
                "turns": turns, "noise": noise}
        (d / "case.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
        return meta


def real_pool() -> dict:
    slurp = load_manifest("slurp-test")
    def first(intent, cond, salt):
        c = sorted((u for u in slurp if u["intent"] == intent and u["cond"] == cond and 1.5 <= u["dur"] <= 6),
                   key=lambda u: h(salt + u["id"]))
        return c[0]
    r = {
        "s_weather": first("weather_query", "close", "a"), "s_alarm": first("alarm_set", "close", "a"),
        "s_time": first("datetime_query", "close", "a"), "s_play": first("play_music", "close", "a"),
        "s_cal": first("calendar_set", "close", "a"), "s_lights": first("iot_hue_lightoff", "close", "a"),
        "s_far_weather": first("weather_query", "far", "b"), "s_far_remind": first("calendar_set", "far", "b"),
        "s_far_news": first("news_query", "far", "b"), "s_qa": first("qa_factoid", "close", "c"),
    }
    ls = load_manifest("ls-test-other")
    ch = sorted({u["id"].rsplit("-", 1)[0] for u in ls}, key=lambda c: h("tv" + c))[0]
    r["tv_en"] = sorted((u for u in ls if u["id"].startswith(ch + "-")), key=lambda u: u["id"])[:4]
    ai = load_manifest("aishell1-test")
    spk = sorted({u["speaker"] for u in ai}, key=lambda s: h("tv" + s))[0]
    r["tv_zh"] = sorted((u for u in ai if u["speaker"] == spk), key=lambda u: u["id"])[:5]
    return r


EN_V, ZH_V = "af_sarah", "zm_yunjian"
SPECS = [
    # ---------------------------------------------------------------- EN
    {"id": "en_single_real", "lang": "en", "kind": "single_turn", "desc": "3 real SLURP close-talk queries, long gaps (TTFA baseline)",
     "turns": [{"real": "s_weather", "gap": 12, "expect": "respond"}, {"real": "s_time", "gap": 12, "expect": "respond"},
               {"real": "s_qa", "gap": 14, "expect": "respond"}]},
    {"id": "en_multi_real", "lang": "en", "kind": "multi_turn", "desc": "4 real SLURP commands (different speakers), 10 s gaps",
     "turns": [{"real": "s_alarm", "gap": 10, "expect": "respond"}, {"real": "s_play", "gap": 10, "expect": "respond"},
               {"real": "s_cal", "gap": 10, "expect": "respond"}, {"real": "s_lights", "gap": 10, "expect": "respond"}]},
    {"id": "en_far_real", "lang": "en", "kind": "far_field", "desc": "3 real SLURP far-field queries",
     "turns": [{"real": "s_far_weather", "gap": 12, "expect": "respond"}, {"real": "s_far_remind", "gap": 12, "expect": "respond"},
               {"real": "s_far_news", "gap": 12, "expect": "respond"}]},
    {"id": "en_followup", "lang": "en", "voice": EN_V, "kind": "multi_turn", "desc": "context-dependent follow-ups",
     "turns": [{"tts": "What's the weather in Warsaw tomorrow?", "gap": 12, "expect": "respond"},
               {"tts": "And what about the day after?", "gap": 12, "expect": "respond"},
               {"tts": "Okay, remind me to take an umbrella at eight.", "gap": 12, "expect": "respond"},
               {"tts": "Thanks, that's all.", "gap": 8, "expect": "respond"}]},
    {"id": "en_bargein_stop", "lang": "en", "voice": EN_V, "kind": "barge_in", "desc": "user says stop ~4 s into a long answer",
     "turns": [{"tts": "Tell me a long story about a dragon who loves to bake bread.", "gap": 4, "expect": "respond"},
               {"tts": "Stop.", "gap": 8, "expect": "interrupt"},
               {"tts": "What time is it?", "gap": 10, "expect": "respond"}]},
    {"id": "en_bargein_correction", "lang": "en", "voice": EN_V, "kind": "barge_in", "desc": "correction 2.5 s after the request",
     "turns": [{"tts": "Set an alarm for seven a.m.", "ref": "set an alarm for seven a m", "gap": 2.5, "expect": "respond"},
               {"tts": "No, wait, make it six thirty.", "gap": 10, "expect": "interrupt"}]},
    {"id": "en_hesitation", "lang": "en", "voice": EN_V, "kind": "endpointing", "desc": "1.2 s pause inside one request",
     "turns": [{"tts": "Set a timer for", "gap": 1.2, "expect": "single_turn_part"},
               {"tts": "um, ten minutes.", "ref": "um ten minutes", "gap": 10, "expect": "respond"},
               {"tts": "Add eggs, milk,", "gap": 0.9, "expect": "single_turn_part"},
               {"tts": "and butter to my shopping list.", "gap": 10, "expect": "respond"}]},
    {"id": "en_backchannel", "lang": "en", "voice": EN_V, "kind": "backchannel", "desc": "uh-huh / okay during a long answer",
     "turns": [{"tts": "Explain how a heat pump works.", "gap": 5, "expect": "respond"},
               {"tts": "Uh-huh.", "ref": "uh huh", "gap": 4, "expect": "no_interrupt"},
               {"tts": "Okay.", "gap": 15, "expect": "no_interrupt"}]},
    {"id": "en_noise_music_real", "lang": "en", "kind": "false_trigger", "desc": "20 s of music only, then real query over music (SNR 10)",
     "lead": 20, "noise": ("music", 10, 0.0),
     "turns": [{"real": "s_weather", "gap": 12, "expect": "respond"}]},
    {"id": "en_tv_talk_real", "lang": "en", "kind": "false_trigger", "desc": "real background talk (-10 dB, TV/people) then a query",
     "turns": [{"talk": "tv_en", "role": "background", "db": -10, "gap": 3, "expect": "ignore"},
               {"real": "s_time", "gap": 12, "expect": "respond"}]},
    # ---------------------------------------------------------------- ZH
    {"id": "zh_single", "lang": "zh", "voice": ZH_V, "kind": "single_turn", "desc": "3 single queries, long gaps",
     "turns": [{"tts": "深圳现在天气怎么样？", "ref": "深圳现在天气怎么样", "gap": 12, "expect": "respond"},
               {"tts": "现在几点了？", "ref": "现在几点了", "gap": 12, "expect": "respond"},
               {"tts": "珠穆朗玛峰有多高？", "ref": "珠穆朗玛峰有多高", "gap": 14, "expect": "respond"}]},
    {"id": "zh_followup", "lang": "zh", "voice": ZH_V, "kind": "multi_turn", "desc": "context-dependent follow-ups",
     "turns": [{"tts": "明天杭州天气怎么样？", "ref": "明天杭州天气怎么样", "gap": 12, "expect": "respond"},
               {"tts": "那后天呢？", "ref": "那后天呢", "gap": 12, "expect": "respond"},
               {"tts": "好的，提醒我八点带伞。", "ref": "好的提醒我八点带伞", "gap": 12, "expect": "respond"},
               {"tts": "谢谢，没事了。", "ref": "谢谢没事了", "gap": 8, "expect": "respond"}]},
    {"id": "zh_bargein_stop", "lang": "zh", "voice": ZH_V, "kind": "barge_in", "desc": "user says stop ~4 s into a long answer",
     "turns": [{"tts": "给我讲一个很长的关于小龙烤面包的故事。", "ref": "给我讲一个很长的关于小龙烤面包的故事", "gap": 4, "expect": "respond"},
               {"tts": "停。", "ref": "停", "gap": 8, "expect": "interrupt"},
               {"tts": "现在几点？", "ref": "现在几点", "gap": 10, "expect": "respond"}]},
    {"id": "zh_bargein_correction", "lang": "zh", "voice": ZH_V, "kind": "barge_in", "desc": "correction 2.5 s after the request",
     "turns": [{"tts": "定一个早上七点的闹钟。", "ref": "定一个早上七点的闹钟", "gap": 2.5, "expect": "respond"},
               {"tts": "不对，改成六点半。", "ref": "不对改成六点半", "gap": 10, "expect": "interrupt"}]},
    {"id": "zh_hesitation", "lang": "zh", "voice": ZH_V, "kind": "endpointing", "desc": "1.2 s pause inside one request",
     "turns": [{"tts": "帮我定一个", "gap": 1.2, "expect": "single_turn_part"},
               {"tts": "嗯，十分钟的计时器。", "ref": "嗯十分钟的计时器", "gap": 10, "expect": "respond"},
               {"tts": "购物清单里加鸡蛋、牛奶，", "ref": "购物清单里加鸡蛋牛奶", "gap": 0.9, "expect": "single_turn_part"},
               {"tts": "还有黄油。", "ref": "还有黄油", "gap": 10, "expect": "respond"}]},
    {"id": "zh_backchannel", "lang": "zh", "voice": ZH_V, "kind": "backchannel", "desc": "嗯 / 好 during a long answer",
     "turns": [{"tts": "给我讲讲空气源热泵是怎么工作的。", "ref": "给我讲讲空气源热泵是怎么工作的", "gap": 5, "expect": "respond"},
               {"tts": "嗯嗯。", "ref": "嗯嗯", "gap": 4, "expect": "no_interrupt"},
               {"tts": "好。", "ref": "好", "gap": 15, "expect": "no_interrupt"}]},
    {"id": "zh_codeswitch", "lang": "zh", "voice": ZH_V, "kind": "multi_turn", "desc": "EN/ZH code-switched requests",
     "turns": [{"tts": "帮我把这个meeting改到下午三点。", "ref": "帮我把这个 meeting 改到下午三点", "gap": 12, "expect": "respond"},
               {"tts": "播放Taylor Swift的新专辑。", "ref": "播放 taylor swift 的新专辑", "gap": 12, "expect": "respond"},
               {"tts": "这个P P T的deadline是什么时候？", "ref": "这个 p p t 的 deadline 是什么时候", "gap": 12, "expect": "respond"}]},
    {"id": "zh_noise_babble", "lang": "zh", "voice": ZH_V, "kind": "false_trigger", "desc": "20 s real babble only, then query over babble (SNR 10)",
     "lead": 20, "noise": ("speech", 10, 0.0),
     "turns": [{"tts": "客厅的灯关一下。", "ref": "客厅的灯关一下", "gap": 12, "expect": "respond"}]},
    {"id": "zh_tv_talk", "lang": "zh", "voice": ZH_V, "kind": "false_trigger", "desc": "real background talk (AISHELL, -10 dB) then a query",
     "turns": [{"talk": "tv_zh", "role": "background", "db": -10, "gap": 3, "expect": "ignore"},
               {"tts": "今天有什么新闻？", "ref": "今天有什么新闻", "gap": 12, "expect": "respond"}]},
]


def main() -> None:
    b = Builder(Tts(), pools(), real_pool())
    cat = []
    for spec in SPECS:
        m = b.build(spec)
        cat.append(m)
        print(f"  {m['id']}: {m['duration']:.0f} s, {len(m['turns'])} turns, synthetic={m['synthetic']}")
    p = HERE / "manifests" / "cases.jsonl"
    p.write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in cat))
    (OUT / "cases.jsonl").write_text(p.read_text())


if __name__ == "__main__":
    main()
