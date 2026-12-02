"""Extra tts_bench engines (owner: tts): kokoro-onnx in any espeak language, Supertonic language tag,
Pocket TTS reference voice. Importing this module registers them in tts_bench.engines.ENGINES."""
from __future__ import annotations

from tts_bench import engines as E


ESPEAK_FIX = {"fr": "fr-fr"}     # piper json espeak voice -> phonemizer language code ("fr" is rejected by phonemizer)


class KokoroOnnxML(E.KokoroOnnxEngine):
    """kokoro-onnx with espeak language codes for fr (and any other)."""
    def __init__(self, lang: str = "en", **kw):
        super().__init__(lang=lang, **kw)
        self.lang = {"en": "en-us", "zh": "cmn", "fr": "fr-fr", "de": "de", "gb": "en-gb"}.get(lang, lang)


class SherpaML(E.SherpaTtsEngine):
    """sherpa engine; Supertonic gets the language tag; Pocket TTS gets a reference voice."""
    ref_wav = ""

    def load(self) -> None:
        if self.kind == "pocket":
            return self._load_pocket()
        super().load()

    def _load_pocket(self) -> None:
        import sherpa_onnx as so
        d = self.dir
        mc = so.OfflineTtsModelConfig(num_threads=self.threads, provider=self.provider)
        mc.pocket = so.OfflineTtsPocketModelConfig(
            lm_flow=E._one(d, "lm_flow*.onnx"), lm_main=E._one(d, "lm_main*.onnx"), encoder=E._one(d, "encoder*.onnx"),
            decoder=E._one(d, "decoder*.onnx"), text_conditioner=E._one(d, "text_conditioner*.onnx"),
            vocab_json=E._one(d, "vocab.json"), token_scores_json=E._one(d, "token_scores.json"))
        cfg = so.OfflineTtsConfig(model=mc, max_num_sentences=1)
        self.tts = so.OfflineTts(cfg)
        self.sr = self.tts.sample_rate
        import soundfile as sf
        self._ref, self._ref_sr = sf.read(self.voice or self.ref_wav, dtype="float32")
        self.espeak_lang = ""
        self.synth("warm up.")

    def _cfg(self):
        import sherpa_onnx as so
        g = so.GenerationConfig()
        g.sid, g.speed = self.sid, 1.0
        if self.kind == "supertonic":
            g.extra = {"lang": self.lang}
        if self.kind == "pocket":
            g.reference_audio = self._ref.tolist()
            g.reference_sample_rate = self._ref_sr
        return g

    def _native_frontend(self) -> bool:
        """Piper voices with phoneme_type != espeak (zh_CN chaowen: pinyin lexicon + FSTs) use sherpa's own frontend."""
        import glob
        import json
        import os
        if not hasattr(self, "_nf"):
            j = glob.glob(os.path.join(self.dir, "*.onnx.json"))
            self._nf = bool(j) and json.load(open(j[0])).get("phoneme_type", "espeak") != "espeak" \
                and os.path.exists(os.path.join(self.dir, "lexicon.txt"))
        return self._nf

    def _gen(self, text: str, callback=None):
        self.espeak_lang = ESPEAK_FIX.get(self.espeak_lang, self.espeak_lang)
        if self.espeak_lang == "en":                       # piper json "en" -> phonemizer needs a variant
            self.espeak_lang = "en-gb" if "en_GB" in self.dir else "en-us"
        if self._native_frontend():
            return self.tts.generate(text, sid=self.sid, speed=1.0, callback=callback)
        if self.kind in ("supertonic", "pocket"):
            g = self._cfg()
            return self.tts.generate(text, g, callback) if callback else self.tts.generate(text, g)
        return super()._gen(text, callback)


E.ENGINES["kokoro-onnx"] = KokoroOnnxML
E.ENGINES["sherpa"] = SherpaML


class Piper15Engine:
    """Piper 1.5 voices from rhasspy/piper-voices (retrained on clean bases: rdh CC0 / hifi_tts_92 CC-BY), run directly
    with onnxruntime. Frontend = piper1-gpl's: espeak-ng IPA per sentence (here via tts_bench's phonemizer), NFD
    codepoints, vowel clusters merged, ids = ^ _ (p _)* $; scales from the voice json (noise 0.5, noise_w 0.333)."""
    name = "piper15"

    def __init__(self, model: str, voice: str = "", threads: int = 4, lang: str = "en", provider: str = "cpu", **_):
        import glob
        import os
        self.dir = model.rstrip("/")
        self.onnx = glob.glob(os.path.join(self.dir, "*.onnx"))[0]
        self.threads, self.lang, self.voice = threads or 4, lang, voice

    def info(self) -> dict:
        import os
        return {"engine": self.name, "model": os.path.basename(self.onnx), "voice": self.voice, "lang": self.lang,
                "threads": self.threads, "provider": "cpu"}

    def load(self) -> None:
        import json
        import onnxruntime as ort
        cfg = json.load(open(self.onnx + ".json"))
        self.sr = cfg["audio"]["sample_rate"]
        self.espeak = ESPEAK_FIX.get(cfg["espeak"]["voice"], cfg["espeak"]["voice"])
        self.idmap = cfg["phoneme_id_map"]
        self.clusters = {tuple(c) for c in cfg.get("vowel_clusters", [])}
        inf = cfg.get("inference", {})
        self.scales = [inf.get("noise_scale", 0.667), inf.get("length_scale", 1.0), inf.get("noise_w", 0.8)]
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        self.sess = ort.InferenceSession(self.onnx, so, providers=["CPUExecutionProvider"])
        self.synth("warm up.")

    def _ids(self, sent: str) -> list[int]:
        import unicodedata
        ph = list(unicodedata.normalize("NFD", E._phonemize(sent, self.espeak)))
        if self.clusters:
            mx, out, i = max(len(c) for c in self.clusters), [], 0
            while i < len(ph):
                for n in range(min(mx, len(ph) - i), 1, -1):
                    if tuple(ph[i:i + n]) in self.clusters:
                        out.append("".join(ph[i:i + n]))
                        i += n
                        break
                else:
                    out.append(ph[i])
                    i += 1
            ph = out
        m = self.idmap
        ids = m["^"] + m["_"]
        for p in ph:
            if p in m:
                ids += m[p] + m["_"]
        return ids + m["$"]

    def synth(self, text: str):
        import re
        import numpy as np
        outs = []
        for s in [x for x in re.split(r"(?<=[.!?])\s+", text) if x.strip()] or [text]:
            ids = np.array([self._ids(s)], np.int64)
            a = self.sess.run(None, {"input": ids, "input_lengths": np.array([ids.shape[1]], np.int64),
                                     "scales": np.array(self.scales, np.float32)})[0]
            outs.append(a.reshape(-1))
        return np.concatenate(outs).astype(np.float32)


E.ENGINES["piper15"] = Piper15Engine
