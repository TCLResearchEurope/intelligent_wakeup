"""Phase-2 TTS candidates (owner: tts). voices: lang -> voice name, or {"model": dir, "voice": ...} when the
language uses its own model dir. `files` = extra paths to evict for a cold start (model dir is always included)."""
T = "/srv/llm/models/tts"
S = f"{T}/sherpa"
P = f"{T}/p2"

RT_ASR = {   # round-trip ASR per language (phase 1: Parakeet v2 EN, Paraformer ZH; DE/FR: Parakeet-TDT v3)
    "en": "/srv/llm/models/asr/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
    "zh": "/srv/llm/models/asr/sherpa/sherpa-onnx-paraformer-zh-int8-2025-10-07",
    "de": "/srv/llm/models/asr/sherpa/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
    "fr": "/srv/llm/models/asr/sherpa/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
}


def piper(name):
    return {"model": f"{P}/vits-piper-{name}"}


CANDS = {
    # Kokoro-82M v1.0 via kokoro-onnx (espeak-ng G2P): EN + FR (ff_siwis); fp32 and mlq's int8-dynamic
    "kokoro-onnx": {"engine": "kokoro-onnx", "model": f"{T}/kokoro-onnx/kokoro-v1.0.onnx",
                    "voices": {"en": "af_heart", "fr": "ff_siwis"}},
    "kokoro-onnx-int8": {"engine": "kokoro-onnx", "model": f"{T}/kokoro-v1.0-variants/model_quantized.onnx",
                         "voices": {"en": "af_heart", "fr": "ff_siwis"}},
    # Kokoro multi-lang v1.1 (sherpa, lexicon frontend): ZH (+EN)
    "kokoro11": {"engine": "sherpa", "model": f"{S}/kokoro-multi-lang-v1_1", "voices": {"zh": "zf_001", "en": "af_maple"}},
    "kokoro11-int8": {"engine": "sherpa", "model": f"{S}/kokoro-int8-multi-lang-v1_1", "voices": {"zh": "zf_001"}},
    # MeloTTS (sherpa VITS)
    "melo-zh": {"engine": "sherpa", "model": f"{S}/vits-melo-tts-zh_en", "voices": {"zh": ""}},
    "melo-zh-int8": {"engine": "sherpa", "model": "/srv/llm/models/melotts/vits-melo-tts-zh_en-int8", "voices": {"zh": ""}},
    "melo-en": {"engine": "sherpa", "model": f"{P}/vits-melo-tts-en", "voices": {"en": ""}},
    # Matcha (icefall)
    "matcha-zh-en": {"engine": "sherpa", "model": f"{S}/matcha-icefall-zh-en", "voices": {"zh": ""},
                     "files": [f"{S}/vocos-16khz-univ.onnx"]},
    "matcha-zh-baker": {"engine": "sherpa", "model": f"{P}/matcha-icefall-zh-baker", "voices": {"zh": ""},
                        "files": [f"{S}/vocos-22khz-univ.onnx"]},
    "matcha-en-ljs": {"engine": "sherpa", "model": f"{P}/matcha-icefall-en_US-ljspeech", "voices": {"en": ""},
                      "files": [f"{S}/vocos-22khz-univ.onnx"]},
    # Kitten (EN)
    "kitten-nano": {"engine": "sherpa", "model": f"{P}/kitten-nano-en-v0_8-fp32", "voices": {"en": ""}},
    "kitten-micro": {"engine": "sherpa", "model": f"{P}/kitten-micro-en-v0_8", "voices": {"en": ""}},
    "kitten-mini": {"engine": "sherpa", "model": f"{P}/kitten-mini-en-v0_8", "voices": {"en": ""}},
    # Supertonic-3 int8 (31 langs, no zh; model OpenRAIL-M -> flagged)
    "supertonic3": {"engine": "sherpa", "model": f"{S}/sherpa-onnx-supertonic-3-tts-int8-2026-05-11",
                    "voices": {"en": "", "de": "", "fr": ""}},
    # Piper voices (sherpa VITS, espeak phonemes from tts_bench's phonemizer)
    "piper-en-lessac": {"engine": "sherpa", "model": "", "voices": {"en": {"model": f"{S}/vits-piper-en_US-lessac-medium"}}},
    "piper-en-ljspeech": {"engine": "sherpa", "model": "", "voices": {"en": piper("en_US-ljspeech-medium")}},
    "piper-en-ljspeech-high": {"engine": "sherpa", "model": "", "voices": {"en": piper("en_US-ljspeech-high")}},
    "piper-en-amy": {"engine": "sherpa", "model": "", "voices": {"en": piper("en_US-amy-medium")}},
    "piper-en-hfc_female": {"engine": "sherpa", "model": "", "voices": {"en": piper("en_US-hfc_female-medium")}},
    "piper-en-joe": {"engine": "sherpa", "model": "", "voices": {"en": piper("en_US-joe-medium")}},
    "piper-en-joe-int8": {"engine": "sherpa", "model": "", "voices": {"en": piper("en_US-joe-medium-int8")}},
    "piper-en-kristin": {"engine": "sherpa", "model": "", "voices": {"en": piper("en_US-kristin-medium")}},
    "piper-en-cori": {"engine": "sherpa", "model": "", "voices": {"en": piper("en_GB-cori-medium")}},
    "coqui-de-css10": {"engine": "sherpa", "model": "", "voices": {"de": {"model": f"{P}/vits-coqui-de-css10"}}},
    "coqui-fr-css10": {"engine": "sherpa", "model": "", "voices": {"fr": {"model": f"{P}/vits-coqui-fr-css10"}}},
    # Piper 1.5 retrained voices (HF rhasspy/piper-voices, clean bases rdh CC0 / hifi_tts_92 CC-BY), run by engines2.Piper15Engine
    "piper15-de-thorsten": {"engine": "piper15", "model": f"{P}/piper15-de_DE-thorsten-medium", "voices": {"de": ""}},
    "piper15-de-kerstin": {"engine": "piper15", "model": f"{P}/piper15-de_DE-kerstin-medium", "voices": {"de": ""}},
    "piper15-fr-siwis": {"engine": "piper15", "model": f"{P}/piper15-fr_FR-siwis-medium", "voices": {"fr": ""}},
    "piper15-en-joe": {"engine": "piper15", "model": f"{P}/piper15-en_US-joe-medium", "voices": {"en": ""}},
    "piper-de-thorsten": {"engine": "sherpa", "model": "", "voices": {"de": piper("de_DE-thorsten-medium")}},
    "piper-de-thorsten-int8": {"engine": "sherpa", "model": "", "voices": {"de": piper("de_DE-thorsten-medium-int8")}},
    "piper-de-thorsten-high": {"engine": "sherpa", "model": "", "voices": {"de": piper("de_DE-thorsten-high")}},
    "piper-de-kerstin": {"engine": "sherpa", "model": "", "voices": {"de": piper("de_DE-kerstin-low")}},
    "piper-de-ramona": {"engine": "sherpa", "model": "", "voices": {"de": piper("de_DE-ramona-low")}},
    "piper-de-karlsson": {"engine": "sherpa", "model": "", "voices": {"de": piper("de_DE-karlsson-low")}},
    "piper-de-pavoque": {"engine": "sherpa", "model": "", "voices": {"de": piper("de_DE-pavoque-low")}},
    "piper-de-eva_k": {"engine": "sherpa", "model": "", "voices": {"de": piper("de_DE-eva_k-x_low")}},
    "piper-de-dii": {"engine": "sherpa", "model": "", "voices": {"de": piper("de_DE-dii-high")}},
    "piper-de-miro": {"engine": "sherpa", "model": "", "voices": {"de": piper("de_DE-miro-high")}},
    "piper-fr-siwis": {"engine": "sherpa", "model": "", "voices": {"fr": piper("fr_FR-siwis-medium")}},
    "piper-fr-siwis-int8": {"engine": "sherpa", "model": "", "voices": {"fr": piper("fr_FR-siwis-medium-int8")}},
    "piper-fr-siwis-low": {"engine": "sherpa", "model": "", "voices": {"fr": piper("fr_FR-siwis-low")}},
    "piper-fr-upmc": {"engine": "sherpa", "model": "", "voices": {"fr": piper("fr_FR-upmc-medium")}},
    "piper-fr-tom": {"engine": "sherpa", "model": "", "voices": {"fr": piper("fr_FR-tom-medium")}},
    "piper-fr-gilles": {"engine": "sherpa", "model": "", "voices": {"fr": piper("fr_FR-gilles-low")}},
    "piper-fr-miro": {"engine": "sherpa", "model": "", "voices": {"fr": piper("fr_FR-miro-high")}},
    "piper-fr-tjiho": {"engine": "sherpa", "model": "", "voices": {"fr": piper("fr_FR-tjiho-model1")}},
    "piper-zh-huayan": {"engine": "sherpa", "model": "", "voices": {"zh": {"model": f"{S}/vits-piper-zh_CN-huayan-medium"}}},
    "piper-zh-chaowen": {"engine": "sherpa", "model": "", "voices": {"zh": piper("zh_CN-chaowen-medium")}},
    "piper-zh-chaowen-int8": {"engine": "sherpa", "model": "", "voices": {"zh": piper("zh_CN-chaowen-medium-int8")}},
    "piper-zh-xiao_ya": {"engine": "sherpa", "model": "", "voices": {"zh": piper("zh_CN-xiao_ya-medium")}},
}


def model_paths(cand: str, lang: str) -> list[str]:
    """Files/dirs that make up the model (for size on disk and page-cache eviction)."""
    import os
    c = CANDS[cand]
    v = c["voices"][lang]
    m = v["model"] if isinstance(v, dict) else c["model"]
    paths = [m] + c.get("files", [])
    if c["engine"] == "kokoro-onnx":
        paths.append(os.path.join(os.path.dirname(m), "voices-v1.0.bin"))
    return paths
