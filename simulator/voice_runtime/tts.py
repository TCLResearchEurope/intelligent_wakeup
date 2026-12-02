"""Fast CPU TTS for the cascade mode: Kokoro-82M v1.0 via kokoro-onnx (espeak-ng G2P).

sherpa-onnx 2.x also runs Kokoro but requires a lexicon and silently drops out-of-lexicon
words (plurals, names: "degrees", "Krakow"); kokoro-onnx phonemizes everything via espeak-ng.
Measured on the 395 CPU: ~190 ms for a short sentence, RTF ~0.11-0.17, 24 kHz output.

Chinese: espeak's cmn G2P is nearly unintelligible with Kokoro (SenseVoice round-trip CER 0.54
on 10 reply sentences); misaki's ZH G2P (jieba + pypinyin) gives CER 0.14 (mostly digit vs.
hanzi spelling). Pieces containing CJK use misaki + a zf_/zm_ voice; Latin runs inside them
(code-switching) are phonemized by espeak en-us.
"""
from __future__ import annotations

import asyncio
import logging
import re

import numpy as np

from .config import TtsConfig

log = logging.getLogger(__name__)

_MD = re.compile(r"(\*\*|__|`+|^#+\s*|^\s*[-*•]\s+|\[(.*?)\]\(.*?\))", re.M)
_SENT_END = re.compile(r"([.!?…]+[\"')\]]*)(\s+|$)|[。！？；]+[”’」』）\"')]*|\n+")
_SOFT = re.compile(r"[,;:—–]\s|[，、：]")
CJK = re.compile(r"[㐀-鿿豈-﫿]")
_LATIN_RUN = re.compile(r"[A-Za-z][A-Za-z' .-]*[A-Za-z]|[A-Za-z]")


_UNITS = [  # spoken forms for symbols the G2P reads literally ("°C" -> "degrees C")
    (re.compile(r"(-?\d+(?:[.,]\d+)?)\s*°\s*C\b"), r"\1 degrees Celsius"),
    (re.compile(r"(-?\d+(?:[.,]\d+)?)\s*°\s*F\b"), r"\1 degrees Fahrenheit"),
    (re.compile(r"(\d)\s*°"), r"\1 degrees"),
    (re.compile(r"\bkm/h\b"), "kilometers per hour"),
    (re.compile(r"\bmph\b"), "miles per hour"),
    (re.compile(r"\bm/s\b"), "meters per second"),
    (re.compile(r"(\d)\s*%"), r"\1 percent"),
    (re.compile(r"\s*&\s*"), " and "),
    (re.compile(r"(\d)\s*[–-]\s*(\d)"), r"\1 to \2"),
    # espeak reads "$40" as "dollar forty", "3 mm" as "three em em", "12/03/2026" with "slash"
    (re.compile(r"([$€£])\s?(\d+(?:[.,]\d+)*)(\s?(?:million|billion|thousand))?"),
     lambda m: f"{m.group(2)}{m.group(3) or ''} {_CUR[m.group(1)]}"),
    (re.compile(r"(\d)\s?(mm|cm|km|kg|mg|ml|kWh|GB|MB)\b"), lambda m: f"{m.group(1)} {_UNIT_WORDS[m.group(2)]}"),
    (re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b"), lambda m: _date(m)),
]
_CUR = {"$": "dollars", "€": "euros", "£": "pounds"}
_UNIT_WORDS = {"mm": "millimeters", "cm": "centimeters", "km": "kilometers", "kg": "kilograms",
               "mg": "milligrams", "ml": "milliliters", "kWh": "kilowatt hours", "GB": "gigabytes",
               "MB": "megabytes"}
_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
           "October", "November", "December"]


def _date(m: re.Match) -> str:
    """dd/mm/yyyy -> "March 12, 2026"; read as mm/dd/yyyy only when the second field cannot be a month."""
    a, b, y = int(m.group(1)), int(m.group(2)), m.group(3)
    day, mon = (a, b) if b <= 12 else (b, a)     # day-first unless impossible
    if not (1 <= mon <= 12 and 1 <= day <= 31):
        return m.group(0)
    return f"{_MONTHS[mon - 1]} {day}, {y}"
_UNITS_ZH = [  # the same inside Chinese text (misaki reads digits and "80%" itself)
    (re.compile(r"(?<![\d.])-(\d+(?:[.,]\d+)?)(?=\s*°)"), r"零下\1"),
    (re.compile(r"(-?\d+(?:[.,]\d+)?)\s*°\s*C(?![A-Za-z])"), r"\1摄氏度"),
    (re.compile(r"(-?\d+(?:[.,]\d+)?)\s*°\s*F(?![A-Za-z])"), r"\1华氏度"),
    (re.compile(r"(\d)\s*°"), r"\1度"),
    (re.compile(r"\s*km/h\b"), "公里每小时"),
    (re.compile(r"\s*m/s\b"), "米每秒"),
    (re.compile(r"(\d)\s*[–~-]\s*(\d)"), r"\1到\2"),
]


def clean_for_speech(text: str) -> str:
    text = _MD.sub(lambda m: m.group(2) or "", text)
    for pat, rep in (_UNITS_ZH if CJK.search(text) else _UNITS):
        text = pat.sub(rep, text)
    return re.sub(r"\s+", " ", text).strip()


def _weight(s: str) -> int:
    """Speech length in 'latin characters': a CJK character takes about as long as 3."""
    return len(s) + 2 * len(CJK.findall(s))


class SentenceChunker:
    """Cuts a streamed reply into speakable pieces as early as is sensible: at sentence ends,
    at a clause break once `soft_chars` have accumulated, or at a space past `hard_chars`.
    Chinese punctuation counts too, and a CJK character weighs as 3 characters."""

    def __init__(self, soft_chars: int = 60, hard_chars: int = 160):
        self.buf = ""
        self.soft, self.hard = soft_chars, hard_chars
        self.first = True

    def feed(self, delta: str) -> list[str]:
        self.buf += delta
        out = []
        while True:
            cut = None
            w = _weight(self.buf)
            m = _SENT_END.search(self.buf)
            if m and m.end() < len(self.buf):          # need a char after it: "3.5" is not an end
                cut = m.end()
            elif w >= (self.soft // 2 if self.first else self.soft):
                soft = [x.end() for x in _SOFT.finditer(self.buf)]
                if soft:
                    cut = soft[-1]
                elif w >= self.hard:
                    i, acc = 0, 0
                    while i < len(self.buf) and acc < self.hard:
                        acc += 3 if CJK.match(self.buf[i]) else 1
                        i += 1
                    cut = self.buf.rfind(" ", 0, i) + 1 or i
            if cut is None:
                break
            piece, self.buf = self.buf[:cut], self.buf[cut:]
            piece = clean_for_speech(piece)
            if re.search(r"\w", piece):
                out.append(piece)
                self.first = False
        return out

    def flush(self) -> list[str]:
        piece, self.buf = clean_for_speech(self.buf), ""
        return [piece] if re.search(r"\w", piece) else []


class KokoroTts:
    SR = 24000

    def __init__(self, cfg: TtsConfig):
        import onnxruntime as ort
        from kokoro_onnx import Kokoro
        self.cfg = cfg
        # Uncapped, ORT uses every core (~3000% CPU) for ~10% lower latency (asr's bench: 4 threads
        # TTFA p50 338 ms vs 384 ms uncapped) -- and steals memory bandwidth from the LLM.
        so = ort.SessionOptions()
        so.intra_op_num_threads = cfg.threads
        so.inter_op_num_threads = 1
        self.k = Kokoro.from_session(ort.InferenceSession(cfg.model, so, providers=["CPUExecutionProvider"]),
                                     cfg.voices)
        self.k.create("warm up.", voice=cfg.voice, lang=cfg.lang)
        try:
            from misaki import zh
            self._zh = zh.ZHG2P()
            self._zh("预热")
        except Exception as e:      # optional dependency: fall back to espeak cmn
            log.warning("misaki ZH G2P unavailable (%s); Chinese uses espeak cmn", e)
            self._zh = None
        self._cache: dict[str, np.ndarray] = {}
        for f in (cfg.tool_filler, cfg.tool_filler_zh):
            if f:
                self._cache[f] = self._synth(f)

    def _zh_phonemes(self, text: str) -> str:
        """misaki for the CJK parts, espeak en-us for Latin runs (code-switching)."""
        out, pos = [], 0
        for m in _LATIN_RUN.finditer(text):
            if m.start() > pos:
                out.append(self._zh(text[pos:m.start()])[0])
            out.append(" " + self.k.tokenizer.phonemize(m.group(0), "en-us") + " ")
            pos = m.end()
        if pos < len(text):
            out.append(self._zh(text[pos:])[0])
        return re.sub(r"\s+", " ", "".join(out)).strip()

    def _synth(self, text: str) -> np.ndarray:
        if CJK.search(text):
            if self._zh is not None:
                audio, sr = self.k.create(self._zh_phonemes(text), voice=self.cfg.voice_zh,
                                          speed=self.cfg.speed, is_phonemes=True)
            else:
                audio, sr = self.k.create(text, voice=self.cfg.voice_zh, speed=self.cfg.speed, lang="cmn")
        else:
            audio, sr = self.k.create(text, voice=self.cfg.voice, speed=self.cfg.speed, lang=self.cfg.lang)
        assert sr == self.SR, sr
        return np.asarray(audio, dtype=np.float32)

    async def synth(self, text: str) -> np.ndarray:
        if text in self._cache:
            return self._cache[text]
        return await asyncio.to_thread(self._synth, text)
