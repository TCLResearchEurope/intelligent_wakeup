"""
This code was developed by TCL Research Europe.

Text preparation for the TTS (Kokoro EN bundle,
deliverables/speech-models/tts-en-kokoro-82m-v1.0-int8).

The streamed LLM reply is cut into speakable pieces (SentenceChunker) so the first sentence is
synthesized while the LLM keeps writing, and symbols the G2P would read literally are spelled out
(clean_for_speech: markdown, units, currencies, dates).
"""
from __future__ import annotations

import re

_MD = re.compile(r"(\*\*|__|`+|^#+\s*|^\s*[-*•]\s+|\[(.*?)\]\(.*?\))", re.M)
_SENT_END = re.compile(r"([.!?…]+[\"')\]]*)(\s+|$)|\n+")
_SOFT = re.compile(r"[,;:—–]\s")


_CUR = {"$": "dollars", "€": "euros", "£": "pounds"}
_UNIT_WORDS = {
    "mm": "millimeters",
    "cm": "centimeters",
    "km": "kilometers",
    "kg": "kilograms",
    "mg": "milligrams",
    "ml": "milliliters",
    "kWh": "kilowatt hours",
    "GB": "gigabytes",
    "MB": "megabytes",
}
_MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def _date(m: re.Match) -> str:
    """dd/mm/yyyy -> "March 12, 2026"; read as mm/dd/yyyy only when the second field cannot be a
    month."""
    a, b, y = int(m.group(1)), int(m.group(2)), m.group(3)
    day, mon = (a, b) if b <= 12 else (b, a)  # day-first unless impossible
    if not (1 <= mon <= 12 and 1 <= day <= 31):
        return m.group(0)
    return f"{_MONTHS[mon - 1]} {day}, {y}"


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
    (
        re.compile(r"([$€£])\s?(\d+(?:[.,]\d+)*)(\s?(?:million|billion|thousand))?"),
        lambda m: f"{m.group(2)}{m.group(3) or ''} {_CUR[m.group(1)]}",
    ),
    (
        re.compile(r"(\d)\s?(mm|cm|km|kg|mg|ml|kWh|GB|MB)\b"),
        lambda m: f"{m.group(1)} {_UNIT_WORDS[m.group(2)]}",
    ),
    (re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b"), _date),
]


def clean_for_speech(text: str) -> str:
    """Strip markdown and spell out units, currencies and dates so the G2P reads them naturally.

    Args:
        text: Raw reply text, possibly with markdown, symbols and numeric dates.

    Returns:
        The speakable text with whitespace collapsed to single spaces and trimmed.
    """
    text = _MD.sub(lambda m: m.group(2) or "", text)
    for pat, rep in _UNITS:
        text = pat.sub(rep, text)
    return re.sub(r"\s+", " ", text).strip()


class SentenceChunker:
    """Cuts a streamed reply into speakable pieces as early as is sensible: at sentence ends,
    at a clause break once `soft_chars` have accumulated, or at a space past `hard_chars`.
    """

    def __init__(self, soft_chars: int = 60, hard_chars: int = 160):
        self.buf = ""
        self.soft, self.hard = soft_chars, hard_chars
        self.first = True

    def feed(self, delta: str) -> list[str]:
        """Append a streamed delta and cut off every piece that is ready to be spoken.

        Args:
            delta: The next chunk of the streamed LLM reply.

        Returns:
            The cleaned pieces cut in this call (only those containing a word character); the rest
            stays buffered.
        """
        self.buf += delta
        out = []
        while True:
            cut = None
            w = len(self.buf)
            m = _SENT_END.search(self.buf)
            if m and m.end() < len(
                self.buf
            ):  # need a char after it: "3.5" is not an end
                cut = m.end()
            elif w >= (self.soft // 2 if self.first else self.soft):
                soft = [x.end() for x in _SOFT.finditer(self.buf)]
                if soft:
                    cut = soft[-1]
                elif w >= self.hard:
                    cut = self.buf.rfind(" ", 0, self.hard) + 1 or self.hard
            if cut is None:
                break
            piece, self.buf = self.buf[:cut], self.buf[cut:]
            piece = clean_for_speech(piece)
            if re.search(r"\w", piece):
                out.append(piece)
                self.first = False
        return out

    def flush(self) -> list[str]:
        """Clean and return whatever is left in the buffer, emptying it.

        Returns:
            A one-element list with the cleaned remainder, or an empty list if it has no word
            character.
        """
        piece, self.buf = clean_for_speech(self.buf), ""
        return [piece] if re.search(r"\w", piece) else []
