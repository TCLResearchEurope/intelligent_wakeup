"""Shared runner for the speech-model bundles (owner: devops).

Every bundle directory holds `manifest.json` + a 5-line `run.py` that calls `main(bundle_dir)` here.
The manifest's `runtime.engine` selects the engine; `runtime.config` holds the engine arguments, where a
string starting with "@" is a file inside the bundle's weights dir (comma lists allowed: "@a.fst,@b.fst").

Stable CLI (see deliverables/speech-models/README.md):
  ASR  run.py [--long] [--partials] [--json] [--threads N] [--weights DIR] [--print-markers] in.wav [...]
       run.py --stdin                      # read wav paths from stdin, one per line (stays loaded)
  TTS  run.py [-o out.wav] [--voice V] [--speed S] [--threads N] [--json] [--print-markers] "text"
       run.py --stdin -o outdir/            # one wav per input line
  both run.py --info | --verify             # manifest summary | sha256 of every weight file

Markers (`--print-markers`, on stderr, for scripts/speech/loadtime.py): `READY load_s=…` after the model is
loaded, `TEXT …` / `AUDIO …` per result.  Weights dir: --weights > $SPEECH_BUNDLES_ROOT/<name> > manifest.
Offline by construction: no downloads; HF_HUB_OFFLINE etc. are set before imports.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import wave

for _k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402

SR = 16000


# ----------------------------------------------------------------------------- helpers
def load_manifest(bundle_dir: str) -> dict:
    with open(os.path.join(bundle_dir, "manifest.json")) as f:
        return json.load(f)


def weights_dir(man: dict, override: str | None) -> str:
    if override:
        return override
    root = os.environ.get("SPEECH_BUNDLES_ROOT")
    if root:
        return os.path.join(root, man["name"])
    return man["weights_dir"]


def resolve(v, wdir: str):
    if isinstance(v, str) and v.startswith("@"):
        return ",".join(os.path.join(wdir, p.lstrip("@")) for p in v.split(","))
    if isinstance(v, dict):
        return {k: resolve(x, wdir) for k, x in v.items()}
    if isinstance(v, list):
        return [resolve(x, wdir) for x in v]
    return v


def read_wav(path: str) -> tuple[np.ndarray, int]:
    """16-bit / 32-bit PCM or float WAV -> mono float32 at its own rate."""
    with wave.open(path) as w:
        sw, ch, sr, n = w.getsampwidth(), w.getnchannels(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        a = np.frombuffer(raw, np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        a = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128.0
    else:
        raise ValueError(f"{path}: unsupported sample width {sw}")
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    return a, sr


def resample(a: np.ndarray, sr: int, to: int = SR) -> np.ndarray:
    if sr == to:
        return a
    n = int(round(len(a) * to / sr))
    return np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)


def write_wav(path: str, a: np.ndarray, sr: int) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pcm = (np.clip(a, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def verify(man: dict, wdir: str) -> int:
    bad = 0
    for fe in man.get("files", []):
        p = os.path.join(wdir, fe["path"])
        if not os.path.isfile(p):
            print(f"MISSING {p}")
            bad += 1
            continue
        ok = os.path.getsize(p) == fe["size"] and sha256(p) == fe["sha256"]
        print(f"{'OK  ' if ok else 'BAD '} {fe['path']}")
        bad += not ok
    print(f"verify: {len(man.get('files', []))} files, {bad} problems ({wdir})")
    return 1 if bad else 0


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?…。！？；])\s*", text.strip())
    return [p for p in parts if re.search(r"\w", p)]


def trim_heap() -> None:
    """Return freed glibc heap to the OS (model loading leaves 70-90 MiB of freed temporaries; mlq 04 v2)."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


# ----------------------------------------------------------------------------- ASR
class SherpaOfflineAsr:
    """runtime.config = {"factory": "from_transducer", "args": {...}, "vad": "@silero_vad.onnx",
    "max_segment_s": 30}"""

    def __init__(self, cfg: dict, wdir: str, threads: int, lang: str | None = None):
        import sherpa_onnx
        self.so = sherpa_onnx
        c = resolve(cfg, wdir)
        args = dict(c.get("args", {}))
        lang = lang or c.get("default_lang", "")
        args = {k: (v.replace("{lang}", lang) if isinstance(v, str) else v) for k, v in args.items()}
        args["num_threads"] = threads
        self.rec = getattr(sherpa_onnx.OfflineRecognizer, c["factory"])(**args)
        self.vad_model = c.get("vad")
        self.max_seg = float(c.get("max_segment_s", 30))
        self.threads = threads

    def decode(self, a: np.ndarray) -> str:
        s = self.rec.create_stream()
        s.accept_waveform(SR, a)
        self.rec.decode_stream(s)
        return s.result.text.strip()

    def segments(self, a: np.ndarray):
        """Silero VAD segments, each <= max_segment_s (dictation chunking)."""
        if not self.vad_model:
            step = int(self.max_seg * SR)
            for i in range(0, len(a), step):
                yield i / SR, a[i:i + step]
            return
        vc = self.so.VadModelConfig()
        vc.silero_vad.model = self.vad_model
        vc.silero_vad.threshold = 0.5
        vc.silero_vad.min_silence_duration = 0.4
        vc.silero_vad.min_speech_duration = 0.25
        vc.silero_vad.max_speech_duration = self.max_seg
        vc.silero_vad.window_size = 512
        vc.sample_rate = SR
        vc.num_threads = 1
        vad = self.so.VoiceActivityDetector(vc, buffer_size_in_seconds=self.max_seg * 2 + 10)
        pad = int(0.2 * SR)

        def drain():
            while not vad.empty():
                seg = vad.front
                st = max(0, seg.start - pad)
                en = min(len(a), seg.start + len(seg.samples) + pad)
                vad.pop()
                yield st / SR, a[st:en]

        for i in range(0, len(a), 512):
            vad.accept_waveform(a[i:i + 512])
            yield from drain()
        vad.flush()
        yield from drain()

    def transcribe(self, a: np.ndarray, long: bool, partial_cb=None) -> dict:
        dur = len(a) / SR
        if not long and dur > self.max_seg:
            long = True            # never feed minutes of audio in one go (memory grows with length)
        if not long:
            return {"text": self.decode(a), "segments": None}
        segs, texts = [], []
        for st, chunk in self.segments(a):
            t = self.decode(chunk)
            segs.append({"start": round(st, 2), "end": round(st + len(chunk) / SR, 2), "text": t})
            if t:
                texts.append(t)
                if partial_cb:
                    partial_cb(segs[-1])
        return {"text": " ".join(texts), "segments": segs}


ASR_ENGINES = {"sherpa-offline-asr": SherpaOfflineAsr}


def asr_main(man, wdir, a) -> int:
    eng_cls = ASR_ENGINES[man["runtime"]["engine"]]
    t0 = time.monotonic()
    eng = eng_cls(man["runtime"]["config"], wdir, a.threads, a.lang)
    trim_heap()
    load_s = time.monotonic() - t0
    if a.print_markers:
        print(f"READY load_s={load_s:.3f}", file=sys.stderr, flush=True)

    def one(path):
        audio, sr = read_wav(path)
        audio = resample(audio, sr)
        t1 = time.monotonic()
        cb = None
        if a.partials:
            def cb(seg):
                print(f"PARTIAL [{seg['start']:.2f}-{seg['end']:.2f}] {seg['text']}", file=sys.stderr, flush=True)
        r = eng.transcribe(audio, a.long, cb)
        dt = time.monotonic() - t1
        dur = len(audio) / SR
        if a.json:
            print(json.dumps({"file": path, "text": r["text"], "audio_s": round(dur, 3), "decode_s": round(dt, 4),
                              "rtf": round(dt / dur, 4) if dur else None, "segments": r["segments"]},
                             ensure_ascii=False), flush=True)
        else:
            print(r["text"], flush=True)
        if a.print_markers:
            print(f"TEXT decode_s={dt:.4f} audio_s={dur:.2f}", file=sys.stderr, flush=True)

    rc = 0
    srcs = a.inputs if not a.stdin else (ln.strip() for ln in sys.stdin)
    for p in srcs:
        if not p:
            continue
        try:
            one(p)
        except Exception as e:  # keep serving in --stdin mode
            print(f"ERROR {p}: {e}", file=sys.stderr, flush=True)
            rc = 1
    return rc


# ----------------------------------------------------------------------------- TTS
_ESPEAK_READY = False


def espeak_ipa(text: str, voice: str) -> str:
    """espeak-ng IPA via phonemizer + the espeak-ng library/data shipped by espeakng-loader (= piper_phonemize IPA)."""
    global _ESPEAK_READY
    from phonemizer import phonemize
    if not _ESPEAK_READY:
        import espeakng_loader
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        _ESPEAK_READY = True
    return phonemize(text, language=voice, backend="espeak", preserve_punctuation=True, with_stress=True, njobs=1).strip()


_LATIN_RUN = re.compile(r"[A-Za-z][A-Za-z' .-]*[A-Za-z]|[A-Za-z]")


class KokoroOnnxTts:
    """runtime.config = {"model": "@model.onnx", "voices": "@voices.bin", "voice": "af_heart", "lang": "en-us",
    "graph_optimization": "disable_all" (for pre-optimised optext files),
    "g2p": "espeak" (default) | "misaki-zh" (jieba+pypinyin ZH G2P, Latin runs via espeak en-us)}"""

    def __init__(self, cfg: dict, wdir: str, threads: int):
        import onnxruntime as ort
        from kokoro_onnx import Kokoro
        c = resolve(cfg, wdir)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        if c.get("graph_optimization") == "disable_all":   # file is already ORT-optimised (optext): load as is
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(c["model"], so, providers=["CPUExecutionProvider"])
        self.k = Kokoro.from_session(sess, c["voices"])
        self.voice, self.lang = c.get("voice", "af_heart"), c.get("lang", "en-us")
        self.zh = None
        if c.get("g2p") == "misaki-zh":
            from misaki import zh
            self.zh = zh.ZHG2P()

    def _zh_phonemes(self, text: str) -> str:
        out, pos = [], 0
        for m in _LATIN_RUN.finditer(text):
            if m.start() > pos:
                out.append(self.zh(text[pos:m.start()])[0])
            out.append(" " + self.k.tokenizer.phonemize(m.group(0), "en-us") + " ")
            pos = m.end()
        if pos < len(text):
            out.append(self.zh(text[pos:])[0])
        return "".join(out).strip()

    def synth(self, text: str, voice: str | None, speed: float) -> tuple[np.ndarray, int]:
        if self.zh is not None:
            return self.k.create(self._zh_phonemes(text), voice=voice or self.voice, speed=speed, is_phonemes=True)
        return self.k.create(text, voice=voice or self.voice, speed=speed, lang=self.lang)


class SherpaOfflineTts:
    """runtime.config = {"model": {"kokoro": {"model": "@model.onnx", ...}}, "rule_fsts": "@a.fst",
    "sid": 0, "espeak_voice": "de"}  (kinds: kokoro, vits, matcha, kitten, ...). sherpa-onnx 2.x has no built-in
    espeak: with "espeak_voice" (Piper / Kitten) the phonemes are computed by espeak-ng (phonemizer) and passed in."""

    def __init__(self, cfg: dict, wdir: str, threads: int):
        import sherpa_onnx as so
        c = resolve(cfg, wdir)
        mc = so.OfflineTtsModelConfig()
        for kind, args in c["model"].items():
            sub = getattr(so, f"OfflineTts{kind.capitalize()}ModelConfig")()
            for k, v in args.items():
                setattr(sub, k, v)
            setattr(mc, kind, sub)
        mc.num_threads = threads
        mc.provider = "cpu"
        tc = so.OfflineTtsConfig(model=mc, rule_fsts=c.get("rule_fsts", ""), rule_fars=c.get("rule_fars", ""),
                                 max_num_sentences=1)
        self.tts = so.OfflineTts(tc)
        self.sid = int(c.get("sid", 0))
        self.voices = c.get("voices_by_name", {})
        self.espeak_voice = c.get("espeak_voice", "")

    def synth(self, text: str, voice: str | None, speed: float) -> tuple[np.ndarray, int]:
        sid = self.sid if voice is None else int(self.voices.get(voice, voice))
        if self.espeak_voice:
            import sherpa_onnx as so
            gc_ = so.GenerationConfig()
            gc_.sid, gc_.speed = sid, speed
            gc_.phoneme_codepoints = [[ord(ch) for ch in espeak_ipa(text, self.espeak_voice)]]
            g = self.tts.generate(text, gc_)
        else:
            g = self.tts.generate(text, sid=sid, speed=speed)
        return np.asarray(g.samples, np.float32), g.sample_rate


class KittenmlTts:
    """KittenTTS 2 via the `kittenml` package (ONNX backend, int8 weights, espeak-ng G2P for de/fr).
    runtime.config = {"model_dir": "@.", "voice": "Anna"}  (the voice selects the language)"""

    def __init__(self, cfg: dict, wdir: str, threads: int):
        from kittenml import KittenTTS
        c = resolve(cfg, wdir)
        self.m = KittenTTS(c.get("model_dir", wdir))
        self.m.threads = threads            # ORT sessions are created lazily from .threads
        self.voice = c.get("voice")
        self.sr = int(c.get("sample_rate", 24000))
        self.m.generate("Hallo." if c.get("lang") == "de" else "Bonjour." if c.get("lang") == "fr" else "Hello.",
                        voice=self.voice)    # build the session + voice pack now, not on the first request

    def synth(self, text: str, voice: str | None, speed: float) -> tuple[np.ndarray, int]:
        a = self.m.generate(text, voice=voice or self.voice, speed=speed)
        return np.asarray(a, np.float32).reshape(-1), self.sr


class Piper15Tts:
    """Piper 1.5 voices (rhasspy/piper-voices retrains) run directly with onnxruntime; sherpa-onnx cannot merge their
    vowel clusters. Frontend as piper1: espeak-ng IPA per sentence, NFD, vowel clusters merged, ids ^ _ (p _)* $.
    runtime.config = {"model": "@xx_XX-name-medium.onnx"}  (voice json = model + ".json"). Port of tts' Piper15Engine."""
    ESPEAK_FIX = {"fr": "fr-fr", "en": "en-us"}

    def __init__(self, cfg: dict, wdir: str, threads: int):
        import onnxruntime as ort
        c = resolve(cfg, wdir)
        vc = json.load(open(c["model"] + ".json"))
        self.sr = vc["audio"]["sample_rate"]
        ev = vc["espeak"]["voice"]
        self.espeak = c.get("espeak_voice") or self.ESPEAK_FIX.get(ev, ev)
        self.idmap = vc["phoneme_id_map"]
        self.clusters = {tuple(x) for x in vc.get("vowel_clusters", [])}
        inf = vc.get("inference", {})
        self.noise, self.length, self.noise_w = inf.get("noise_scale", 0.667), inf.get("length_scale", 1.0), inf.get("noise_w", 0.8)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(c["model"], so, providers=["CPUExecutionProvider"])
        self.synth("warm up.", None, 1.0)

    def _ids(self, sent: str) -> list[int]:
        import unicodedata
        ph = list(unicodedata.normalize("NFD", espeak_ipa(sent, self.espeak)))
        if self.clusters:
            mx, out, i = max(len(x) for x in self.clusters), [], 0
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
        for p_ in ph:
            if p_ in m:
                ids += m[p_] + m["_"]
        return ids + m["$"]

    def synth(self, text: str, voice: str | None, speed: float) -> tuple[np.ndarray, int]:
        outs = []
        for sent in _sentences(text) or [text]:
            ids = np.array([self._ids(sent)], np.int64)
            a = self.sess.run(None, {"input": ids, "input_lengths": np.array([ids.shape[1]], np.int64),
                                     "scales": np.array([self.noise, self.length / speed, self.noise_w], np.float32)})[0]
            outs.append(a.reshape(-1))
        return np.concatenate(outs).astype(np.float32), self.sr


TTS_ENGINES = {"kokoro-onnx": KokoroOnnxTts, "sherpa-offline-tts": SherpaOfflineTts,
               "kittenml": KittenmlTts, "piper15": Piper15Tts}


def tts_main(man, wdir, a) -> int:
    t0 = time.monotonic()
    eng = TTS_ENGINES[man["runtime"]["engine"]](man["runtime"]["config"], wdir, a.threads)
    trim_heap()
    load_s = time.monotonic() - t0
    if a.print_markers:
        print(f"READY load_s={load_s:.3f}", file=sys.stderr, flush=True)

    def one(text, out):
        t1 = time.monotonic()
        ttfa, chunks, sr = None, [], 24000
        pieces = _sentences(text) if a.sentences else [text]
        for piece in pieces:     # sentence by sentence: first audio is ready after the first sentence
            audio, sr = eng.synth(piece, a.voice, a.speed)
            chunks.append(audio)
            if ttfa is None:
                ttfa = time.monotonic() - t1
        audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
        dt = time.monotonic() - t1
        write_wav(out, audio, sr)
        dur = len(audio) / sr
        info = {"out": out, "text": text, "audio_s": round(dur, 3), "ttfa_s": round(ttfa or dt, 4),
                "synth_s": round(dt, 4), "rtf": round(dt / dur, 4) if dur else None, "sample_rate": sr}
        if a.json:
            print(json.dumps(info, ensure_ascii=False), flush=True)
        else:
            print(out, flush=True)
        if a.print_markers:
            print(f"AUDIO ttfa_s={info['ttfa_s']} synth_s={dt:.4f} audio_s={dur:.2f}", file=sys.stderr, flush=True)

    rc = 0
    if a.stdin:
        outdir = a.output or "."
        for i, ln in enumerate(sys.stdin):
            ln = ln.strip()
            if not ln:
                continue
            try:
                one(ln, os.path.join(outdir, f"{i:04d}.wav"))
            except Exception as e:
                print(f"ERROR line {i}: {e}", file=sys.stderr, flush=True)
                rc = 1
    else:
        one(" ".join(a.inputs), a.output or "out.wav")
    return rc


# ----------------------------------------------------------------------------- CLI
def main(bundle_dir: str) -> int:
    man = load_manifest(bundle_dir)
    task = man["task"]
    ap = argparse.ArgumentParser(prog=f"{man['name']}/run.py",
                                 description=f"{man['task'].upper()} {man['language']} — {man['model']} ({man['quant']})")
    ap.add_argument("inputs", nargs="*", help="wav files (ASR) or text (TTS)")
    ap.add_argument("--threads", type=int, default=man.get("recommended_threads", 4))
    ap.add_argument("--weights", help="weights dir (default $SPEECH_BUNDLES_ROOT/<name> or manifest weights_dir)")
    ap.add_argument("--stdin", action="store_true", help="read inputs line by line from stdin; model stays loaded")
    ap.add_argument("--json", action="store_true", help="one JSON object per result with timings")
    ap.add_argument("--print-markers", action="store_true", help="READY/TEXT/AUDIO markers on stderr")
    ap.add_argument("--info", action="store_true", help="print the manifest summary and exit")
    ap.add_argument("--verify", action="store_true", help="check sha256 + size of every weight file and exit")
    if task == "asr":
        ap.add_argument("--lang", help="language code for models that need it (manifest runtime.config.default_lang); "
                        "ignored by models with built-in language ID")
        ap.add_argument("--long", action="store_true", help="dictation: VAD-chunk long audio (auto above max_segment_s)")
        ap.add_argument("--partials", action="store_true", help="with --long: print each chunk on stderr as it is done")
    else:
        ap.add_argument("-o", "--output", help="output wav (or dir with --stdin)")
        ap.add_argument("--voice", help="voice name / speaker id (default from manifest)")
        ap.add_argument("--speed", type=float, default=1.0)
        ap.add_argument("--no-sentences", dest="sentences", action="store_false",
                        help="synthesize the whole text in one call (default: sentence by sentence)")
    a = ap.parse_args()
    wdir = weights_dir(man, a.weights)
    if a.info:
        keep = {k: man[k] for k in ("name", "task", "language", "model", "quant", "licence", "runtime",
                                    "recommended_threads", "metrics") if k in man}
        keep["weights_dir"] = wdir
        keep["size_mib"] = round(sum(f["size"] for f in man.get("files", [])) / 2**20, 1)
        print(json.dumps(keep, indent=1, ensure_ascii=False))
        return 0
    if a.verify:
        return verify(man, wdir)
    if not a.inputs and not a.stdin:
        ap.error("no input (give wav files / text, or --stdin)")
    if not os.path.isdir(wdir):
        print(f"weights dir not found: {wdir} (use --weights or SPEECH_BUNDLES_ROOT)", file=sys.stderr)
        return 2
    return asr_main(man, wdir, a) if task == "asr" else tts_main(man, wdir, a)
