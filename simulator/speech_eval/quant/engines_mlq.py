"""Extra ASR engines for mlq's quantization / device-placement sweeps.

They plug into asr's harness (aibox-speech-bench `asr_bench`) so every number goes through the same
corpora, VAD path, scoring and resource sampler as the other reports. Registered by
speech_eval/quant/asr_run.py; options come from the usual `--model/--threads/--provider/--lang`.

  tcpp   any offline transcribe.cpp GGUF (Parakeet / Whisper / SenseVoice / Qwen3-ASR / Fun-ASR ...),
         --provider cpu|rocm (ggml backend), --threads N. Runs in a worker under the nix toolchain
         (libtranscribe needs its glibc), like voice_runtime/stt_worker.py.
  flm    FastFlowLM on the XDNA2 NPU: starts `flm serve -a <tag>` as a child process and posts each
         utterance to /v1/audio/transcriptions. --model whisper-v3:turbo | r2t2:1.7b
Both reuse ParakeetEngine's runtime path (Silero VAD with config.toml settings -> utterance decode).
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import struct
import subprocess
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

from asr_bench.engines import SR, ParakeetEngine, _init_vad

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]
FLM_DIR = Path(os.environ.get("FLM_DIR", "/srv/llm/envs/flm/1.0.14"))
FLM_MODELS = os.environ.get("FLM_MODEL_PATH", "/srv/llm/models/flm")


class _VadPath(ParakeetEngine):
    """ParakeetEngine with a pluggable recognizer: subclasses implement _decode_sync(pcm) -> str."""
    opts: dict = {}

    def __init__(self, cfg):
        super().__init__(cfg)
        o = self.opts
        if not o.get("model"):
            raise SystemExit(f"engine {self.name} needs --model")
        self.model = o["model"]
        self.threads = int(o.get("threads") or cfg.asr.threads)
        self.provider = o.get("provider") or "cpu"
        self.lang = o.get("lang") or ""
        self.ready: dict = {}

    def info(self) -> dict:
        return {"model": self.model.rstrip("/").rsplit("/", 1)[-1], "threads": self.threads,
                **({"flm_pad_ms": os.environ.get("FLM_PAD_MS", "0"), "flm_trim_vad": os.environ.get("FLM_TRIM_VAD", "0"),
                    "flm_derepeat": os.environ.get("FLM_DEREPEAT", "0")} if self.name == "flm" else {}),
                "provider": self.provider, "lang": self.lang, "ready": self.ready,
                **{k: v for k, v in super().info().items() if k.startswith(("vad", "min_"))}}

    async def start(self) -> None:
        from voice_runtime.asr import StreamingAsr
        await asyncio.to_thread(self._load)
        a = StreamingAsr.__new__(StreamingAsr)
        _init_vad(a, self.cfg.asr)
        a._decode = self._decode_sync
        self.asr = a


class TcppEngine(_VadPath):
    name = "tcpp"

    def _load(self) -> None:
        env = dict(os.environ, TRANSCRIBE_LIBRARY=str(SIM / "third_party/transcribe.cpp/build-hip/src/libtranscribe.so"),
                   PYTHONPATH=str(SIM / "third_party/transcribe.cpp/bindings/python/src"), PYTHONUNBUFFERED="1")
        cmd = ["nix", "develop", os.path.expanduser("~/projects/gufo"), "-c", "python3",
               str(HERE / "tcpp_worker.py"), self.model, self.provider, str(self.threads), self.lang]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, env=env, cwd=str(SIM))
        self.ready = self._read("ready")

    def _read(self, want: str) -> dict:
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("tcpp worker exited")
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "error":
                raise RuntimeError(ev["error"])
            if ev.get("type") == want:
                return ev

    def _decode_sync(self, pcm: np.ndarray) -> str:
        b = np.ascontiguousarray(pcm, dtype="<f4").tobytes()
        self.proc.stdin.write(b"A" + struct.pack("<I", len(b)) + b)
        self.proc.stdin.flush()
        return self._read("text")["text"]

    async def close(self) -> None:
        if getattr(self, "proc", None):
            try:
                self.proc.stdin.write(b"Q\0\0\0\0"); self.proc.stdin.flush()
                self.proc.wait(10)
            except Exception:  # noqa: BLE001
                self.proc.kill()


class FlmEngine(_VadPath):
    name = "flm"

    def _load(self) -> None:
        self.port = int(os.environ.get("FLM_PORT", "52700"))
        env = dict(os.environ, FLM_MODEL_PATH=FLM_MODELS)
        log = open(SIM / "logs/speech-team/mlq/flm-serve.log", "a")
        self.proc = subprocess.Popen([str(FLM_DIR / "flm"), "serve", "-a", self.model, "-p", str(self.port),
                                      "--quiet"], stdout=log, stderr=subprocess.STDOUT, env=env,
                                     stdin=subprocess.DEVNULL)
        t0 = time.time()
        while time.time() - t0 < 300:
            if self.proc.poll() is not None:
                raise RuntimeError("flm serve exited, see logs/speech-team/mlq/flm-serve.log")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/models", timeout=2).read()
                break
            except OSError:
                time.sleep(1)
        # warm-up: the first request loads the ASR model onto the NPU
        t = time.perf_counter()
        self._decode_sync(np.zeros(SR, np.float32))
        self.ready = {"backend": "npu (FastFlowLM)", "warmup_ms": round((time.perf_counter() - t) * 1000)}

    def _decode_sync(self, pcm: np.ndarray) -> str:
        # Whisper-loop mitigations (env, all off by default): FLM_TRIM_VAD=1 cuts the clip 0.2 s after the
        # last Silero speech frame; FLM_PAD_MS appends silence; FLM_DEREPEAT=1 removes a run of >= 3
        # repeats of a 1-8 word n-gram at the end of the text (kept once).
        if os.environ.get("FLM_TRIM_VAD") == "1":
            pcm = _vad_trim(pcm, self.cfg.asr.vad_model)
        pad = int(os.environ.get("FLM_PAD_MS", "0")) * SR // 1000      # trailing silence (whisper loops)
        if pad:
            pcm = np.concatenate([pcm, np.zeros(pad, np.float32)])
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())
        bnd = "mlqboundary7d3f"
        fields = [("model", self.model)] + ([("language", self.lang)] if self.lang else [])
        body = b"".join(f'--{bnd}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                        for k, v in fields)
        body += (f'--{bnd}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
                 f'Content-Type: audio/wav\r\n\r\n').encode() + buf.getvalue() + f"\r\n--{bnd}--\r\n".encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/audio/transcriptions", data=body,
                                     headers={"Content-Type": f"multipart/form-data; boundary={bnd}"})
        with urllib.request.urlopen(req, timeout=300) as r:
            out = json.loads(r.read())
        text = (out.get("text") or "").strip()
        if os.environ.get("FLM_DEREPEAT") == "1":
            text = derepeat(text)
        return text

    async def close(self) -> None:
        if getattr(self, "proc", None):
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()


_VAD = None


def _vad_trim(pcm: np.ndarray, model: str, tail_s: float = 0.2) -> np.ndarray:
    """Cut trailing non-speech: keep up to tail_s after the last Silero speech segment."""
    global _VAD
    import sherpa_onnx
    if _VAD is None:
        c = sherpa_onnx.VadModelConfig()
        c.silero_vad.model = model
        c.silero_vad.threshold = 0.5
        c.silero_vad.min_silence_duration = 0.1
        c.silero_vad.min_speech_duration = 0.1
        c.silero_vad.window_size = 512
        c.sample_rate = SR
        _VAD = sherpa_onnx.VoiceActivityDetector(c, buffer_size_in_seconds=120)
    v = _VAD
    v.reset()
    x = np.concatenate([pcm, np.zeros(SR // 2, np.float32)])
    for i in range(0, len(x) - 511, 512):
        v.accept_waveform(x[i:i + 512])
    v.flush()
    end = 0
    while not v.empty():
        end = max(end, v.front.start + len(v.front.samples)); v.pop()
    if end == 0:
        return pcm
    return pcm[:min(len(pcm), end + int(tail_s * SR))]


def derepeat(text: str, min_rep: int = 3, max_n: int = 8) -> str:
    """Collapse a trailing loop like 'the world-the world-the world...' / '-i-i-i' to one occurrence."""
    import re
    toks = re.findall(r"[^\s\-]+|[\s\-]+", text)
    words = [i for i, t in enumerate(toks) if not re.fullmatch(r"[\s\-]+", t)]
    w = [toks[i].lower().strip(".,!?") for i in words]
    best = None
    for n in range(1, max_n + 1):
        for start in range(0, len(w) - n * min_rep + 1):
            unit, k = w[start:start + n], 1
            while w[start + k * n:start + (k + 1) * n] == unit:
                k += 1
            if k >= min_rep and start + k * n >= len(w) - n:     # loop reaches the end
                if best is None or start < best[0]:
                    best = (start, n)
                break
    if best is None:
        return text
    start, n = best
    cut = words[start + n - 1]
    return "".join(toks[:cut + 1]).strip()


EXTRA = {"tcpp": TcppEngine, "flm": FlmEngine}
