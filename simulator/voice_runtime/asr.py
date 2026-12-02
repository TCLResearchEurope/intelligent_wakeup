"""User-side transcript for the router: Silero VAD + Parakeet-TDT 0.6B (int8) on CPU.

CPU on purpose: keeps the GPU (and its 100 GiB GTT budget) for the duplex model and the
router LLM. ~125 ms to transcribe a 6 s utterance with 8 threads.
"""
from __future__ import annotations

import asyncio
import os

import numpy as np
import sherpa_onnx

from .config import AsrConfig

SR = 16000
VAD_WINDOW = 512
PRE_ROLL = int(0.4 * SR)    # Silero fires ~0.25 s into speech; without this, first words get cut
HISTORY = 60 * SR           # rolling copy of the input, to re-cut segments with pre-roll


class StreamingAsr:
    def __init__(self, cfg: AsrConfig):
        d = cfg.model_dir
        # load_recognizer=false: VAD only (push-to-talk runs its own ASR bundles; the container image has no Parakeet v2)
        self.rec = None if not cfg.load_recognizer else sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=os.path.join(d, "encoder.int8.onnx"),
            decoder=os.path.join(d, "decoder.int8.onnx"),
            joiner=os.path.join(d, "joiner.int8.onnx"),
            tokens=os.path.join(d, "tokens.txt"),
            num_threads=cfg.threads,
            model_type="nemo_transducer",
        )
        vcfg = sherpa_onnx.VadModelConfig()
        vcfg.silero_vad.model = cfg.vad_model
        vcfg.silero_vad.threshold = cfg.vad_threshold
        vcfg.silero_vad.min_silence_duration = cfg.min_silence_s
        vcfg.silero_vad.min_speech_duration = cfg.min_speech_s
        vcfg.silero_vad.window_size = VAD_WINDOW
        vcfg.sample_rate = SR
        self.vad = sherpa_onnx.VoiceActivityDetector(vcfg, buffer_size_in_seconds=60)
        self._buf = np.zeros(0, np.float32)
        self._was_speech = False
        self._hist = np.zeros(0, np.float32)
        self._hist_start = 0        # absolute sample index of self._hist[0]

    def reset(self) -> None:
        """Forget all audio state (new session); the loaded recognizer is kept."""
        self.vad.reset()
        self._buf = np.zeros(0, np.float32)
        self._was_speech = False
        self._hist = np.zeros(0, np.float32)
        self._hist_start = 0

    def _decode(self, samples: np.ndarray) -> str:
        s = self.rec.create_stream()
        s.accept_waveform(SR, samples)
        self.rec.decode_stream(s)
        return s.result.text.strip()

    def feed_vad(self, pcm16k: np.ndarray) -> tuple[bool, list[tuple[int, int, np.ndarray]]]:
        """VAD only: (speech_started_now, [(start_sample, end_sample, samples_with_preroll)]).
        Sample indices count from the start of the session's audio."""
        pcm16k = pcm16k.astype(np.float32)
        self._hist = np.concatenate([self._hist, pcm16k])
        if len(self._hist) > HISTORY:
            drop = len(self._hist) - HISTORY
            self._hist, self._hist_start = self._hist[drop:], self._hist_start + drop
        self._buf = np.concatenate([self._buf, pcm16k])
        n = len(self._buf) // VAD_WINDOW * VAD_WINDOW
        for i in range(0, n, VAD_WINDOW):
            self.vad.accept_waveform(self._buf[i:i + VAD_WINDOW])
        self._buf = self._buf[n:]
        started = self.vad.is_speech_detected() and not self._was_speech
        self._was_speech = self.vad.is_speech_detected()
        segments = []
        while not self.vad.empty():
            seg = self.vad.front
            start = max(seg.start - PRE_ROLL, self._hist_start)
            end = seg.start + len(seg.samples)
            if end - self._hist_start <= len(self._hist):
                samples = self._hist[start - self._hist_start:end - self._hist_start].copy()
            else:  # history already rolled past it; fall back to the VAD's own cut
                samples = np.array(seg.samples, dtype=np.float32)
            segments.append((seg.start, end, samples))
            self.vad.pop()
        return started, segments

    @property
    def samples_seen(self) -> int:
        return self._hist_start + len(self._hist)

    async def feed(self, pcm16k: np.ndarray) -> tuple[bool, list[str]]:
        """Feed audio; returns (speech_started_now, finished utterance transcripts)."""
        started, segments = self.feed_vad(pcm16k)
        texts = []
        for _, _, seg in segments:
            text = await asyncio.to_thread(self._decode, seg)
            if text:
                texts.append(text)
        return started, texts
