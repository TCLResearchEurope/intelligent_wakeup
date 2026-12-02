"""Text / cascade mode: mic -> Voxtral Realtime (streaming STT) -> Qwen3.8 -> [Kokoro TTS].

No duplex model. With a TTS ("cascade" mode) each finished sentence of the streamed reply is
synthesized on the CPU and sent while the LLM keeps writing; user speech interrupts it. Silero VAD decides where an utterance ends; the
utterance text is what Voxtral committed since the previous cut (its transcript is
append-only). Every turn reports latency relative to the end of the user's speech.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import numpy as np

from .asr import StreamingAsr
from .config import Config
from .memory import MemoryService, memory_block
from .store import SessionStore
from .stt_voxtral import VoxtralStt
from .tools import ToolRegistry
from .tts import CJK, KokoroTts, SentenceChunker

log = logging.getLogger(__name__)
SR = 16000
MAX_TOOL_ROUNDS = 3
EventSink = Callable[[dict[str, Any]], Awaitable[None] | None]
AudioSink = Callable[[np.ndarray], Awaitable[None] | None]


class TextSession:
    def __init__(self, cfg: Config, llm: httpx.AsyncClient, registry: ToolRegistry,
                 vad: StreamingAsr, stt: VoxtralStt, on_event: EventSink,
                 tts: KokoroTts | None = None, on_audio: AudioSink | None = None,
                 store: SessionStore | None = None, session_id: str = "",
                 memory: MemoryService | None = None, asr_only: bool = False):
        self.cfg, self.llm, self.registry, self.vad, self.stt = cfg, llm, registry, vad, stt
        self.on_event = on_event
        self.tts, self.on_audio = tts, on_audio
        self._speaker: asyncio.Task | None = None
        self.store, self.session_id, self.memory = store, session_id, memory
        self.asr_only = asr_only        # benchmark: emit user_text, never reply
        self.t0 = time.perf_counter()
        prompt = cfg.text_mode.system_prompt + (cfg.text_mode.spoken_suffix if tts else "")
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": prompt}]
        if store and session_id:                         # resumed session: earlier turns
            self.messages += store.history(session_id)
        self._cut = 0               # chars of stt.committed already assigned to utterances
        self._carry = ""            # tentative tail given to the last utterance, not yet committed
        self._partial = ""
        self._turn_lock = asyncio.Lock()
        self._tasks: set[asyncio.Task] = set()
        self._gen = 0               # bumped on barge-in: the reply being generated is abandoned
        # perf_counter marks of the last reply (LLM request/first token/done, gufo usage, TTS start/end);
        # push-to-talk mode turns them into a per-stage timing breakdown
        self.marks: dict[str, Any] = {}
        # session-scoped tools (name -> (OpenAI schema, async fn(args) -> str)), e.g. the MiniMax H3 hand-off
        self.extra_tools: dict[str, tuple[dict[str, Any], Callable[[dict[str, Any]], Awaitable[str]]]] = {}

    def _t(self) -> float:
        return round(time.perf_counter() - self.t0, 2)

    async def _emit(self, ev: dict[str, Any]) -> None:
        ev.setdefault("t", self._t())
        res = self.on_event(ev)
        if asyncio.iscoroutine(res):
            await res

    async def start(self) -> None:
        self.vad.reset()
        await self.stt.reset()
        await self._emit({"type": "ready", "mode": "text", "stt": self.stt.ready_info.get("backend")})

    async def push_audio(self, pcm16k: np.ndarray) -> None:
        now = time.perf_counter()
        await self.stt.feed(pcm16k)
        started, segments = self.vad.feed_vad(pcm16k)
        if started:
            await self._emit({"type": "user_speech_started"})
            if self.memory:
                self.memory.touch()
            if self._speaker and not self._speaker.done():      # barge-in: stop talking
                self._speaker.cancel()
                self._gen += 1      # ... and generating: the next turn would queue behind it
                await self._emit({"type": "audio_flush"})
        partial = self._strip_carry(self.stt.text()[self._cut:]).strip()
        if partial != self._partial:
            self._partial = partial
            await self._emit({"type": "user_partial", "text": partial})
        for start, end, _samples in segments:
            # wall-clock time at which the user stopped speaking
            t_end = now - (self.vad.samples_seen - end) / SR
            t = asyncio.create_task(self._utterance(end, t_end, start))
            self._tasks.add(t)
            t.add_done_callback(self._tasks.discard)

    async def submit_text(self, text: str) -> None:
        """Typed input: skips the STT, same reply path (latency counted from submit)."""
        text = text.strip()
        if not text or self.asr_only:
            return
        now = time.perf_counter()
        await self._emit({"type": "user_text", "text": text, "typed": True})

        async def run():
            async with self._turn_lock:
                await self._reply(text, now, now)
        t = asyncio.create_task(run())
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    async def _utterance(self, end_sample: int, t_end: float, start_sample: int = 0) -> None:
        # Voxtral lags the audio by its delay (480 ms) + decode interval; wait until the
        # transcript covers the end of speech, or give up after 1 s and take the tentative tail.
        need_ms = end_sample * 1000 // SR
        deadline = time.perf_counter() + 1.0
        while self.stt.covers_ms() < need_ms and time.perf_counter() < deadline:
            await self.stt.wait_change(0.05)
        covered = self.stt.covers_ms() >= need_ms
        # The last word or two are usually still tentative at this point: include them, and
        # strip them from the next utterance once Voxtral commits them.
        committed, tentative = self.stt.committed, self.stt.tentative
        text = self._strip_carry(committed[self._cut:]) + tentative
        self._cut, self._carry = len(committed), tentative
        self._partial = ""
        text = text.strip().lstrip("?.!,;:… ")      # punctuation committed after the last cut
        t_text = time.perf_counter()
        if not text:
            return
        await self._emit({"type": "user_text", "text": text, "stt_covered": covered,
                          "stt_ms": round((t_text - t_end) * 1000),
                          "start_s": round(start_sample / SR, 3), "end_s": round(end_sample / SR, 3)})
        if self.asr_only:
            return
        async with self._turn_lock:                       # one reply at a time, in order
            await self._reply(text, t_end, t_text)

    def _strip_carry(self, text: str) -> str:
        if not self._carry:
            return text
        c = self._carry.strip()
        t = text.lstrip()
        if t.startswith(c):
            return t[len(c):]
        if c.startswith(t):              # carry only partly committed so far
            return ""
        self._carry = ""                 # Voxtral revised it; keep the new text
        return text

    async def _reply(self, text: str, t_end: float, t_text: float) -> None:
        if self.memory:
            self.memory.turn_started()
        reply = ""
        try:
            reply = await self._reply_inner(text, t_end, t_text)
        finally:
            if self.memory:
                self.memory.turn_finished(text, reply)

    async def _reply_inner(self, text: str, t_end: float, t_text: float) -> str:
        if self.store:
            self.store.add(self.session_id, "user", text)
        # Recalled memories go in a system message right before this user turn: the prompt
        # prefix (system prompt, tools, history) stays identical, so gufo's cache still hits.
        mems = await self.memory.recall(text) if self.memory else []
        if mems:
            await self._emit({"type": "memories", "items": mems})
        user_idx = len(self.messages)
        self.messages.append({"role": "user", "content": text})
        mem_msg = [{"role": "system", "content": memory_block(mems)}] if mems else []
        tools = (self.registry.schemas() + [sch for sch, _ in self.extra_tools.values()]
                 if self.cfg.text_mode.use_tools else None)
        self.marks = marks = {}
        t_first = None
        reply = ""
        # Speech: sentences go through a queue to a speaker task, so synthesis overlaps generation.
        speech_q: asyncio.Queue[str | None] | None = None
        chunker = SentenceChunker()
        audio_marks: dict[str, float] = {}
        said_filler = False
        gen = self._gen
        if self.tts and self.on_audio:
            speech_q = asyncio.Queue()
            self._speaker = asyncio.create_task(self._speak(speech_q, audio_marks))
        for _round in range(MAX_TOOL_ROUNDS + 1):
            req = self.messages[:user_idx] + mem_msg + self.messages[user_idx:]
            body: dict[str, Any] = {"model": self.cfg.llm.model, "messages": req,
                                    "stream": True, "max_tokens": self.cfg.text_mode.max_tokens,
                                    "temperature": self.cfg.text_mode.temperature,
                                    "stream_options": {"include_usage": True}}
            if tools and _round < MAX_TOOL_ROUNDS:
                body["tools"] = tools
            content, calls = "", {}
            rnd: dict[str, Any] = {"t_req": time.perf_counter()}     # one LLM round: request, first token, end
            marks.setdefault("rounds", []).append(rnd)
            marks.setdefault("t_req", rnd["t_req"])
            try:
                async with self.llm.stream("POST", "/chat/completions", json=body) as r:
                    r.raise_for_status()
                    async for line in r.aiter_lines():
                        if gen != self._gen:            # interrupted by the user
                            break
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        chunk = json.loads(data)
                        if chunk.get("usage"):
                            rnd["usage"] = chunk["usage"]
                            marks.setdefault("usage", chunk["usage"])      # first round
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta", {})
                        if (delta.get("content") or delta.get("tool_calls")) and "t_first" not in rnd:
                            rnd["t_first"] = time.perf_counter()
                        if delta.get("content"):
                            if t_first is None:
                                t_first = time.perf_counter()
                            content += delta["content"]
                            if speech_q is not None:
                                for piece in chunker.feed(delta["content"]):
                                    speech_q.put_nowait(piece)
                            await self._emit({"type": "assistant_delta", "text": delta["content"]})
                        if (delta.get("tool_calls") and speech_q is not None and not reply
                                and not content and not said_filler and self.cfg.tts.tool_filler):
                            said_filler = True     # nothing spoken yet and a tool is starting
                            zh = CJK.search(text) and self.cfg.tts.tool_filler_zh
                            speech_q.put_nowait(self.cfg.tts.tool_filler_zh if zh else self.cfg.tts.tool_filler)
                        for tc in delta.get("tool_calls") or []:
                            c = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                            c["id"] = tc.get("id") or c["id"]
                            fn = tc.get("function") or {}
                            c["name"] += fn.get("name") or ""
                            c["arguments"] += fn.get("arguments") or ""
            except Exception as e:
                log.exception("text-mode LLM call failed")
                await self._emit({"type": "error", "error": f"LLM: {e}"})
                return reply
            rnd["t_end"] = time.perf_counter()
            rnd["tool_calls"] = len(calls)
            reply += content
            if gen != self._gen:
                break
            if speech_q is not None:           # say the preamble ("I'll check...") before tools run
                for piece in chunker.flush():
                    speech_q.put_nowait(piece)
            if not calls:
                break
            # run tools, feed results back, continue the same turn
            tc_list = [calls[i] for i in sorted(calls)]
            self.messages.append({"role": "assistant", "content": content, "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in tc_list]})
            for c in tc_list:
                result = await self._call_tool(c["name"], c["arguments"])
                self.messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})
        self.messages.append({"role": "assistant", "content": reply})
        t_done = time.perf_counter()
        marks["t_first"], marks["t_llm_done"] = t_first, t_done
        lat = {"stt_final": t_text - t_end, "first_token": (t_first or t_done) - t_end,
               "done": t_done - t_end}
        r0 = (marks.get("rounds") or [{}])[0]
        if r0.get("t_first"):             # LLM split (first round): request sent -> first token -> last token
            lat["prefill"] = r0["t_first"] - r0["t_req"]
            lat["decode"] = r0["t_end"] - r0["t_first"]
            lat["llm_rounds"] = len(marks["rounds"])
            u = r0.get("usage") or {}
            for k_out, k_in in (("prompt_tokens", "prompt_tokens"), ("completion_tokens", "completion_tokens"),
                                ("prefill_tps", "prompt_tokens_per_second"), ("decode_tps", "completion_tokens_per_second")):
                if u.get(k_in) is not None:
                    lat[k_out] = u[k_in]
        if gen != self._gen:
            lat["interrupted"] = True
        if speech_q is not None:
            for piece in chunker.flush():
                speech_q.put_nowait(piece)
            speech_q.put_nowait(None)
            try:
                await self._speaker
            except asyncio.CancelledError:
                pass
            if "first" in audio_marks:
                lat["first_audio"] = audio_marks["first"] - t_end
                lat["first_sentence"] = audio_marks["first_text"]
        await self._emit({"type": "assistant_text", "text": reply})
        lat_out = {k: round(v, 3) if isinstance(v, float) else v for k, v in lat.items()}
        await self._emit({"type": "turn_latency", **lat_out})
        if self.store:
            self.store.add(self.session_id, "assistant", reply, latency=lat_out)
        return reply

    async def _call_tool(self, name: str, raw_args: str) -> str:
        tool = self.registry.tools.get(name)
        extra = self.extra_tools.get(name)
        try:
            args = json.loads(raw_args or "{}")
        except json.JSONDecodeError:
            return f"ERROR: arguments are not valid JSON: {raw_args!r}"
        if tool is None and extra is None:
            return f"ERROR: unknown tool {name}"
        t0 = time.perf_counter()
        try:
            result = await extra[1](args) if extra else await tool.fn(args, lambda *_: None)
        except Exception as e:
            result = f"ERROR: {type(e).__name__}: {e}"
        ev = {"name": name, "args": args, "result": result, "ok": not result.startswith("ERROR"),
              "ms": round((time.perf_counter() - t0) * 1000)}
        await self._emit({"type": "tool_result", **ev})
        if self.store:
            self.store.add(self.session_id, "tool", result, **ev)
        return result

    async def _speak(self, q: asyncio.Queue, marks: dict) -> None:
        assert self.tts and self.on_audio
        timing = self.marks
        while (piece := await q.get()) is not None:
            t_s = time.perf_counter()
            timing.setdefault("tts_first_start", t_s)
            pcm = await self.tts.synth(piece)
            timing["tts_last_end"] = time.perf_counter()
            timing["tts_pieces"] = timing.get("tts_pieces", 0) + 1
            if "first" not in marks:
                marks["first"], marks["first_text"] = time.perf_counter(), piece
                timing["tts_first_end"] = marks["first"]
            res = self.on_audio(pcm)
            if asyncio.iscoroutine(res):
                await res

    async def close(self) -> None:
        if self._speaker and not self._speaker.done():
            self._speaker.cancel()
        for t in list(self._tasks):
            await asyncio.gather(t, return_exceptions=True)
