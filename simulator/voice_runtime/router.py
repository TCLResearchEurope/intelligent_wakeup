"""Back-end router: decides tool calls from the live transcript and injects results.

The duplex model owns the conversation; the router never speaks directly. For every finished
user utterance it asks the router LLM (with tools) whether anything must be done. No tool call
means no action -- the LLM's prose reply, if any, is ignored.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import httpx

from .config import Config
from .tools import ToolRegistry

log = logging.getLogger(__name__)

ROUTER_PROMPT = (
    "You are the back-end of a voice assistant. A small front-end model talks with the user in "
    "real time but has no tools and no live knowledge. You see the conversation transcript "
    "(user speech is ASR output and may contain recognition errors). Decide whether the LATEST "
    "user utterance needs one of your tools. Use tools for live data (weather, time, news), "
    "actions (generate, schedule, search), and for questions a small 8B model would likely get "
    "wrong: multi-step reasoning, math beyond mental arithmetic, code, precise facts, numbers, "
    "dates, or specialised knowledge (use ask_expert). Do NOT use tools for small talk, "
    "greetings, acknowledgements, opinions, or common general knowledge the front-end can "
    "answer well by itself (e.g. why the sky is blue): then reply with just NONE. Call each "
    "needed tool once, with complete arguments; resolve references like 'there' or 'it' from "
    "context."
)

MAX_ROUNDS = 3

Inject = Callable[[str], None]
Emit = Callable[[dict[str, Any]], None]


def format_tool_result(name: str, args: dict[str, Any], result: str) -> str:
    """Injection format verified to make MiniCPM-o speak the result unprompted."""
    a = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in args.items())
    return f"<|im_start|>system\n[Tool result] {name}({a}): {result}<|im_end|>\n"


class Router:
    def __init__(self, cfg: Config, llm: httpx.AsyncClient, registry: ToolRegistry,
                 inject: Inject, emit: Emit, memory=None):
        self.memory = memory
        self.cfg = cfg
        self.llm = llm
        self.registry = registry
        self.inject = inject
        self.emit = emit
        self.history: deque[tuple[str, str]] = deque(maxlen=cfg.tools.history_turns)
        self._heavy = asyncio.Semaphore(1)   # one GPU-heavy back-end job at a time
        self._tasks: set[asyncio.Task] = set()

    def add_assistant(self, text: str) -> None:
        if text.strip():
            self.history.append(("Assistant", text.strip()))

    def on_user_utterance(self, text: str) -> None:
        self.history.append(("User", text))
        self._spawn(self._route(list(self.history)))

    def _spawn(self, coro) -> None:
        t = asyncio.create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    async def _llm(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        r = await self.llm.post("/chat/completions", json={
            "model": self.cfg.llm.model, "messages": messages,
            "tools": self.registry.schemas(), "temperature": 0, "max_tokens": 300})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]

    async def _route(self, history: list[tuple[str, str]]) -> None:
        """Small agent loop: successful results are injected as soon as they arrive; failed
        calls go back to the LLM so it can fix them (up to MAX_ROUNDS), and only a final
        failure is injected so the front-end can tell the user."""
        convo = "\n".join(f"{who}: {txt}" for who, txt in history[:-1]) or "(start)"
        latest = history[-1][1]
        mems = await self.memory.recall(latest) if self.memory else []
        known = ("Known facts about the user:\n" + "\n".join(f"- {m}" for m in mems) + "\n\n") if mems else ""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": ROUTER_PROMPT},
            {"role": "user", "content":
                f"{known}Conversation so far:\n{convo}\n\nLATEST user utterance: {latest}"}]
        for rnd in range(MAX_ROUNDS):
            t0 = time.perf_counter()
            try:
                msg = await self._llm(messages)
            except Exception as e:
                log.exception("router LLM call failed")
                self.emit({"type": "router_error", "error": str(e)})
                return
            calls = msg.get("tool_calls") or []
            self.emit({"type": "router_decision", "utterance": latest, "round": rnd,
                       "ms": round((time.perf_counter() - t0) * 1000),
                       "tool_calls": [c["function"] for c in calls]})
            if not calls:
                return
            results = await asyncio.gather(*(self._run_tool(c["function"]["name"],
                                                            c["function"].get("arguments") or "{}")
                                             for c in calls))
            failed = [(c, res) for c, (ok, res) in zip(calls, results) if not ok]
            if not failed:
                return
            last = rnd == MAX_ROUNDS - 1
            if last:
                for c, res in failed:
                    self.inject(format_tool_result(c["function"]["name"], {}, res))
                return
            # Feed only the failed calls back; successful ones are already injected.
            messages.append({"role": "assistant", "content": "", "tool_calls": [c for c, _ in failed]})
            for c, res in failed:
                messages.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": res})

    def _notify(self, name: str, result: str) -> None:
        """Late result from a long-running tool (e.g. a finished video)."""
        self.emit({"type": "tool_result", "name": name, "late": True, "result": result})
        self.inject(format_tool_result(name, {}, result))

    async def _run_tool(self, name: str, raw_args: str) -> tuple[bool, str]:
        """Run one tool; inject its result if it succeeded. Returns (ok, result)."""
        tool = self.registry.tools.get(name)
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        except json.JSONDecodeError:
            return False, f"ERROR: arguments are not valid JSON: {raw_args!r}"
        if tool is None:
            return False, f"ERROR: unknown tool {name}"
        t0 = time.perf_counter()
        try:
            if tool.heavy:
                async with self._heavy:
                    result = await tool.fn(args, self._notify)
            else:
                result = await tool.fn(args, self._notify)
        except Exception as e:
            log.exception("tool %s failed", name)
            result = f"ERROR: {type(e).__name__}: {e}"
        ok = not result.startswith("ERROR")
        self.emit({"type": "tool_result", "name": name, "args": args, "result": result,
                   "ok": ok, "ms": round((time.perf_counter() - t0) * 1000)})
        if ok:
            self.inject(format_tool_result(name, args, result))
        return ok, result

    async def drain(self) -> None:
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)
