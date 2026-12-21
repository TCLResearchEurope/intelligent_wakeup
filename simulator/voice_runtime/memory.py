"""
This code was developed by TCL Research Europe.

Long-term memory across sessions: Mem0 (LLM fact extraction + vector search).

- LLM: the chat LLM (OpenAI-compatible, json_object responses; on k8s the llama.cpp server).
- Embeddings: fastembed on CPU (multilingual MiniLM, 384-d) -- no GPU budget used.
- Vector store: embedded Qdrant under data/memory (no server).

Reads (search) take ~10 ms and run on every turn. Writes need an LLM pass (1-11 s measured)
and the LLM server runs one request at a time (--parallel 1), so turns are queued and written in
one batch when the conversation has been idle for `idle_s` or the session ends -- never in front
of a live reply.
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable
import logging
import os
import time
from typing import Any

from .config import Config

log = logging.getLogger(__name__)

# Mem0 reports anonymous usage telemetry to PostHog by default; Intelligent Wakeup Sim keeps
# everything local.
os.environ["MEM0_TELEMETRY"] = "False"


class MemoryService:
    """Long-term user memory: per-turn recall and deferred, batched writes through Mem0.

    Args:
        cfg: Runtime configuration; uses the `memory` and `llm` sections.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.mcfg = cfg.memory
        self.mem = None
        self._pending: list[dict[str, str]] = []
        self._last_activity = time.monotonic()
        self._busy_turns = 0  # live replies in flight: never write during them
        self._lock = asyncio.Lock()
        self._worker: asyncio.Task | None = None
        self._all_cache: list[str] | None = None

    async def start(self) -> None:
        """Open the Mem0 store, warm up the embedder and start the idle writer task."""
        from mem0 import Memory

        d = self.mcfg.dir
        conf = {
            "llm": {
                "provider": "openai",
                "config": {
                    "model": self.cfg.llm.model,
                    "openai_base_url": self.cfg.llm.base_url,
                    "api_key": self.cfg.llm.api_key or "local",
                    "temperature": 0.1,
                    "max_tokens": 1500,
                },
            },
            "embedder": {
                "provider": "fastembed",
                "config": {
                    "model": self.mcfg.embed_model,
                    "embedding_dims": self.mcfg.embed_dims,
                },
            },
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "path": f"{d}/qdrant",
                    "collection_name": "iwsim",
                    "embedding_model_dims": self.mcfg.embed_dims,
                    "on_disk": True,
                },
            },
            "history_db_path": f"{d}/history.db",
        }
        self.mem = await asyncio.to_thread(Memory.from_config, conf)
        await asyncio.to_thread(
            self.mem.search, "warm up", filters={"user_id": self.mcfg.user_id}, top_k=1
        )
        self._worker = asyncio.create_task(self._idle_writer())
        log.info("memory ready (%s)", d)

    # ------------------------------------------------------------ read
    async def search(self, query: str, k: int | None = None) -> list[str]:
        """Find the memories most relevant to a query by vector search.

        Args:
            query: Text to search for.
            k: Maximum number of results; defaults to `top_k` from the config.

        Returns:
            Memory texts scoring at least `min_score`; empty if memory is off, the query is
            blank or the search fails.
        """
        if not self.mem or not query.strip():
            return []
        try:
            r = await asyncio.to_thread(
                self.mem.search,
                query,
                filters={"user_id": self.mcfg.user_id},
                top_k=k or self.mcfg.top_k,
            )
        except Exception:
            log.exception("memory search failed")
            return []
        return [
            x["memory"]
            for x in r.get("results", [])
            if x.get("score", 1) >= self.mcfg.min_score
        ]

    async def recall(self, query: str) -> list[str]:
        """Memories for this turn: all of them while there are few (cached), else a search."""
        if not self.mem:
            return []
        if self._all_cache is None:
            self._all_cache = [m["memory"] for m in await self.all()]
        if len(self._all_cache) <= self.mcfg.inline_max:
            return list(self._all_cache)
        return await self.search(query)

    async def all(self) -> list[dict[str, Any]]:
        """List the stored memories of the configured user (up to 500).

        Returns:
            Dicts with `id`, `memory`, `created_at` and `updated_at`, most recently changed first.
        """
        if not self.mem:
            return []
        r = await asyncio.to_thread(
            self.mem.get_all, filters={"user_id": self.mcfg.user_id}, top_k=500
        )
        items = r.get("results", []) if isinstance(r, dict) else r
        return sorted(
            (
                {
                    "id": x["id"],
                    "memory": x["memory"],
                    "created_at": x.get("created_at"),
                    "updated_at": x.get("updated_at"),
                }
                for x in items
            ),
            key=lambda x: x.get("updated_at") or x.get("created_at") or "",
            reverse=True,
        )

    async def delete(self, memory_id: str) -> None:
        """Delete one memory and invalidate the cached list.

        Args:
            memory_id: Mem0 id of the memory to delete.
        """
        if self.mem:
            await asyncio.to_thread(self.mem.delete, memory_id)
            self._all_cache = None

    # ------------------------------------------------------------ write (deferred)
    # hook: False holds queued writes back (always True here)
    can_write: Callable[[], bool] = staticmethod(lambda: True)

    def turn_started(self) -> None:
        """Mark a live reply as in flight so background writes wait for it."""
        self._busy_turns += 1
        self._last_activity = time.monotonic()

    def turn_finished(self, user: str, assistant: str) -> None:
        """Mark a live reply as done and queue its turn for the next memory write.

        Args:
            user: User message of the turn; blank turns are not queued.
            assistant: Assistant reply of the turn; queued only if non-blank.
        """
        self._busy_turns = max(0, self._busy_turns - 1)
        self._last_activity = time.monotonic()
        if user.strip():
            self._pending += [{"role": "user", "content": user}]
            if assistant.strip():
                self._pending += [{"role": "assistant", "content": assistant}]

    def touch(self) -> None:
        """User activity (speech started, typing): postpone the background write."""
        self._last_activity = time.monotonic()

    async def flush(self) -> int:
        """Write all queued turns now (one LLM pass). Returns the number of memory events."""
        async with self._lock:
            if not self.mem or not self._pending:
                return 0
            batch, self._pending = self._pending, []
            t0 = time.perf_counter()
            try:
                r = await asyncio.to_thread(
                    self.mem.add, batch, user_id=self.mcfg.user_id
                )
            except Exception:
                log.exception("memory add failed; re-queueing")
                self._pending = batch + self._pending
                return 0
            events = [
                e
                for e in r.get("results", [])
                if e.get("event") in ("ADD", "UPDATE", "DELETE")
            ]
            if events:
                self._all_cache = None
            log.info(
                "memory: %d turns -> %s in %.1fs",
                len(batch) // 2 or 1,
                [(e["event"], e.get("memory")) for e in events],
                time.perf_counter() - t0,
            )
            return len(events)

    async def _idle_writer(self) -> None:
        while True:
            await asyncio.sleep(2)
            idle = time.monotonic() - self._last_activity
            if (
                self._pending
                and not self._busy_turns
                and idle >= self.mcfg.idle_s
                and self.can_write()
            ):
                await self.flush()

    async def close(self) -> None:
        """Stop the idle writer and write any queued turns."""
        if self._worker:
            self._worker.cancel()
        await self.flush()


def memory_block(memories: list[str]) -> str:
    """Format recalled memories as a system message for the LLM.

    Args:
        memories: Memory texts to include, one bullet each.

    Returns:
        The system message text.
    """
    return (
        "Things you remember about the user from earlier conversations "
        "(use them naturally when relevant, do not list them):\n"
        + "\n".join(f"- {m}" for m in memories)
    )
