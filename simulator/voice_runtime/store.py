"""
This code was developed by TCL Research Europe.

Conversation sessions in SQLite (data/iwsim.db): list, resume, rename, delete."""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY, title TEXT NOT NULL DEFAULT '', mode TEXT NOT NULL DEFAULT '',
  created REAL NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  role TEXT NOT NULL,            -- user | assistant | tool
  content TEXT NOT NULL, meta TEXT NOT NULL DEFAULT '{}', ts REAL NOT NULL);
CREATE INDEX IF NOT EXISTS messages_session ON messages(session_id, id);
"""


class SessionStore:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)

    def create(self, mode: str) -> dict[str, Any]:
        now = time.time()
        sid = uuid.uuid4().hex[:12]
        self.db.execute("INSERT INTO sessions(id, title, mode, created, updated) VALUES (?,?,?,?,?)",
                        (sid, "", mode, now, now))
        return self.get(sid)

    def get(self, sid: str) -> dict[str, Any] | None:
        r = self.db.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
        return dict(r) if r else None

    def list(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT s.*, (SELECT COUNT(*) FROM messages m WHERE m.session_id=s.id) AS n "
            "FROM sessions s ORDER BY updated DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows if r["n"] > 0]

    def messages(self, sid: str) -> list[dict[str, Any]]:
        rows = self.db.execute("SELECT role, content, meta, ts FROM messages WHERE session_id=? ORDER BY id",
                               (sid,)).fetchall()
        return [{**dict(r), "meta": json.loads(r["meta"])} for r in rows]

    def add(self, sid: str, role: str, content: str, **meta: Any) -> None:
        now = time.time()
        self.db.execute("INSERT INTO messages(session_id, role, content, meta, ts) VALUES (?,?,?,?,?)",
                        (sid, role, content, json.dumps(meta, ensure_ascii=False), now))
        self.db.execute("UPDATE sessions SET updated=? WHERE id=?", (now, sid))
        if role == "user":   # first user message names the session
            self.db.execute("UPDATE sessions SET title=? WHERE id=? AND title=''",
                            (content.strip()[:60] + ("…" if len(content.strip()) > 60 else ""), sid))

    def rename(self, sid: str, title: str) -> None:
        self.db.execute("UPDATE sessions SET title=? WHERE id=?", (title.strip()[:80], sid))

    def delete(self, sid: str) -> None:
        self.db.execute("DELETE FROM sessions WHERE id=?", (sid,))

    def history(self, sid: str, max_turns: int = 20) -> list[dict[str, str]]:
        """user/assistant turns for an LLM context (tool rows are folded into the replies)."""
        msgs = [m for m in self.messages(sid) if m["role"] in ("user", "assistant") and m["content"].strip()]
        return [{"role": m["role"], "content": m["content"]} for m in msgs[-2 * max_turns:]]
