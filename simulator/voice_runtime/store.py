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
    """SQLite-backed store of conversation sessions and their messages.

    Opens (creating if needed) the database in WAL mode with foreign keys on and applies the schema.

    Args:
        path: Path of the SQLite database file; its parent directory is created if missing.
    """

    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(
            str(path), check_same_thread=False, isolation_level=None
        )
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)

    def create(self, mode: str) -> dict[str, Any]:
        """Create a new, untitled session.

        Args:
            mode: Session mode recorded with the session.

        Returns:
            The new session row as a dict.
        """
        now = time.time()
        sid = uuid.uuid4().hex[:12]
        self.db.execute(
            "INSERT INTO sessions(id, title, mode, created, updated) VALUES (?,?,?,?,?)",
            (sid, "", mode, now, now),
        )
        return self.get(sid)

    def get(self, sid: str) -> dict[str, Any] | None:
        """Look up a session by id.

        Args:
            sid: Session id.

        Returns:
            The session row as a dict, or None if there is no such session.
        """
        r = self.db.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
        return dict(r) if r else None

    def list(self, limit: int = 100) -> list[dict[str, Any]]:
        """List sessions that have at least one message, most recently updated first.

        Args:
            limit: Maximum number of sessions to read.

        Returns:
            Session rows as dicts, each with its message count under "n".
        """
        rows = self.db.execute(
            "SELECT s.*, (SELECT COUNT(*) FROM messages m WHERE m.session_id=s.id) AS n "
            "FROM sessions s ORDER BY updated DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows if r["n"] > 0]

    def messages(self, sid: str) -> list[dict[str, Any]]:
        """Return all messages of a session in insertion order.

        Args:
            sid: Session id.

        Returns:
            Dicts with role, content, meta (decoded from JSON) and ts.
        """
        rows = self.db.execute(
            "SELECT role, content, meta, ts FROM messages WHERE session_id=? ORDER BY id",
            (sid,),
        ).fetchall()
        return [{**dict(r), "meta": json.loads(r["meta"])} for r in rows]

    def add(self, sid: str, role: str, content: str, **meta: Any) -> None:
        """Append a message and bump the session's update time.

        The first user message also becomes the session title (first 60 chars) if it has none.

        Args:
            sid: Session id.
            role: Message role: "user", "assistant" or "tool".
            content: Message text.
            **meta: Extra metadata stored as JSON with the message.
        """
        now = time.time()
        self.db.execute(
            "INSERT INTO messages(session_id, role, content, meta, ts) VALUES (?,?,?,?,?)",
            (sid, role, content, json.dumps(meta, ensure_ascii=False), now),
        )
        self.db.execute("UPDATE sessions SET updated=? WHERE id=?", (now, sid))
        if role == "user":  # first user message names the session
            self.db.execute(
                "UPDATE sessions SET title=? WHERE id=? AND title=''",
                (
                    content.strip()[:60] + ("…" if len(content.strip()) > 60 else ""),
                    sid,
                ),
            )

    def rename(self, sid: str, title: str) -> None:
        """Set a session's title, stripped and cut to 80 chars.

        Args:
            sid: Session id.
            title: New title.
        """
        self.db.execute(
            "UPDATE sessions SET title=? WHERE id=?", (title.strip()[:80], sid)
        )

    def delete(self, sid: str) -> None:
        """Delete a session; its messages are removed by the cascading foreign key.

        Args:
            sid: Session id.
        """
        self.db.execute("DELETE FROM sessions WHERE id=?", (sid,))

    def history(self, sid: str, max_turns: int = 20) -> list[dict[str, str]]:
        """user/assistant turns for an LLM context (tool rows are folded into the replies)."""
        msgs = [
            m
            for m in self.messages(sid)
            if m["role"] in ("user", "assistant") and m["content"].strip()
        ]
        return [
            {"role": m["role"], "content": m["content"]} for m in msgs[-2 * max_turns :]
        ]
