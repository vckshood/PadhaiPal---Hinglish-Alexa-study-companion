"""Per-visitor in-memory sessions for BYOK keys and user notes.

Security rules:
- API keys and uploaded notes live ONLY in this process's memory.
  Never written to disk, logs, or environment; never echoed back.
- Sessions expire after SESSION_TTL_SECONDS and are capped in count.
- A session id is an unguessable token in an HttpOnly cookie.
"""
from __future__ import annotations

import secrets
import time
from dataclasses import dataclass, field

SESSION_TTL_SECONDS = 2 * 60 * 60
MAX_SESSIONS = 100
MAX_GLOBAL_NOTES_BYTES = 100 * 1024 * 1024
MAX_NOTE_FILES = 20
MAX_NOTE_FILE_BYTES = 512 * 1024
MAX_NOTES_TOTAL_BYTES = 2 * 1024 * 1024


@dataclass
class Session:
    provider: str | None = None
    api_key: str | None = field(default=None, repr=False)  # memory only; never log/return
    notes: list[tuple[str, str]] = field(default_factory=list)  # (name, text)
    notes_index: dict | None = field(default=None, repr=False)
    notes_meta: list[dict] = field(default_factory=list)
    expires_at: float = 0.0

    @property
    def notes_bytes(self) -> int:
        return sum(len(t.encode("utf-8", "ignore")) for _, t in self.notes)

    def masked_key(self) -> str | None:
        if not self.api_key:
            return None
        return "••••" + self.api_key[-4:]


_sessions: dict[str, Session] = {}


def _prune(now: float) -> None:
    expired = [sid for sid, s in _sessions.items() if s.expires_at <= now]
    for sid in expired:
        del _sessions[sid]
    while len(_sessions) >= MAX_SESSIONS:
        # Evict idle/empty sessions before ones holding a key or notes.
        def _rank(sid):
            sess = _sessions[sid]
            return (bool(sess.api_key or sess.notes), sess.expires_at)
        del _sessions[min(_sessions, key=_rank)]


def create() -> tuple[str, Session]:
    now = time.monotonic()
    _prune(now)
    sid = secrets.token_urlsafe(32)
    sess = Session(expires_at=now + SESSION_TTL_SECONDS)
    _sessions[sid] = sess
    return sid, sess


def get(sid: str | None) -> Session | None:
    if not sid or not isinstance(sid, str) or len(sid) > 128:
        return None
    sess = _sessions.get(sid)
    if sess is None:
        return None
    now = time.monotonic()
    if sess.expires_at <= now:
        del _sessions[sid]
        return None
    sess.expires_at = now + SESSION_TTL_SECONDS  # sliding expiry
    return sess


def global_notes_bytes() -> int:
    return sum(s.notes_bytes for s in _sessions.values())
