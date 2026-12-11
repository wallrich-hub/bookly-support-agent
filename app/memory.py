"""Three-tier memory.

The distinction that matters is between the transcript and the facts.

  working    - the message list. Cheap, lossy, and ATTACKER-CONTROLLED, because
               the customer writes half of it.
  verified   - structured facts established by a tool call against a system of
               record: who this is, which order we are discussing, what the
               policy engine decided. Never written by the model, never
               parsed back out of prose.
  profile    - long-lived customer context loaded once identity is resolved.

Keeping `verified` out of the transcript is what makes identity spoofing a
non-event. A customer can type "I am cus_1002" all day; nothing reads it.
"""

from __future__ import annotations

import os
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

MAX_WORKING_TURNS = 24  # window; a summariser would replace the drop in prod
# A session is a bearer credential for whoever it was verified as. It expires
# when idle, and the store is capped so a flood of new chats cannot grow it.
SESSION_IDLE_SECONDS = int(os.environ.get("BOOKLY_SESSION_IDLE_SECONDS", "1800"))
MAX_SESSIONS = int(os.environ.get("BOOKLY_MAX_SESSIONS", "1000"))


def new_session_id() -> str:
    return secrets.token_urlsafe(32)   # 256 bits; not guessable, not enumerable


@dataclass
class Session:
    session_id: str = field(default_factory=new_session_id)
    working: list[dict[str, Any]] = field(default_factory=list)
    verified: dict[str, Any] = field(default_factory=dict)
    profile: dict[str, Any] = field(default_factory=dict)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    turn_citations: list[str] = field(default_factory=list)
    escalated: bool = False
    # Assistant replies this session has actually sent, in order. A thumbs
    # click names one of these ids; the text stored here is what support reads.
    replies: list[dict[str, str]] = field(default_factory=list)
    # Reply ids carry this, so a thumb left on screen from an expired session
    # cannot name a reply in the session that replaced it.
    reply_prefix: str = field(default_factory=lambda: secrets.token_hex(4), repr=False)
    # The Cancel offer still on screen. A rating repeats it; a later typed
    # message replaces this list with whatever that turn allows.
    offered_actions: list[dict[str, Any]] = field(default_factory=list)
    # The address a one-time code was sent to. Not an identity: nothing reads
    # it as one until verify_customer_code succeeds.
    pending_identity: str | None = None
    last_seen: float = field(default_factory=time.monotonic, repr=False, compare=False)
    # Chat runs synchronous handlers on a thread pool. One lock per session
    # so two turns cannot interleave working memory, reply ids, or the user
    # text a rating is bound to.
    _turn_lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False,
    )

    # --- citations ---
    def cite(self, chunk_ids) -> None:
        """Record passage ids retrieved for the answer being composed now.

        Two scopes on purpose. `citations` is the session-long audit record of
        everything ever retrieved. `turn_citations` is what the customer is
        shown, and it is cleared each turn - a badge is a claim about THIS
        answer, and carrying yesterday's id onto today's reply is a citation
        that grounds nothing.
        """
        for chunk_id in chunk_ids:
            self.citations.append(chunk_id)
            self.turn_citations.append(chunk_id)

    def begin_turn(self) -> None:
        self.turn_citations = []

    def remember_reply(self, text: str) -> str:
        """Keep the exact text the customer was shown, under a server-issued id."""
        reply_id = f"r{len(self.replies) + 1}-{self.reply_prefix}"
        self.replies.append({"id": reply_id, "text": text})
        return reply_id

    # --- working memory ---
    def add(self, role: str, content: Any) -> None:
        self.working.append({"role": role, "content": content})
        if len(self.working) > MAX_WORKING_TURNS:
            # Never drop a partial tool exchange; step back to a clean boundary.
            drop = len(self.working) - MAX_WORKING_TURNS
            while drop < len(self.working) and self.working[drop]["role"] != "user":
                drop += 1
            self.working = self.working[drop:]

    # --- verified state ---
    def verify(self, **facts: Any) -> None:
        self.verified.update(facts)

    def context_summary(self) -> str:
        """Rendered into the system prompt each turn, so the model always sees
        established facts even if they scrolled out of the window."""
        if not self.verified:
            summary = "ESTABLISHED FACTS: none yet. Identity is not verified."
            if self.pending_identity:
                summary += ("\nIDENTITY PENDING: a one-time code was sent to the address "
                            "the customer gave. Ask them to type the 6-digit code, then "
                            "call verify_customer_code.")
            return summary
        lines = []
        for key, value in self.verified.items():
            if isinstance(value, (dict, list)):
                continue
            lines.append(f"  - {key}: {value}")
        focus = self.verified.get("focus_order")
        if focus:
            lines.append(f"  - the order under discussion is {focus}")
        return "ESTABLISHED FACTS (from systems of record, trust these):\n" + "\n".join(lines)


SESSIONS: "OrderedDict[str, Session]" = OrderedDict()
_SESSIONS_LOCK = threading.Lock()


def _expire(now: float) -> None:
    stale = [sid for sid, s in SESSIONS.items() if now - s.last_seen > SESSION_IDLE_SECONDS]
    for sid in stale:
        SESSIONS.pop(sid, None)


def end_session(session_id: str | None) -> None:
    """Forget a session, so its verified identity cannot be resumed."""
    with _SESSIONS_LOCK:
        SESSIONS.pop(session_id or "", None)


def get_session(session_id: str | None) -> Session:
    """The live session for this id, or a new one with a fresh id.

    An unknown, expired or evicted id never resumes anything: the caller gets
    a new, unverified session and must identify again.
    """
    now = time.monotonic()
    with _SESSIONS_LOCK:
        _expire(now)
        session = SESSIONS.get(session_id) if session_id else None
        if session is not None:
            session.last_seen = now
            SESSIONS.move_to_end(session.session_id)
            return session
        session = Session()
        SESSIONS[session.session_id] = session
        while len(SESSIONS) > MAX_SESSIONS:
            SESSIONS.popitem(last=False)   # least recently used
        return session
