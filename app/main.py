"""FastAPI app: chat endpoint + a single-file web UI."""

from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .env import load as _load_env

_load_env()   # before any module reads os.environ

from .backend import bookly_api as api  # noqa: E402
from .backend import data  # noqa: E402
from .backend.payments import get_gateway
from .memory import SESSIONS, end_session, get_session
from .orchestrator import Orchestrator

app = FastAPI(title="Bookly Support Agent", version="1.0")
agent = Orchestrator(os.environ.get("LLM_PROVIDER"))
STATIC = Path(__file__).parent / "static"
SESSION_COOKIE = "bookly_session"
# Never returned by the operator endpoints: a session id is a bearer
# credential for a verified customer, and an email is enough to start one.
_PRIVATE_KEYS = frozenset({"session_id", "email"})


class ChatRequest(BaseModel):
    message: str
    # Set by a page that has not chatted yet: a new tab is a new conversation,
    # even though the browser still sends the old cookie.
    new_conversation: bool = False


# Pydantic and FastAPI evaluate these annotations at runtime, so they must be
# valid syntax on the interpreter actually running the app - `str | None` is
# 3.10+ only. Elsewhere `from __future__ import annotations` keeps them strings.
def require_operator(authorization: Optional[str] = Header(default=None)) -> None:
    """Operator endpoints need `Authorization: Bearer $BOOKLY_OPERATOR_TOKEN`.

    Fails closed: with no token configured, nobody is an operator.
    """
    expected = os.environ.get("BOOKLY_OPERATOR_TOKEN", "")
    scheme, _, supplied = (authorization or "").partition(" ")
    if not (expected and scheme.lower() == "bearer" and supplied
            and secrets.compare_digest(supplied.strip().encode(), expected.encode())):
        raise HTTPException(status_code=401, detail="Operator token required",
                            headers={"WWW-Authenticate": "Bearer"})


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _redact(v) for k, v in value.items() if k not in _PRIVATE_KEYS}
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return value


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    from .backend.oms import get_oms
    return {"ok": True, "provider": agent.provider_name,
            "oms": get_oms().name, "payments": get_gateway().name,
            "reset_enabled": os.environ.get("BOOKLY_DEMO_RESET") == "1",
            "payments_on_file": len(getattr(get_gateway(), "_map", {}) or {}),
            "tools": [t["name"] for t in agent.registry.schemas()]}


@app.post("/api/chat")
def chat(req: ChatRequest, request: Request, response: Response):
    # The session id travels only in an HttpOnly cookie, so page script and
    # request bodies never see it, and an unknown id cannot resume a session.
    cookie = request.cookies.get(SESSION_COOKIE)
    if req.new_conversation:
        end_session(cookie)
        cookie = None
    session = get_session(cookie)
    turn = agent.handle(session, req.message)
    response.set_cookie(
        SESSION_COOKIE, session.session_id, httponly=True, samesite="strict",
        secure=request.url.scheme == "https", path="/",
    )
    return {
        "reply": turn.reply,
        "trace": turn.trace,
        "citations": turn.citations,
        "escalated": turn.escalated,
        "actions": turn.actions,
        "verified": {k: v for k, v in session.verified.items()
                     if not isinstance(v, (dict, list))},
    }


@app.post("/api/admin/reset", dependencies=[Depends(require_operator)])
def admin_reset(response: Response):
    """Put in-process demo state back so a run-through can be repeated.

    Needs the operator token AND BOOKLY_DEMO_RESET=1. The audit log is
    archived, not erased: a reset is itself a recorded event.
    """
    if os.environ.get("BOOKLY_DEMO_RESET") != "1":
        raise HTTPException(status_code=404, detail="Not found")

    cleared = {
        "returns": len(data.RETURNS), "refunds": len(data.REFUNDS),
        "escalations": len(data.ESCALATIONS),
        "cancellations": len(data.CANCELLATIONS),
        "feedback": len(data.FEEDBACK),
        "sessions": len(SESSIONS),
    }
    data.RETURNS.clear(); data.REFUNDS.clear(); data.ESCALATIONS.clear()
    data.PASSWORD_RESETS.clear()
    data.CANCELLATIONS.clear(); data.FEEDBACK.clear()
    data.VERIFICATION_CODES.clear(); data.VERIFICATION_SENDS.clear(); data.OUTBOX.clear()
    SESSIONS.clear()
    archived = api.archive_audit_log("admin_reset")
    response.delete_cookie(SESSION_COOKIE, path="/")

    # Pick up any PaymentIntents the reset script just created.
    gateway = get_gateway()
    reloaded = gateway.reload_payment_map() if hasattr(
        gateway, "reload_payment_map") else 0

    return {"ok": True, "cleared": cleared, "audit_entries_archived": archived,
            "payments_reloaded": reloaded}


@app.get("/api/audit", dependencies=[Depends(require_operator)])
def audit():
    """Every side effect the agent has caused this process. Proof the actions are real.

    Operator only, and without session ids or email addresses.
    """
    return _redact({
        "returns": list(data.RETURNS.values()),
        "refunds": list(data.REFUNDS.values()),
        "escalations": list(data.ESCALATIONS.values()),
        "feedback": list(data.FEEDBACK.values()),
        "log": data.AUDIT_LOG,
        "archived_batches": len(data.AUDIT_ARCHIVE),
    })


@app.get("/api/admin/outbox", dependencies=[Depends(require_operator)])
def outbox():
    """The mocked email channel: one-time codes as they would reach an inbox.

    Demo stand-in for a real mail provider. Operator only.
    """
    return {"messages": list(data.OUTBOX)}
