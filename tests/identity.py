"""Sign a test session in the way a customer would: email, then emailed code."""
from __future__ import annotations

from app.backend import data


def latest_code(email: str) -> str:
    sent = [m for m in data.OUTBOX if m["to"] == email.lower()]
    assert sent, f"no code was emailed to {email}"
    return sent[-1]["code"]


def sign_in(agent, session, email: str):
    """Returns the turn on which the code was accepted."""
    first = agent.handle(session, email)
    assert not session.verified.get("customer_id"), "an email alone must not verify"
    assert "identify_customer" in [st["tool"] for st in first.trace]
    return agent.handle(session, latest_code(email))
