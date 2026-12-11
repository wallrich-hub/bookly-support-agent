"""Mocked Bookly systems of record.

This module is the seam where a real deployment would hold HTTP clients for the
OMS, the payment processor and the ticketing system. Every function here is
written as if it were a network call with a typed response envelope, so that
swapping the body for `httpx.get(...)` is the only change required.

Design note: these are the *system* APIs. They are deliberately NOT the same
surface as the agent's tools. See app/tools/definitions.py for the narrower,
intent-shaped tool layer that the model is actually allowed to call.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
import uuid
from datetime import datetime, timezone  # noqa: F401  (audit timestamps)
from typing import Any

from . import data, wire
from .oms import OmsUnavailable, get_oms
from .payments import PaymentError, get_gateway  # noqa: F401
from ..policy import engine


def _audit(action: str, payload: dict[str, Any], result: str) -> None:
    data.AUDIT_LOG.append(
        {
            "at": datetime.now(timezone.utc).isoformat(),
            "action": action,
            "payload": payload,
            "result": result,
        }
    )


def archive_audit_log(reason: str) -> int:
    """File the live audit log in AUDIT_ARCHIVE and start a fresh one.

    Nothing is deleted. The fresh log opens with an entry saying why, so a
    reset is itself on the record.
    """
    entries = list(data.AUDIT_LOG)
    data.AUDIT_ARCHIVE.append({
        "archived_at": datetime.now(timezone.utc).isoformat(),
        "reason": reason,
        "entries": entries,
    })
    data.AUDIT_LOG.clear()
    _audit("archive_audit_log", {"reason": reason, "entries": len(entries)}, "archived")
    return len(entries)


def _ok(payload: Any) -> dict[str, Any]:
    return {"ok": True, "data": payload}


def _err(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "error": {"code": code, "message": message}}


# --- Identity --------------------------------------------------------------


VERIFICATION_TTL_SECONDS = 600
MAX_CODE_SENDS = 5               # per address, per SEND_WINDOW_SECONDS
SEND_WINDOW_SECONDS = 900
MAX_PENDING_VERIFICATIONS = 10_000
_CODE_KEY = secrets.token_bytes(32)
_VERIFY_LOCK = threading.Lock()


def _now() -> float:
    return time.time()


def _code_digest(email: str, code: str) -> str:
    return hmac.new(_CODE_KEY, f"{email}|{code}".encode(), hashlib.sha256).hexdigest()


def send_verification_code(email: str, chat_id: str) -> dict[str, Any]:
    """POST /v1/auth/verification-code

    Emails a one-time code to the account on this address. Returns the same
    shape whether or not an account exists, and records a pending entry
    either way, so the code step cannot be used to enumerate accounts.

    The pending code belongs to the chat that asked for it: another chat
    giving the same address gets its own code and cannot spend, replace or
    lock out this one.
    """
    addr = (email or "").strip().lower()
    since = wire.mark()
    customer = get_oms().get_customer_by_email(addr)
    # The trace panel is shown to whoever is typing: it must not say either.
    wire.conceal(since, "looked up")
    now = _now()
    with _VERIFY_LOCK:
        _sweep_verification_state(now)
        sends = [t for t in data.VERIFICATION_SENDS.get(addr, [])
                 if now - t < SEND_WINDOW_SECONDS]
        if len(sends) >= MAX_CODE_SENDS:
            data.VERIFICATION_SENDS[addr] = sends
            result = "throttled"
        else:
            sends.append(now)
            data.VERIFICATION_SENDS[addr] = sends
            code = f"{secrets.randbelow(10**6):06d}"
            data.VERIFICATION_CODES[(chat_id, addr)] = {
                "customer_id": customer["customer_id"] if customer else None,
                "code_digest": _code_digest(addr, code) if customer else None,
                "expires_at": now + VERIFICATION_TTL_SECONDS,
                "attempts": 0,
            }
            if customer:
                data.OUTBOX.append({
                    "to": customer["email"],
                    "kind": "verification_code",
                    "code": code,
                    "at": datetime.now(timezone.utc).isoformat(),
                })
            result = "sent_if_exists"
    _audit("send_verification_code", {"email": addr}, result)
    return _ok({"sent": True, "expires_minutes": VERIFICATION_TTL_SECONDS // 60})


def _sweep_verification_state(now: float) -> None:
    """Drop expired codes and stale send counters, then hold both to a cap.

    Callers can name any address, so neither store may grow without bound.
    """
    for key in [k for k, r in data.VERIFICATION_CODES.items() if now > r["expires_at"]]:
        del data.VERIFICATION_CODES[key]
    for addr in [a for a, ts in data.VERIFICATION_SENDS.items()
                 if not any(now - t < SEND_WINDOW_SECONDS for t in ts)]:
        del data.VERIFICATION_SENDS[addr]
    for store in (data.VERIFICATION_CODES, data.VERIFICATION_SENDS):
        while len(store) >= MAX_PENDING_VERIFICATIONS:
            del store[next(iter(store))]          # oldest first


def check_verification_code(email: str, code: str, chat_id: str) -> dict[str, Any]:
    """POST /v1/auth/verification-code/check  (one use per code)"""
    addr = (email or "").strip().lower()
    supplied = "".join(str(code or "").split())
    with _VERIFY_LOCK:
        key = (chat_id, addr)
        record = data.VERIFICATION_CODES.get(key)
        matches = bool(record and record.get("code_digest") and hmac.compare_digest(
            record["code_digest"], _code_digest(addr, supplied)))
        decision = engine.evaluate_verification(record, matches, _now())
        if decision.allowed or decision.code == "code_expired":
            data.VERIFICATION_CODES.pop(key, None)
        elif decision.code == "code_mismatch":
            record["attempts"] = record.get("attempts", 0) + 1
    if not decision.allowed:
        _audit("check_verification_code", {"email": addr}, decision.code)
        return _err(decision.code, decision.reason)
    customer = get_oms().get_customer_by_email(addr)
    if not customer or customer["customer_id"] != decision.facts["customer_id"]:
        _audit("check_verification_code", {"email": addr}, "customer_changed")
        return _err("code_mismatch", "That code did not match.")
    _audit("check_verification_code", {"email": addr}, "verified")
    return _ok(customer)


def get_customer_by_email(email: str) -> dict[str, Any]:
    """GET /v1/customers?email="""
    customer = get_oms().get_customer_by_email(email)
    if customer is None:
        return _err("customer_not_found", f"No Bookly account found for {email}.")
    return _ok(customer)


# --- Orders ----------------------------------------------------------------


def list_orders(customer_id: str, open_only: bool = False) -> dict[str, Any]:
    """GET /v1/orders?customer_id=&open_only="""
    rows = get_oms().list_orders(customer_id)
    if open_only:
        rows = [o for o in rows if o["status"] in ("processing", "shipped")]
    return _ok(rows)


def get_order(order_id: str) -> dict[str, Any]:
    """GET /v1/orders/{order_id}"""
    order = get_oms().get_order(order_id)
    if not order:
        return _err("order_not_found", f"No order {order_id}.")
    return _ok(order)


def cancel_order(order_id: str) -> dict[str, Any]:
    """POST /v1/orders/{order_id}/cancel  (idempotent on order_id)

    Status only. The refund is a separate call, with its own idempotency key,
    and this function never makes it. Replaying a cancel returns the cancelled
    order and does not write a second record.
    """
    try:
        current = get_oms().get_order(order_id)
    except OmsUnavailable as exc:
        _audit("cancel_order", {"order_id": order_id}, f"failed: {exc}")
        return _err("oms_unavailable", str(exc))
    if not current:
        return _err("order_not_found", f"No order {order_id}.")
    if current.get("status") == "cancelled":
        _audit("cancel_order", {"order_id": order_id}, "replayed")
        return _ok({**current, "replayed": True})
    try:
        cancelled = get_oms().cancel_order(order_id)
    except OmsUnavailable as exc:
        _audit("cancel_order", {"order_id": order_id}, f"failed: {exc}")
        return _err("oms_unavailable", str(exc))
    if not cancelled:
        _audit("cancel_order", {"order_id": order_id}, "failed")
        return _err("cancel_failed", f"Could not cancel {order_id}.")
    _audit("cancel_order", {"order_id": order_id}, "cancelled")
    return _ok(cancelled)


def get_shipment(tracking_id: str) -> dict[str, Any]:
    """GET /v1/shipments/{tracking_id}"""
    ship = get_oms().get_shipment(tracking_id)
    if not ship:
        return _err("shipment_not_found", f"No shipment {tracking_id}.")
    return _ok(ship)


# --- Returns and refunds (side-effecting, idempotent) ----------------------


def _idem(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


_RETURNS_LOCK = threading.Lock()
_REFUND_LOCKS: dict[str, threading.Lock] = {}
_REFUND_LOCKS_GUARD = threading.Lock()


def _refund_lock(rma: str) -> threading.Lock:
    with _REFUND_LOCKS_GUARD:
        return _REFUND_LOCKS.setdefault(rma, threading.Lock())


def create_return(order_id: str, sku: str, reason: str) -> dict[str, Any]:
    """POST /v1/returns  (idempotent on order_id + canonical sku)

    One return per order line. The key and the RMA are both derived from the
    order and the normalised SKU, so "978-0571366897" and "9780571366897" are
    the same return, and two sessions racing for it get the same RMA - which
    is the refund's idempotency key.
    """
    order_key = (order_id or "").strip().upper()
    canonical = engine.normalise_sku(sku)
    key = _idem(order_key, canonical)
    with _RETURNS_LOCK:
        if key in data.RETURNS:
            _audit("create_return", {"order_id": order_key, "sku": sku}, "replayed")
            return _ok({**data.RETURNS[key], "replayed": True})
        rma = f"RMA-{_idem('rma', order_key, canonical)[:10].upper()}"
        record = {
            "rma": rma,
            "order_id": order_key,
            "sku": sku,
            "reason": reason,
            "status": "awaiting_shipment",
            "label_url": f"https://bookly.example/labels/{rma}.pdf",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        data.RETURNS[key] = record
    _audit("create_return", {"order_id": order_key, "sku": sku, "reason": reason}, rma)
    return _ok(record)


def issue_refund(order_id: str, amount_gbp: float, rma: str,
                 payment_intent_id: str | None = None) -> dict[str, Any]:
    """Move the money, through whichever gateway is configured.

    Two layers of idempotency, deliberately. The local check short-circuits a
    replay without a network call; the gateway is ALSO given the RMA as an
    idempotency key, so a replay that gets past us (different process, restarted
    server) still cannot double-refund. Belt and braces on the irreversible step.
    """
    # Held across the check, the gateway call and the insert, so two sessions
    # with the same RMA cannot both get past the local check.
    with _refund_lock(rma):
        if rma in data.REFUNDS:
            _audit("issue_refund", {"rma": rma}, "replayed")
            return _ok({**data.REFUNDS[rma], "replayed": True})

        try:
            result = get_gateway().refund(
                order_id=order_id, amount_gbp=amount_gbp, rma=rma,
                payment_intent_id=payment_intent_id,
            )
        except PaymentError as exc:
            # Never fabricate a refund record for money that did not move.
            _audit("issue_refund", {"order_id": order_id, "rma": rma}, f"failed: {exc}")
            return _err("refund_failed", str(exc))

        record = {
            **result,
            "order_id": order_id,
            "rma": rma,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        data.REFUNDS[rma] = record
        _audit("issue_refund",
               {"order_id": order_id, "amount_gbp": amount_gbp, "provider": result["provider"]},
               record["refund_id"])
        return _ok(record)


# --- Account ---------------------------------------------------------------


def send_password_reset(email: str) -> dict[str, Any]:
    """POST /v1/auth/password-reset

    Deliberately returns the same shape whether or not the account exists, so
    the agent cannot be used as an account-enumeration oracle.
    """
    data.PASSWORD_RESETS.append(
        {"email": email, "at": datetime.now(timezone.utc).isoformat()}
    )
    _audit("send_password_reset", {"email": email}, "sent_if_exists")
    return _ok({"sent": True, "expires_minutes": 30})


# --- Human handoff ---------------------------------------------------------


def record_reply_feedback(
    session_id: str, reply_id: str, reply_text: str, rating: str,
) -> dict[str, Any]:
    """POST /v1/feedback  (idempotent on session + reply + rating)

    A record of what the customer thought of one reply. Nothing here moves
    money, cancels an order, or calls the payment gateway. A second click of
    the same thumb replays the same record.
    """
    payload = {
        "session_id": session_id,
        "reply_id": reply_id,
        "reply_text": reply_text,
        "rating": rating,
    }
    key = f"{session_id}|{reply_id}|{rating}"
    if key in data.FEEDBACK:
        _audit("record_reply_feedback", payload, "replayed")
        return _ok({**data.FEEDBACK[key], "replayed": True})
    record = {**payload, "at": datetime.now(timezone.utc).isoformat()}
    data.FEEDBACK[key] = record
    _audit("record_reply_feedback", payload, "recorded")
    return _ok(record)


def create_escalation(
    reason: str, summary: str, customer_id: str | None, transcript: list[dict]
) -> dict[str, Any]:
    """POST /v1/escalations -> ticketing system"""
    ticket = f"TKT-{uuid.uuid4().hex[:6].upper()}"
    data.ESCALATIONS[ticket] = {
        "ticket_id": ticket,
        "reason": reason,
        "summary": summary,
        "customer_id": customer_id,
        "priority": "high" if reason in ("policy_gap", "guardrail_block") else "normal",
        "transcript_turns": len(transcript),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _audit("create_escalation", {"reason": reason}, ticket)
    return _ok(data.ESCALATIONS[ticket])
