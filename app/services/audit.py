"""Append-only audit log. Every entry is chained to the previous one with a keyed MAC, so
an edited, removed or reordered entry breaks verification. Removing the *last* entries
cannot be detected from inside the database: export the head regularly if that matters.

Never put personal data in an entry: only account names, case ids and short codes."""
from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
from datetime import datetime, timezone

from app.core import db, keys


def _mac(previous: str, at: str, actor: str, action: str, target: str, ip: str, detail: str) -> str:
    payload = json.dumps([previous, at, actor, action, target, ip, detail], ensure_ascii=True)
    return hmac.new(keys.derive("audit"), payload.encode(), hashlib.sha256).hexdigest()


def append(conn: sqlite3.Connection, actor: str, action: str, target: str = "", ip: str = "", **detail) -> None:
    """Call inside a write transaction, so the entry commits with the change it records."""
    last = conn.execute("SELECT mac FROM audit ORDER BY id DESC LIMIT 1").fetchone()
    at = datetime.now(timezone.utc).isoformat()
    text = json.dumps(detail, sort_keys=True)
    mac = _mac(last["mac"] if last else "", at, actor, action, target, ip, text)
    conn.execute("INSERT INTO audit (at, actor, action, target, ip, detail, mac) VALUES (?,?,?,?,?,?,?)",
                 (at, actor, action, target, ip, text, mac))


def record(actor: str, action: str, target: str = "", ip: str = "", **detail) -> None:
    with db.connect(write=True) as conn:
        append(conn, actor, action, target, ip, **detail)


def entries(limit: int = 100, before: int | None = None) -> list[dict]:
    with db.connect() as conn:
        rows = conn.execute("SELECT id, at, actor, action, target, ip, detail FROM audit WHERE id < ? ORDER BY id DESC LIMIT ?",
                            (before or 2**62, limit)).fetchall()
    return [{**dict(r), "detail": json.loads(r["detail"])} for r in rows]


def verify() -> dict:
    previous, count = "", 0
    with db.connect() as conn:
        for r in conn.execute("SELECT * FROM audit ORDER BY id"):
            good = _mac(previous, r["at"], r["actor"], r["action"], r["target"], r["ip"], r["detail"])
            if not hmac.compare_digest(good, r["mac"]):
                return {"intact": False, "entries": count, "broken_at": r["id"]}
            previous, count = r["mac"], count + 1
    return {"intact": True, "entries": count, "broken_at": None}
