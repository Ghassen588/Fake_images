"""Analyst workflow.

    open ──claim──▶ claimed ──approve──▶ closed
      ▲               │
      │ release       └──reject──▶ second_review ──confirm (another analyst)──▶ closed
      └───────────────────────────────┴──return (another analyst)

`label` (genuine / fraud / unknown) is kept apart from the decision: an expired but
genuine passport is rejected without being a fraud. Labels feed the evaluation.
"""
from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timezone

from app.core import db, vault
from app.services import audit
from app.services.cases import CaseError, NotFound

DECISIONS = ("approve", "reject")
LABELS = ("genuine", "fraud", "unknown")


def _row(conn: sqlite3.Connection, case_id: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone()
    if row is None:
        raise NotFound("No such case.")
    return row


def _note(conn: sqlite3.Connection, case_id: str, author: str, text: str) -> None:
    text = text.strip()
    if not 3 <= len(text) <= 2000:
        raise CaseError("Write between 3 and 2000 characters.")
    conn.execute("INSERT INTO notes (case_id, at, author, body) VALUES (?,?,?,?)",
                 (case_id, time.time(), author, vault.seal(text.encode(), f"{case_id}/note")))


def notes(case_id: str) -> list[dict]:
    with db.connect() as conn:
        rows = conn.execute("SELECT * FROM notes WHERE case_id = ? ORDER BY id", (case_id,)).fetchall()
    return [{"at": datetime.fromtimestamp(r["at"], timezone.utc).isoformat(), "author": r["author"],
             "text": vault.open_(r["body"], f"{case_id}/note").decode()} for r in rows]


def add_note(case_id: str, text: str, actor: str, ip: str = "") -> None:
    with db.connect(write=True) as conn:
        _row(conn, case_id)
        _note(conn, case_id, actor, text)
        audit.append(conn, actor, "case.note", case_id, ip)


def claim(case_id: str, actor: str, ip: str = "") -> None:
    with db.connect(write=True) as conn:
        if _row(conn, case_id)["status"] != "open":
            raise CaseError("This case is not open any more.")
        conn.execute("UPDATE cases SET status='claimed', assignee=? WHERE id=?", (actor, case_id))
        audit.append(conn, actor, "case.claim", case_id, ip)


def release(case_id: str, actor: str, is_admin: bool, ip: str = "") -> None:
    with db.connect(write=True) as conn:
        row = _row(conn, case_id)
        if row["status"] != "claimed" or (row["assignee"] != actor and not is_admin):
            raise CaseError("You have not claimed this case.")
        conn.execute("UPDATE cases SET status='open', assignee=NULL WHERE id=?", (case_id,))
        audit.append(conn, actor, "case.release", case_id, ip)


def decide(case_id: str, decision: str, label: str, reason: str, actor: str, ip: str = "") -> None:
    if decision not in DECISIONS or label not in LABELS:
        raise CaseError("Unknown decision or label.")
    if decision == "approve" and label == "fraud":
        raise CaseError("A case labelled fraud cannot be approved.")
    with db.connect(write=True) as conn:
        row = _row(conn, case_id)
        if row["status"] != "claimed" or row["assignee"] != actor:
            raise CaseError("Claim this case before deciding.")
        _note(conn, case_id, actor, reason)
        closed = decision == "approve"
        conn.execute("UPDATE cases SET status=?, assignee=NULL, decision=?, label=?, decided_by=?, closed_at=? WHERE id=?",
                     ("closed" if closed else "second_review", decision, label, actor, time.time() if closed else None, case_id))
        audit.append(conn, actor, "case.decide", case_id, ip, decision=decision, label=label)


def second_opinion(case_id: str, confirm: bool, reason: str, actor: str, ip: str = "") -> None:
    with db.connect(write=True) as conn:
        row = _row(conn, case_id)
        if row["status"] != "second_review":
            raise CaseError("This case is not waiting for a second opinion.")
        if row["decided_by"] == actor:
            raise CaseError("Another analyst must confirm your rejection.")
        _note(conn, case_id, actor, reason)
        if confirm:
            conn.execute("UPDATE cases SET status='closed', second_by=?, closed_at=? WHERE id=?", (actor, time.time(), case_id))
        else:
            conn.execute("UPDATE cases SET status='open', decision=NULL, label=NULL, decided_by=NULL WHERE id=?", (case_id,))
        audit.append(conn, actor, "case.second", case_id, ip, confirmed=confirm)
