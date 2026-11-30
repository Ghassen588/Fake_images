"""Figures for the operations dashboard. Counts only, no personal data."""
from __future__ import annotations

import statistics
import time
from collections import Counter
from datetime import datetime, timedelta, timezone

from app.core import db, vault
from app.services.risk import LABELS

MAX_REPORTS = 500          # newest reports opened to count the reasons


def build(days: int, now: float | None = None) -> dict:
    now = now or time.time()
    today = datetime.fromtimestamp(now, timezone.utc).date()
    first = today - timedelta(days=days - 1)
    since = datetime(first.year, first.month, first.day, tzinfo=timezone.utc).timestamp()
    with db.connect() as conn:
        rows = conn.execute("SELECT created_at, closed_at, recommendation, status, decision, label FROM cases "
                            "WHERE created_at >= ?", (since,)).fetchall()
        waiting, late = conn.execute("SELECT COUNT(*), COALESCE(SUM(due_at < ?), 0) FROM cases WHERE status <> 'closed'", (now,)).fetchone()
        reports = conn.execute("SELECT id, report FROM cases WHERE created_at >= ? ORDER BY created_at DESC LIMIT ?",
                               (since, MAX_REPORTS)).fetchall()

    daily = {(first + timedelta(days=i)).isoformat(): {"approve": 0, "review": 0, "reject": 0} for i in range(days)}
    for r in rows:
        day = daily.get(datetime.fromtimestamp(r["created_at"], timezone.utc).date().isoformat())
        if day is not None and r["recommendation"] in day:
            day[r["recommendation"]] += 1

    closed = [r for r in rows if r["status"] == "closed"]
    hours = [(r["closed_at"] - r["created_at"]) / 3600 for r in closed]
    labelled = [r for r in closed if r["label"] in ("genuine", "fraud")]
    clear = [r for r in closed if r["recommendation"] in ("approve", "reject")]     # "review" takes no side
    reasons: Counter[str] = Counter()
    for r in reports:
        found = vault.open_json(r["report"], f"{r['id']}/report").get("risk") or {}
        reasons.update(x["rule"] for x in found.get("reasons", []))
    return {
        "days": days,
        "scans": len(rows),
        "waiting": waiting,
        "late": late,
        "median_hours": round(statistics.median(hours), 1) if hours else None,
        "fraud": {"hits": sum(r["label"] == "fraud" for r in labelled), "n": len(labelled)},
        "disagreement": {"hits": sum(r["decision"] != r["recommendation"] for r in clear), "n": len(clear)},
        "daily": [{"day": d, **v} for d, v in daily.items()],
        "reasons": [{"label": LABELS.get(rule, rule), "count": n} for rule, n in reasons.most_common(8)],
        "reasons_from": len(reports),
    }
