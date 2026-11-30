"""How often fraud is caught and honest people are flagged, with 95% confidence intervals."""
from __future__ import annotations

import math

from app.core import db

MIN_PER_CLASS = 100        # below this, intervals are too wide to choose thresholds from


def wilson(hits: int, n: int) -> dict:
    """Proportion with its 95% Wilson interval (valid for small samples, unlike ±2σ)."""
    if n == 0:
        return {"hits": 0, "n": 0, "rate": None, "low": None, "high": None}
    z, p = 1.959964, hits / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"hits": hits, "n": n, "rate": round(p, 4), "low": round(max(0.0, mid - half), 4), "high": round(min(1.0, mid + half), 4)}


def summarize(rows: list[dict]) -> dict:
    """`rows`: {"label": genuine|fraud, "score": float, "recommendation": str}."""
    fraud = [r for r in rows if r["label"] == "fraud"]
    genuine = [r for r in rows if r["label"] == "genuine"]
    warnings = []
    if min(len(fraud), len(genuine)) < MIN_PER_CLASS:
        warnings.append(f"Only {len(fraud)} fraud and {len(genuine)} genuine samples; "
                        f"at least {MIN_PER_CLASS} of each are needed to choose thresholds.")
    rate = lambda group, test: wilson(sum(map(test, group)), len(group))
    return {
        "fraud": len(fraud), "genuine": len(genuine),
        "fraud_not_approved": rate(fraud, lambda r: r["recommendation"] != "approve"),
        "fraud_rejected": rate(fraud, lambda r: r["recommendation"] == "reject"),
        "genuine_not_approved": rate(genuine, lambda r: r["recommendation"] != "approve"),
        "genuine_rejected": rate(genuine, lambda r: r["recommendation"] == "reject"),
        "by_score": [{"score_at_least": t, "fraud_caught": rate(fraud, lambda r: r["score"] >= t),
                      "genuine_flagged": rate(genuine, lambda r: r["score"] >= t)} for t in range(10, 100, 10)],
        "warnings": warnings,
    }


def from_cases() -> dict:
    with db.connect() as conn:
        rows = [dict(r) for r in conn.execute("SELECT mode, label, score, recommendation FROM cases WHERE status = 'closed' "
                                              "AND label IN ('genuine', 'fraud') AND score IS NOT NULL")]
    out = {mode: summarize([r for r in rows if r["mode"] == mode]) for mode in ("passport", "image")}
    out["note"] = ("Measured on reviewed cases. Analysts saw the score before labelling, and fraud nobody noticed is "
                   "labelled genuine, so this flatters the system. Use scripts/evaluate.py on an independent set.")
    return out
