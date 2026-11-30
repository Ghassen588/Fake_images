"""Groups of linked cases. A *ring* is a connected group where at least one link joins two
different identities (one person on several passports, one number under several names);
a group without such a link is usually somebody submitting the same document again.

Only case ids and review data leave this module, no personal data."""
from __future__ import annotations

from app.core import db

MAX_CASES = 300


def graph(rings_only: bool = True) -> dict:
    with db.connect() as conn:
        merged: dict[tuple[str, str], dict] = {}
        for r in conn.execute("SELECT case_id, other_id, kind, other_person FROM links"):
            edge = merged.setdefault(tuple(sorted((r["case_id"], r["other_id"]))), {"kinds": set(), "other_person": False})
            edge["kinds"].add(r["kind"])
            edge["other_person"] |= bool(r["other_person"])
        info = {r["id"]: dict(r) for r in conn.execute("SELECT id, mode, score, recommendation, status, label FROM cases")}

    parent = {c: c for pair in merged for c in pair}

    def root(c: str) -> str:
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c

    for a, b in merged:
        parent[root(a)] = root(b)
    groups: dict[str, dict] = {}
    for c in parent:
        groups.setdefault(root(c), {"cases": [], "edges": [], "ring": False})["cases"].append(c)
    for (a, b), e in merged.items():
        g = groups[root(a)]
        g["edges"].append({"a": a, "b": b, "kinds": sorted(e["kinds"]), "other_person": e["other_person"]})
        g["ring"] |= e["other_person"]

    chosen = [g for g in groups.values() if g["ring"] or not rings_only]
    for g in chosen:
        g["cases"] = [info[c] for c in sorted(g["cases"])]
        g["fraud"] = sum(c["label"] == "fraud" for c in g["cases"])
        g["max_score"] = max((c["score"] or 0 for c in g["cases"]))
    chosen.sort(key=lambda g: (-g["ring"], -len(g["cases"]), -g["max_score"]))
    shown, count = [], 0
    for g in chosen:                           # whole groups only: a cut group would mislead
        if count + len(g["cases"]) <= MAX_CASES:
            shown.append(g)
            count += len(g["cases"])
    return {"groups": shown, "hidden": len(chosen) - len(shown)}
