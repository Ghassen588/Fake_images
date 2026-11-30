"""One risk score (0–100) and recommendation per scan, with the reasons behind it.

Each signal adds points; points combine as 100 × (1 − Π(1 − p/100)), so several weak
signals add up without any of them counting twice past 100. The points and thresholds
are in app/core/risk_rules.json (or the file named by FORGESCAN_RISK_RULES). They are
expert starting values, NOT fitted or validated: see scripts/evaluate.py.

Missing evidence is never read as innocence: if a check that should have run did not,
the recommendation is at least `review`. The recommendation does not decide anything;
an analyst does.
"""
from __future__ import annotations

import json
from pathlib import Path

from app.core import config

DEFAULT_RULES = Path(__file__).resolve().parents[1] / "core" / "risk_rules.json"
LABELS = {
    "specimen": "Specimen or sample document",
    "mrz_check_digits": "MRZ check digits fail",
    "date_logic": "Impossible dates",
    "printed_zone_fail": "Printed page disagrees with the MRZ",
    "printed_zone_warn": "A MRZ field was not found on the printed page",
    "number_format_fail": "No passport number",
    "number_format_warn": "Unusual passport-number format",
    "expired": "Document expired",
    "mrz_corrected": "MRZ needed OCR correction",
    "issuer_differs": "Issuer differs from nationality",
    "portrait_ai": "Portrait looks AI-generated",
    "portrait_edited": "Portrait looks edited",
    "ghost_mismatch": "The two portraits on the page show different people",
    "image_ai": "Image looks AI-generated",
    "image_edited": "Image looks edited",
    "editing_software": "Editing software in the file metadata",
    "same_number_other_person": "Passport number already seen with another identity",
    "same_face_other_person": "Face already seen with another identity",
    "same_image_other_person": "Near-identical image already seen with another identity",
}


def load_rules(path: Path | None = None) -> dict:
    path = path or (Path(config.settings.risk_rules) if config.settings.risk_rules else DEFAULT_RULES)
    rules = json.loads(path.read_text(encoding="utf-8"))
    if set(rules["points"]) != set(LABELS):
        raise ValueError(f"{path}: rule names must be exactly {sorted(LABELS)}")
    if any(not 0 <= v <= 100 for v in rules["points"].values()):
        raise ValueError(f"{path}: points must be between 0 and 100")
    t = rules["thresholds"]
    if not 0 < t["review"] < t["reject"] <= 100:
        raise ValueError(f"{path}: thresholds must satisfy 0 < review < reject <= 100")
    return rules


def _passport(report: dict, hit, gap) -> None:
    mrz = report.get("mrz") or {}
    if not mrz.get("found"):
        gap("No MRZ was read" if report["model"]["loaded"] else "The passport model is offline")
        return
    if not mrz["valid"]:
        hit("mrz_check_digits", detail=", ".join(c["label"] for c in mrz["checks"] if not c["ok"]))
    prep = mrz.get("preprocessing") or {}
    if prep.get("fused") or any(w.startswith("OCR correction") for w in mrz.get("warnings", [])):
        hit("mrz_corrected")
    f = mrz["fields"]
    if f["issuing_country"] != f["nationality"]:
        hit("issuer_differs", detail=f"{f['issuing_country'] or '?'} / {f['nationality'] or '?'}")

    doc = mrz.get("document_checks")
    if not doc:
        gap("Document checks did not run")
    else:
        for c in doc["checks"]:
            key, status = c["id"], c["status"]
            if key == "viz_mrz":
                if status == "skip":
                    gap("The printed page could not be compared with the MRZ")
                elif status in ("warn", "fail"):
                    hit(f"printed_zone_{status}", detail=c["detail"])
            elif key == "number_format":
                if status in ("warn", "fail"):
                    hit(f"number_format_{status}", detail=c["detail"])
            elif key == "expired" and status == "warn":
                hit("expired", detail=c["detail"])
            elif key in ("specimen", "date_logic") and status == "fail":
                hit(key, detail=c["detail"])

    portrait = report.get("portrait") or {"status": "unavailable"}
    if portrait["status"] != "ok":
        gap({"no_face": "No portrait was found on the page"}.get(portrait["status"], "The portrait check did not run"))
    elif portrait["verdict"] != "AUTHENTIC":
        hit("portrait_ai" if portrait["verdict"] == "AI_GENERATED" else "portrait_edited", portrait["confidence"])

    two = report.get("ghost") or {}
    if two.get("status") == "mismatch":
        hit("ghost_mismatch", detail=f"similarity {two['similarity']:.2f}")
    elif two.get("status") in ("unclear", "error"):
        gap("The two portraits on the page could not be compared")


def _image(report: dict, hit, gap) -> None:
    a = report.get("authenticity")
    if a is None:
        gap("The authenticity model is offline")
        return
    if a["verdict"] != "AUTHENTIC":
        hit("image_ai" if a["verdict"] == "AI_GENERATED" else "image_edited", a["confidence"])
    prep = (a.get("extra") or {}).get("preprocessing")
    if prep is not None and not prep["face_detected"]:
        gap("No face found: the model was trained on face portraits only")


def assess(report: dict, rules: dict | None = None) -> dict:
    rules = rules or load_rules()
    reasons: list[dict] = []
    gaps: list[str] = []

    def hit(rule: str, weight: float = 1.0, detail: str = "") -> None:
        points = round(rules["points"][rule] * max(0.0, min(1.0, weight)), 1)
        if points:
            reasons.append({"rule": rule, "label": LABELS[rule], "points": points, "detail": detail})

    (_passport if report["mode"] == "passport" else _image)(report, hit, gaps.append)
    software = report["forensics"]["metadata"]["software_signatures"]
    if software:
        hit("editing_software", detail=", ".join(software))
    for link in report.get("links") or []:
        if link.get("rule") and not any(r["rule"] == link["rule"] for r in reasons):
            hit(link["rule"], detail=f"see {link['case']}")

    clean = 1.0
    for r in reasons:
        clean *= 1 - r["points"] / 100
    score = round(100 * (1 - clean), 1)
    t = rules["thresholds"]
    advice = "reject" if score >= t["reject"] else "review" if score >= t["review"] or gaps else "approve"
    return {"score": score, "recommendation": advice, "reasons": sorted(reasons, key=lambda r: -r["points"]),
            "missing_evidence": gaps, "rules": rules["version"]}
