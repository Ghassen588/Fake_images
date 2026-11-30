import json

import pytest

from app.services import risk


def _check(id_, status="pass"):
    return {"id": id_, "label": id_, "status": status, "detail": ""}


def _passport(**over):
    statuses = {"specimen": "pass", "date_logic": "pass", "expired": "pass", "number_format": "pass", "viz_mrz": "pass"}
    statuses.update(over.pop("checks", {}))
    report = {
        "mode": "passport", "model": {"loaded": True}, "forensics": {"metadata": {"software_signatures": []}},
        "mrz": {"found": True, "valid": True, "checks": [], "warnings": [], "fields": {"issuing_country": "D", "nationality": "D"},
                "document_checks": {"checks": [_check(k, v) for k, v in statuses.items()]}},
        "portrait": {"status": "ok", "verdict": "AUTHENTIC", "confidence": 0.9},
    }
    report.update(over)
    return report


def test_clean_document_is_approved():
    r = risk.assess(_passport())
    assert r["score"] == 0 and r["recommendation"] == "approve" and not r["reasons"]


def test_specimen_is_rejected():
    assert risk.assess(_passport(checks={"specimen": "fail"}))["recommendation"] == "reject"


@pytest.mark.parametrize("over", [
    {"portrait": {"status": "no_face"}}, {"portrait": None}, {"checks": {"viz_mrz": "skip"}}, {"mrz": {"found": False}},
])
def test_missing_evidence_is_never_approved(over):
    r = risk.assess(_passport(**over))
    assert r["score"] == 0 and r["recommendation"] == "review" and r["missing_evidence"]


def test_points_combine_without_exceeding_100():
    r = risk.assess(_passport(checks={"viz_mrz": "fail", "date_logic": "fail"}))
    assert r["score"] == 88.0 and r["recommendation"] == "reject"      # 1 - 0.3 * 0.4


def test_portrait_model_alone_cannot_reject():
    r = risk.assess(_passport(portrait={"status": "ok", "verdict": "AI_GENERATED", "confidence": 1.0}))
    assert r["score"] == 30 and r["recommendation"] == "review"


def test_image_mode():
    report = {"mode": "image", "model": {"loaded": True}, "forensics": {"metadata": {"software_signatures": ["gimp"]}},
              "authenticity": {"verdict": "MANIPULATED", "confidence": 0.5, "extra": {}}}
    r = risk.assess(report)
    assert r["score"] == 55.0 and [x["rule"] for x in r["reasons"]] == ["image_edited", "editing_software"]


def test_bad_rules_are_refused(tmp_path):
    rules = risk.load_rules(risk.DEFAULT_RULES)
    rules["thresholds"] = {"review": 80, "reject": 50}
    path = tmp_path / "r.json"
    path.write_text(json.dumps(rules))
    with pytest.raises(ValueError, match="thresholds"):
        risk.load_rules(path)


def test_portrait_is_checked_on_the_passport(monkeypatch):
    from PIL import Image
    from app.detectors.base import AuthenticityResult, CountryResult, Verdict
    from app.services import analysis
    seen = []

    class Model:
        loaded, simulated = True, False

        def predict(self, image):
            seen.append(image.size)
            return AuthenticityResult(Verdict.MANIPULATED, 0.8, {}, {"preprocessing": {"face_detected": True}})

    result = CountryResult("D", 0.9, {"preprocessing": {"variant": "rotate90"}})
    out = analysis.check_portrait(Image.new("RGB", (300, 200)), result, Model())
    assert out["status"] == "ok" and out["verdict"] == "MANIPULATED" and seen == [(200, 300)]
    assert analysis.check_portrait(Image.new("RGB", (3, 2)), None, Model())["status"] == "unavailable"


def test_one_field_missing_from_the_printed_page_always_reaches_a_human():
    # e.g. only the birth date changed in the MRZ: found by a small evaluation run, it used to be approved
    assert risk.assess(_passport(checks={"viz_mrz": "warn"}))["recommendation"] == "review"


@pytest.mark.parametrize("cosine, width, status", [(0.6, 80, "match"), (0.28, 80, "unclear"), (0.04, 80, "mismatch"), (0.04, 30, "none")])
def test_ghost_portrait(monkeypatch, cosine, width, status):
    import numpy as np
    from PIL import Image
    from app.services import duplicates, ghost

    class Fake:
        available = True

        def faces(self, rgb, side, limit):
            return [([0, 0, 200, 260], np.array([1.0, 0.0])), ([900, 0, width, width], np.array([cosine, (1 - cosine**2) ** 0.5]))]

    monkeypatch.setattr(duplicates, "encoder", lambda: Fake())
    out = ghost.check(Image.new("RGB", (1280, 900)))
    assert out["status"] == status
    r = risk.assess(_passport(ghost=out))
    assert r["recommendation"] == {"match": "approve", "none": "approve"}.get(status, "review")
    assert (r["score"] == 60) == (status == "mismatch")
