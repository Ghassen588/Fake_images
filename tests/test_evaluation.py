import importlib.util
from pathlib import Path

import pytest

from app.services import evaluation
from tests.test_api import _client, _png, sign_in


def test_wilson_interval():
    w = evaluation.wilson(8, 10)
    assert (w["rate"], w["low"], w["high"]) == (0.8, 0.4902, 0.9433)
    assert evaluation.wilson(0, 0)["rate"] is None
    assert evaluation.wilson(10, 10)["low"] < 0.75          # 10 of 10 is not proof of 100%


def test_summary():
    rows = [{"label": "fraud", "score": 80, "recommendation": "reject"}, {"label": "fraud", "score": 0, "recommendation": "approve"},
            {"label": "genuine", "score": 30, "recommendation": "review"}]
    s = evaluation.summarize(rows)
    assert s["fraud_not_approved"]["hits"] == 1 and s["genuine_not_approved"]["hits"] == 1 and s["genuine_rejected"]["hits"] == 0
    assert s["by_score"][2] == {"score_at_least": 30, "fraud_caught": evaluation.wilson(1, 2), "genuine_flagged": evaluation.wilson(1, 1)}
    assert s["warnings"]


def test_endpoint_uses_closed_labelled_cases(monkeypatch):
    with _client(monkeypatch, demo=False) as c:
        case = c.post("/api/analyze/image", files={"file": ("x.png", _png(), "image/png")}).json()["scan_id"]
        assert c.get("/api/evaluation").json()["image"]["genuine"] == 0
        c.post(f"/api/cases/{case}/claim")
        c.post(f"/api/cases/{case}/decision", json={"decision": "approve", "label": "genuine", "reason": "checked in person"})
        assert c.get("/api/evaluation").json()["image"]["genuine"] == 1
        sign_in(c, "ana", "analyst")
        assert c.get("/api/evaluation").status_code == 403


def test_manifest_refuses_leaks_and_repeats(tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("evaluate", path)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    (tmp_path / "a.png").write_bytes(_png())
    (tmp_path / "b.png").write_bytes(_png())
    m = tmp_path / "m.csv"
    m.write_text("path,mode,label\na.png,image,genuine\n")
    assert len(ev.load_manifest(m, set())) == 1
    import hashlib
    with pytest.raises(SystemExit, match="tuning"):
        ev.load_manifest(m, {hashlib.sha256(_png()).hexdigest()})
    m.write_text("path,mode,label\na.png,image,genuine\nb.png,image,fraud\n")
    with pytest.raises(SystemExit, match="same image"):
        ev.load_manifest(m, set())
