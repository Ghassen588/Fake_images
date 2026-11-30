import time

from tests.test_api import PASSWORD, _client, _png, sign_in


def test_dashboard_figures(monkeypatch):
    with _client(monkeypatch, demo=False, role=None) as c:
        sign_in(c, "bob", "analyst")
        sign_in(c, "ana", "analyst")
        empty = c.get("/api/dashboard?days=7").json()
        assert empty["scans"] == 0 and empty["median_hours"] is None and len(empty["daily"]) == 7
        a, b = [c.post("/api/analyze/image", files={"file": ("x.png", _png(col), "image/png")}).json()["scan_id"]
                for col in ((1, 2, 3), (200, 100, 50))]
        from app.core import db
        with db.connect(write=True) as conn:                       # the score said approve / reject ...
            conn.execute("UPDATE cases SET recommendation='approve' WHERE id=?", (a,))
            conn.execute("UPDATE cases SET due_at=? WHERE id=?", (time.time() - 60, b))
        c.post(f"/api/cases/{a}/claim")                            # ... and the analysts rejected it
        c.post(f"/api/cases/{a}/decision", json={"decision": "reject", "label": "fraud", "reason": "altered"})
        c.post("/api/auth/login", json={"username": "bob", "password": PASSWORD})
        assert c.post(f"/api/cases/{a}/second", json={"confirm": True, "reason": "agreed"}).status_code == 204
        d = c.get("/api/dashboard?days=7").json()
        assert (d["scans"], d["waiting"], d["late"]) == (2, 1, 1)
        assert d["fraud"] == {"hits": 1, "n": 1} and d["disagreement"] == {"hits": 1, "n": 1}
        assert d["daily"][-1]["approve"] == 1 and d["daily"][-1]["review"] == 1 and d["median_hours"] == 0.0
        assert c.get("/api/dashboard?days=0").status_code == 422
        sign_in(c, "sub", "submitter")
        assert c.get("/api/dashboard").status_code == 403
