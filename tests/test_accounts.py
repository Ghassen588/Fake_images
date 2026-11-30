import sqlite3

import pytest

from tests.test_api import PASSWORD, _client, _png, sign_in


@pytest.fixture
def anon(monkeypatch):
    with _client(monkeypatch, demo=False, role=None) as c:
        yield c


def _scan(c):
    return c.post("/api/analyze/image", files={"file": ("x.png", _png(), "image/png")})


def test_everything_needs_a_session(anon):
    assert anon.get("/").status_code == 200
    for path in ("/api/health", "/api/auth/me", "/api/users", "/api/audit"):
        assert anon.get(path).status_code == 401
    assert _scan(anon).status_code == 401


def test_roles(anon):
    sign_in(anon, "auditor1", "auditor")
    assert anon.get("/api/audit").json()["integrity"]["intact"]
    assert anon.get("/api/users").status_code == 403 and _scan(anon).status_code == 403
    sign_in(anon, "submitter1", "submitter")
    body = _scan(anon).json()
    assert body["received"] and "forensics" not in body and "authenticity" not in body
    assert anon.get("/api/audit").status_code == 403


def test_last_admin_password_rule_and_logout(anon):
    sign_in(anon, "boss", "admin")
    users = {u["username"]: u for u in anon.get("/api/users").json()}
    r = anon.patch(f"/api/users/{users['boss']['id']}", json={"active": False})
    assert r.status_code == 422 and anon.get("/api/auth/me").status_code == 200
    assert anon.post("/api/users", json={"username": "ana", "password": "short", "role": "analyst"}).status_code == 422
    assert anon.post("/api/auth/logout").status_code == 204
    assert anon.get("/api/auth/me").status_code == 401


def test_login_throttle(anon):
    sign_in(anon, "victim", "analyst")
    codes = [anon.post("/api/auth/login", json={"username": "victim", "password": "wrong wrong wrong"}).status_code for _ in range(6)]
    assert codes == [401] * 5 + [429]
    assert anon.post("/api/auth/login", json={"username": "victim", "password": PASSWORD}).status_code == 429


def test_cross_site_post_is_refused(anon):
    sign_in(anon, "ana", "analyst")
    assert anon.post("/api/auth/logout", headers={"Origin": "https://evil.example"}).status_code == 403
    assert anon.post("/api/auth/logout", headers={"Origin": "http://testserver"}).status_code == 204


def test_audit_chain_detects_tampering(anon):
    from app.core import db
    from app.services import audit
    sign_in(anon, "ana", "analyst")
    assert audit.verify()["intact"]
    with db.connect() as conn, pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE audit SET actor='x'")
    with db.connect() as conn:
        conn.execute("DROP TRIGGER audit_no_update")
        conn.execute("UPDATE audit SET actor='x' WHERE id=1")
    assert audit.verify() == {"intact": False, "entries": 0, "broken_at": 1}


def test_wrong_key_is_refused(anon, monkeypatch):
    from app.core import db
    monkeypatch.setenv("FORGESCAN_DATA_KEY", "A" * 43 + "=")
    with pytest.raises(RuntimeError, match="does not match"):
        db.init()
