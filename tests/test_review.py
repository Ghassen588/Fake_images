import pytest

from tests.test_api import PASSWORD, _client, _png, sign_in


@pytest.fixture
def client(monkeypatch):
    with _client(monkeypatch, demo=False, role=None) as c:
        sign_in(c, "bob", "analyst")
        sign_in(c, "ana", "analyst")
        yield c


def _as(c, name):
    assert c.post("/api/auth/login", json={"username": name, "password": PASSWORD}).status_code == 200


def _scan(c):
    return c.post("/api/analyze/image", files={"file": ("x.png", _png(), "image/png")}).json()["scan_id"]


def _decide(c, case, **over):
    body = {"decision": "reject", "label": "fraud", "reason": "altered date of birth", **over}
    return c.post(f"/api/cases/{case}/decision", json=body).status_code


def test_rejection_needs_another_analyst(client):
    case = _scan(client)
    assert _decide(client, case) == 409                                    # not claimed
    assert client.post(f"/api/cases/{case}/claim").status_code == 204
    assert client.post(f"/api/cases/{case}/claim").status_code == 409
    assert _decide(client, case, reason=" ") == 409                        # a reason is required
    assert _decide(client, case, decision="approve") == 409                # fraud cannot be approved
    assert _decide(client, case) == 204
    second = {"confirm": True, "reason": "I agree"}
    assert client.post(f"/api/cases/{case}/second", json=second).status_code == 409
    _as(client, "bob")
    assert client.post(f"/api/cases/{case}/second", json=second).status_code == 204
    c = client.get(f"/api/cases/{case}").json()
    assert (c["status"], c["decision"], c["label"], c["decided_by"], c["second_by"]) == ("closed", "reject", "fraud", "ana", "bob")
    assert [n["text"] for n in c["notes"]] == ["altered date of birth", "I agree"]
    assert client.get("/api/cases?status=active").json()["total"] == 0
    assert client.get("/api/cases?status=closed").json()["total"] == 1


def test_return_to_queue_clears_the_decision(client):
    case = _scan(client)
    client.post(f"/api/cases/{case}/claim")
    _decide(client, case)
    _as(client, "bob")
    assert client.post(f"/api/cases/{case}/second", json={"confirm": False, "reason": "look again"}).status_code == 204
    c = client.get(f"/api/cases/{case}").json()
    assert c["status"] == "open" and c["decision"] is None and c["label"] is None


def test_claim_belongs_to_one_analyst(client):
    case = _scan(client)
    client.post(f"/api/cases/{case}/claim")
    _as(client, "bob")
    assert client.post(f"/api/cases/{case}/release").status_code == 409
    assert _decide(client, case) == 409
    sign_in(client, "aud", "auditor")
    assert client.post(f"/api/cases/{case}/notes", json={"text": "hello"}).status_code == 403
    assert client.get(f"/api/cases/{case}").status_code == 200
