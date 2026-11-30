import time

import pytest

from tests.test_api import _client, _png, sign_in


@pytest.fixture
def client(monkeypatch):
    with _client(monkeypatch, demo=False) as c:
        yield c


def _scan(c, color=(30, 120, 200)) -> str:
    r = c.post("/api/analyze/image", files={"file": ("secret-name.png", _png(color), "image/png")})
    assert r.status_code == 200
    return r.json()["scan_id"]


def test_case_round_trip_is_encrypted_on_disk(client):
    from app.core import config
    case_id = _scan(client)
    assert client.get("/api/cases").json()["total"] == 1
    case = client.get(f"/api/cases/{case_id}").json()
    assert case["report"]["file"]["name"] == "secret-name.png" and "heatmap" not in case["report"]["forensics"]["ela"]
    img = client.get(f"/api/cases/{case_id}/image")
    assert img.content == _png() and img.headers["content-type"] == "image/png"
    folder = config.settings.data_dir
    assert b"secret-name" not in (folder / "forgescan.db").read_bytes()
    assert not (folder / "images" / f"{case_id}.bin").read_bytes().count(b"PNG")


def test_access_rules_and_delete(client):
    case_id = _scan(client)
    assert client.delete(f"/api/cases/{case_id}").status_code == 204
    assert client.get(f"/api/cases/{case_id}").status_code == 404
    assert client.get("/api/cases/..%2F..%2Fx/image").status_code == 404
    sign_in(client, "sub", "submitter")
    assert client.get("/api/cases").status_code == 403


def test_retention(client):
    from app.core import config
    from app.services import cases
    case_id = _scan(client)
    assert cases.purge() == {"images": 0, "faces": 0, "cases": 0, "orphans": 0}
    later = time.time() + (config.settings.image_retention_days + 1) * 86400
    assert cases.purge(later)["images"] == 1
    assert client.get(f"/api/cases/{case_id}/image").status_code == 404
    assert client.get(f"/api/cases/{case_id}").status_code == 200
    assert cases.purge(time.time() + (config.settings.case_retention_days + 1) * 86400)["cases"] == 1
    assert client.get("/api/cases").json()["total"] == 0


def test_blob_is_bound_to_its_case():
    from cryptography.exceptions import InvalidTag
    from app.core import vault
    with pytest.raises(InvalidTag):
        vault.open_(vault.seal(b"x", "a/report"), "b/report")


def test_simulated_results_are_not_stored(monkeypatch):
    with _client(monkeypatch, demo=True) as c:
        _scan(c)
        assert c.get("/api/cases").json()["total"] == 0
