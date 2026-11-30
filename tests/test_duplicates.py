import io
import time

import numpy as np
import pytest
from PIL import Image

from app.services import duplicates
from tests.test_api import _client


def _photo(seed: int, quality: int = 95, size=(400, 300)) -> bytes:
    small = np.random.default_rng(seed).integers(0, 255, (12, 16, 3), np.uint8)
    buf = io.BytesIO()
    Image.fromarray(small).resize((400, 300), Image.BICUBIC).resize(size, Image.BICUBIC).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _report(sha: str, name="KASKEL HARIMAN", birth="1993-10-02", number="C98VN52LP", valid=True, case="PSP-20260101-A1"):
    surname, given = name.split(" ", 1)
    return {"scan_id": case, "mode": "passport", "file": {"sha256": sha, "format": "JPEG"}, "model": {"loaded": True, "simulated": False},
            "forensics": {"ela": {}, "metadata": {"software_signatures": []}}, "portrait": None,
            "mrz": {"found": True, "valid": valid, "checks": [], "warnings": [],
                    "fields": {"surname": surname, "given_names": given, "birth_date": birth, "passport_number": number,
                               "issuing_country": "D", "nationality": "D"}}}


@pytest.fixture
def client(monkeypatch):
    with _client(monkeypatch, demo=False) as c:
        yield c


def _store(report, data):
    from app.services import cases
    cases.store(report, data, "tester")
    return {x["kind"]: x for x in report["links"]}, {r["rule"] for r in report["risk"]["reasons"]}


def test_same_number_with_another_identity_raises_the_risk(client):
    _store(_report("a"), _photo(1))
    links, rules = _store(_report("b", name="MARTIN OMAR", birth="1980-01-01", case="PSP-20260101-B2"), _photo(2))
    assert links["same_number"]["other_person"] and "same_number_other_person" in rules
    first = client.get("/api/cases/PSP-20260101-A1").json()
    assert first["links"][0]["case"] == "PSP-20260101-B2"                     # visible from both sides
    assert client.delete("/api/cases/PSP-20260101-B2").status_code == 204
    assert client.get("/api/cases/PSP-20260101-A1").json()["links"] == []


def test_resubmission_and_misreads_do_not_raise_the_risk(client):
    _store(_report("a"), _photo(1))
    links, rules = _store(_report("a", name="KASKEL HAR1MAN", case="PSP-20260101-B2"), _photo(1))
    assert set(links) == {"same_file", "same_number"} and not rules
    links, rules = _store(_report("c", name="X Y", valid=False, case="PSP-20260101-C3"), _photo(3))
    assert not links and "same_number_other_person" not in rules


def test_recompressed_image_with_another_identity(client):
    _store(_report("a"), _photo(1))
    links, rules = _store(_report("b", name="MARTIN OMAR", number="C11111111", case="PSP-20260101-B2"), _photo(1, 60, (300, 225)))
    assert links["near_image"]["other_person"] and rules == {"same_image_other_person"}


def test_face_match_and_its_retention(client, monkeypatch):
    from app.core import config
    from app.services import cases
    face = np.ones(128, np.float32) / np.sqrt(128).astype(np.float32)

    class Fake:
        available = True

        def embed(self, rgb):
            return face

    monkeypatch.setattr(duplicates, "encoder", lambda: Fake())
    _store(_report("a"), _photo(1))
    links, rules = _store(_report("b", name="MARTIN OMAR", number="C11111111", case="PSP-20260101-B2"), _photo(2))
    assert links["same_face"]["value"] == pytest.approx(1.0, abs=1e-3) and rules == {"same_face_other_person"}
    assert cases.purge(time.time() + (config.settings.face_retention_days + 1) * 86400)["faces"] == 2
    links, _ = _store(_report("c", name="DOE JANE", number="C22222222", case="PSP-20260101-C3"), _photo(3))
    assert "same_face" not in links


def test_blank_images_are_not_near_duplicates():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (9, 9, 9)).save(buf, "PNG")
    assert duplicates.extract({"file": {"sha256": "x"}}, buf.getvalue())["phash"] is None


def test_rings_keep_only_groups_with_conflicting_identities(client):
    _store(_report("a"), _photo(1))
    _store(_report("b", name="MARTIN OMAR", birth="1980-01-01", case="PSP-20260101-B2"), _photo(2))
    _store(_report("c", number="C33333333", case="PSP-20260101-C3"), _photo(3))
    _store(_report("d", number="C33333333", case="PSP-20260101-D4"), _photo(4))
    data = client.get("/api/rings").json()
    assert [[c["id"] for c in g["cases"]] for g in data["groups"]] == [["PSP-20260101-A1", "PSP-20260101-B2"]]
    assert data["groups"][0]["edges"][0]["other_person"] and data["hidden"] == 0
    everything = client.get("/api/rings?rings_only=false").json()["groups"]
    assert [g["ring"] for g in everything] == [True, False]
    assert "KASKEL" not in str(everything)
