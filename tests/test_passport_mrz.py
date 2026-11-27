"""
Passport MRZ integration tests. The real models are replaced by a fake reader,
so these run in seconds and need no weights.
"""
import io

import pytest
from PIL import Image

from app.services.mrz_reader import MRZResult, make_td3, parse_td3, td3_structure_score

SPECIMEN = ("P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<", "L898902C36UTO7408122F1204159ZE184226B<<<<<10")


class FakeReader:
    """Stands in for MRZReader: returns a fixed MRZ (or nothing)."""

    def __init__(self, lines=SPECIMEN, found=True):
        self.lines, self.found = lines, found

    def read(self, rgb, **_):
        self.calls = getattr(self, "calls", 0) + 1
        if not self.found:
            return MRZResult(found=False)
        fields = parse_td3(*self.lines)
        return MRZResult(found=True, fields=fields, lines=fields["mrz"], line_confidence=0.97,
                         detector_confidence=0.9, quads=[[[10, 400], [600, 400], [600, 420], [10, 420]],
                                                         [[10, 430], [600, 430], [600, 450], [10, 450]]])


def _detector(reader):
    from app.detectors.passport_mrz import MRZPassportDetector

    det = MRZPassportDetector()
    det.reader, det.device, det._loaded = reader, "cpu", True
    return det


def _png():
    buf = io.BytesIO()
    Image.new("RGB", (640, 480), (200, 200, 190)).save(buf, "PNG")
    return buf.getvalue()


def test_valid_mrz_maps_to_country_and_fields():
    res = _detector(FakeReader()).predict(Image.new("RGB", (640, 480)))
    assert res.code == "UTO"
    x = res.extra
    assert x["valid"] is True and not any("Check digit" in w for w in x["warnings"])
    assert x["preprocessing"]["variant"] == "original"
    assert x["fields"]["surname"] == "ERIKSSON" and x["fields"]["given_names"] == "ANNA MARIA"
    assert x["fields"]["passport_number"] == "L898902C3" and x["fields"]["birth_date"] == "1974-08-12"
    assert all(c["ok"] for c in x["checks"]) and len(x["quads"]) == 2


def test_tampered_mrz_is_flagged():
    l1, l2 = SPECIMEN
    tampered = (l1, l2.replace("7408122", "7508122"))  # birth year edited, check digit not updated
    x = _detector(FakeReader(tampered)).predict(Image.new("RGB", (640, 480))).extra
    assert x["valid"] is False
    assert any("Check digit mismatch" in w for w in x["warnings"])
    assert {c["field"] for c in x["checks"] if not c["ok"]} >= {"birth_date", "composite"}


def test_no_mrz_returns_none():
    assert _detector(FakeReader(found=False)).predict(Image.new("RGB", (640, 480))) is None


def test_round_trip_tunisian_identity():
    doc = dict(issuer="TUN", surname="DALLEJI", given_names="GHASSEN", number="Y1234567",
               nationality="TUN", birth="020514", sex="M", expiry="320101")
    x = _detector(FakeReader(make_td3(doc))).predict(Image.new("RGB", (640, 480))).extra
    assert x["valid"] and x["fields"]["nationality_name"] == "Tunisia"


def test_auto_detection_of_model_files(tmp_path):
    from app.detectors.passport_mrz import mrz_models_present

    assert not mrz_models_present(tmp_path)
    (tmp_path / "mrz_detector.pt").write_bytes(b"x")
    (tmp_path / "mrz_recognizer.pt").write_bytes(b"x")
    assert mrz_models_present(tmp_path)


@pytest.mark.parametrize("found", [True, False])
def test_api_passport_with_mrz(monkeypatch, found):
    from tests.test_api import _client

    with _client(monkeypatch, demo=False) as client:
        import app.detectors.registry as registry
        registry.get_registry().passport = _detector(FakeReader(found=found))
        body = client.post("/api/analyze/passport", files={"file": ("p.png", _png(), "image/png")}).json()
        if found:
            assert body["country"]["name"].startswith("Utopia")
            assert body["mrz"]["fields"]["surname"] == "ERIKSSON"
        else:
            assert body["country"] is None and body["mrz"] == {"found": False}


def test_structure_score_rejects_upside_down_garbage():
    # Real regression: reading the lines upside down gave runs of 5s, which pass several
    # check digits by coincidence and used to beat the correct (slightly misread) reading.
    garbage = ("18TBZET1787EHZZT887Z0LBE", "5555555555VI8VN5VNNQ550SS9")
    misread = (SPECIMEN[0], "L898982C3GUT07488I22F3284I53ZEI8422GB<<<<<6")
    assert td3_structure_score(*SPECIMEN) == 6
    assert td3_structure_score(*misread) >= 5
    assert td3_structure_score(*garbage) <= 1
    g = parse_td3(*garbage)["valid_score"] * 10 + 3 * td3_structure_score(*garbage)
    m = parse_td3(*misread)["valid_score"] * 10 + 3 * td3_structure_score(*misread)
    assert m > g
