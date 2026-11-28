"""Document checks (roadmap phase 1): specimen, dates, number format, printed zone vs MRZ.
The page OCR is replaced by a fake, so these run without the OCR models."""
from datetime import date

import numpy as np
import pytest

from app.services.document_checks import (
    check_dates,
    check_number_format,
    check_printed_zone,
    check_specimen,
    find_dates,
    run_document_checks,
)
from app.services.mrz_reader import make_td3, parse_td3

TODAY = date(2026, 11, 28)

# what the page OCR returned for the real German passport sample (pass6), trimmed
PASS6_OCR = [(t, 0.85) for t in (
    "BUNDESREPUBLIK DEUTSCHLAND", "REISEPASS", "Pass-Nr.J.Passport No. / Passeport No.", "C98VN52LP",
    "1;[a]Name / Surname / Nom", "aiKASKEL", "Vonamen/Given:names/Prenoms", "HARIMAN", "DEUTSCH",
    "02.10.1993", "KARLSRUHE", "18.06.2024", "19.06.2018", "STADT KARLSRUHE",
    "P<D<<KASKEL<<HARIMAN<<", "C98VN52LP2D<<9310025M2406189")]


def _fields(**over):
    doc = dict(issuer="D<<", surname="KASKEL", given_names="HARIMAN", number="C98VN52LP",
               nationality="D<<", birth="931002", sex="M", expiry="240618")
    doc.update(over)
    return parse_td3(*make_td3(doc))


class FakeOCR:
    def __init__(self, lines, error=None):
        self.lines, self.error = lines, error

    def read(self, rgb):
        return self.lines


# ── specimen ──────────────────────────────────────────────────────────────
def test_real_passport_is_not_a_specimen():
    assert check_specimen(_fields(), " ".join(t for t, _ in PASS6_OCR)).status == "pass"


@pytest.mark.parametrize("over, reason", [
    (dict(issuer="UTO", nationality="UTO"), "Utopia"),
    (dict(surname="MUSTERMANN", given_names="ERIKA"), "Mustermann"),
    (dict(surname="ERIKSSON", given_names="ANNA MARIA", number="L898902C3"), "ICAO 9303"),
])
def test_specimen_markers_fail(over, reason):
    c = check_specimen(_fields(**over), None)
    assert c.status == "fail" and reason in c.detail


def test_specimen_word_on_the_page():
    assert check_specimen(_fields(), "REISEPASS SPECIMEN PASSPORT").status == "fail"
    assert check_specimen(_fields(), "REISEPASS SPÉCIMEN").status == "fail"


def test_muster_inside_a_surname_is_not_a_watermark():
    assert check_specimen(_fields(surname="MUSTERMANNS"), "MUSTERMANNS").status == "pass"


# ── dates ─────────────────────────────────────────────────────────────────
def test_consistent_dates_pass_and_expiry_is_reported():
    checks = {c.id: c for c in check_dates(_fields(), TODAY)}
    assert checks["date_logic"].status == "pass"
    assert checks["expired"].status == "warn" and "2024-06-18" in checks["expired"].detail


def test_validity_longer_than_ten_years_fails():
    c = check_dates(_fields(expiry="391201"), TODAY)[0]
    assert c.status == "fail" and "10 years" in c.detail


def test_birth_in_the_future_fails():
    f = _fields()
    f["birth_date"] = "2027-12-01"        # a 2-digit MRZ year can't say this; a fed/edited value can
    c = check_dates(f, TODAY)[0]
    assert c.status == "fail" and "future" in c.detail


def test_unreal_calendar_date_fails():
    f = _fields()
    f["birth_date"] = None
    assert check_dates(f, TODAY)[0].status == "fail"


# ── number format ─────────────────────────────────────────────────────────
def test_number_format():
    assert check_number_format(_fields()).status == "pass"
    assert check_number_format(_fields(number="CA8VN52LP")).status == "warn"     # A is not used in German numbers
    assert check_number_format(_fields(issuer="TUN", nationality="TUN")).status == "skip"


# ── printed zone vs MRZ ───────────────────────────────────────────────────
@pytest.mark.parametrize("text, expected", [
    ("02.10.1993", (2, 10, 1993)), ("12.08:1964", (12, 8, 1964)), ("23 APR/AVR 87", (23, 4, 87)),
    ("27AUG/A0UT 22", (27, 8, 22)), ("15 OCT 1973", (15, 10, 1973)), ("1964-08-12", (12, 8, 1964)),
])
def test_dates_printed_in_passport_formats_are_found(text, expected):
    assert expected in find_dates(text)


def test_printed_zone_matches_real_sample():
    c, fields = check_printed_zone(_fields(), PASS6_OCR)
    assert c.status == "pass" and all(x["found"] for x in fields)


def test_altered_birth_date_and_number_fail():
    forged = _fields(birth="951002", number="C98VN52LX")      # MRZ edited, page left as printed
    c, fields = check_printed_zone(forged, PASS6_OCR)
    assert c.status == "fail"
    assert {x["field"] for x in fields if not x["found"]} == {"birth_date", "passport_number"}


def test_one_missing_field_is_only_a_warning():
    c, _ = check_printed_zone(_fields(birth="951002"), PASS6_OCR)
    assert c.status == "warn"


def test_disagreement_is_softened_when_the_mrz_itself_is_invalid():
    c, _ = check_printed_zone(_fields(birth="951002", number="C98VN52LX"), PASS6_OCR, mrz_valid=False)
    assert c.status == "warn" and "misread" in c.detail


def test_umlaut_surname_matches_its_mrz_transliteration():
    ocr = PASS6_OCR + [("MÜLLER", 0.9)]
    c, fields = check_printed_zone(_fields(surname="MUELLER"), ocr)
    assert next(x for x in fields if x["field"] == "surname")["found"]


def test_printed_zone_skipped_without_ocr():
    c, _ = check_printed_zone(_fields(), None, "ModuleNotFoundError: rapidocr")
    assert c.status == "skip" and "rapidocr" in c.detail


# ── whole run ─────────────────────────────────────────────────────────────
def test_run_document_checks_summary():
    out = run_document_checks(_fields(), np.zeros((10, 10, 3), np.uint8), FakeOCR(PASS6_OCR), TODAY)
    assert out["summary"] == "warn"                           # expired in 2024, everything else passes
    assert not out["specimen"] and out["ocr_lines"] == len(PASS6_OCR)

    out = run_document_checks(_fields(issuer="UTO", nationality="UTO"), None, FakeOCR(None), TODAY)
    assert out["summary"] == "fail" and out["specimen"]
