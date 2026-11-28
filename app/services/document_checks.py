"""
Document-level fraud checks, run after the MRZ has been read (roadmap phase 1).

A valid MRZ proves little on its own: the check-digit algorithm is public, so any
forger computes correct digits. These checks look at what the MRZ *says* and at the
rest of the page:

  specimen        fictional issuing state, known sample identities, SPECIMEN-type words
  dates           real calendar dates, birth in the past, plausible age, expiry after
                  birth, validity not longer than ICAO allows
  number format   passport-number pattern for the issuing countries listed below
  printed zone    the page is read with a general OCR engine and the MRZ's surname,
                  given names, passport number, birth and expiry dates are looked for
                  in it; a field the MRZ states but the printed page does not show is
                  the classic sign of an altered MRZ (or of a substituted page)

Every check returns pass / warn / fail / skip with a one-line reason; `summary` is
the worst status. Nothing here decides alone: phase 2 combines it into a risk score.
"""
from __future__ import annotations

import difflib
import logging
import os
import re
import threading
import unicodedata
from dataclasses import asdict, dataclass
from datetime import date

import numpy as np

log = logging.getLogger("forgescan.document_checks")

STATUS_ORDER = {"skip": 0, "pass": 1, "warn": 2, "fail": 3}


@dataclass
class Check:
    id: str
    label: str
    status: str          # pass | warn | fail | skip
    detail: str


# ─── specimen ──────────────────────────────────────────────────────────────────
# ICAO 9303 reserves "UTO" (Utopia) for specimens; no real passport carries it.
SPECIMEN_STATES = {"UTO": "Utopia, the fictional state ICAO uses for specimen documents"}

# (surname, given names) published on official specimen documents
SAMPLE_IDENTITIES = {
    ("MUSTERMANN", "ERIKA"): "German specimen identity (Erika Mustermann)",
    ("MUSTERMANN", "MAX"): "German specimen identity (Max Mustermann)",
    ("ERIKSSON", "ANNA MARIA"): "ICAO 9303 specimen identity (Anna Maria Eriksson)",
    ("TRAVELER", "HAPPY"): "US specimen identity (Happy Traveler)",
}
SAMPLE_NUMBERS = {"L898902C3": "ICAO 9303 specimen passport number"}

# words printed or perforated across specimen documents, in several languages
SPECIMEN_WORDS = ("SPECIMEN", "MUSTER", "MUESTRA", "CAMPIONE", "ESEMPLARE", "MODELO",
                  "SPESIMEN", "SPECIMENE", "VZOR", "WZOR", "NAYTE", "EKSEMPEL", "PROVEXEMPLAR")


# ─── passport-number formats (only patterns we are sure of; others are skipped) ─
NUMBER_FORMATS = {
    "D": (r"[CFGHJKLMNPRTVWXYZ0-9]{9}", "9 characters, digits and the letters CFGHJKLMNPRTVWXYZ"),
    "GBR": (r"\d{9}", "9 digits"),
    "USA": (r"\d{9}|[A-Z]\d{8}", "9 digits, or a letter + 8 digits"),
    "FRA": (r"\d{2}[A-Z]{2}\d{5}", "2 digits, 2 letters, 5 digits"),
}

MAX_VALIDITY_YEARS = 10        # ICAO / national rules: no passport is valid longer
MAX_AGE_YEARS = 120


# ─── text helpers ──────────────────────────────────────────────────────────────
_TRANSLIT = {"Ä": "AE", "Ö": "OE", "Ü": "UE", "ß": "SS", "Å": "AA", "Ø": "OE", "Æ": "AE", "Œ": "OE",
             "Ñ": "N", "Þ": "TH", "Ð": "D", "Ł": "L", "Đ": "D", "Ĳ": "IJ"}


def to_mrz_alphabet(text: str, german: bool = True) -> str:
    """Printed text → MRZ alphabet, as ICAO 9303 transliterates names (Ü → UE, é → E…).
    `german=False` drops the diacritic instead (MÜLLER → MULLER): both spellings are
    found on real documents."""
    out = []
    for ch in text.upper():
        if german and ch in _TRANSLIT:
            out.append(_TRANSLIT[ch])
            continue
        if ch in ("ß",):
            out.append("SS")
            continue
        base = unicodedata.normalize("NFKD", ch)
        out.append("".join(c for c in base if not unicodedata.combining(c)))
    return re.sub(r"[^A-Z0-9 ]+", " ", "".join(out))


def fuzzy_find(needle: str, haystack: str, threshold: float = 0.8) -> float:
    """Best similarity (0–1) of `needle` against any same-length window of `haystack`
    (spaces ignored: OCR glues and splits words). 1.0 = exact substring."""
    n, h = needle.replace(" ", ""), haystack.replace(" ", "")
    if not n:
        return 0.0
    if n in h:
        return 1.0
    best = 0.0
    for w in (len(n) - 1, len(n), len(n) + 1):
        if w <= 0 or w > len(h):
            continue
        for i in range(len(h) - w + 1):
            r = difflib.SequenceMatcher(None, n, h[i:i + w]).ratio()
            if r > best:
                best = r
                if best >= 0.99:
                    return best
    return best


def _lookalike(s: str) -> str:
    return s.upper().replace("O", "0").replace("I", "1").replace("Q", "0")


_MONTHS = {
    "JAN": 1, "JANV": 1, "FEB": 2, "FEV": 2, "FEVR": 2, "MAR": 3, "MARS": 3, "APR": 4, "AVR": 4,
    "MAY": 5, "MAI": 5, "JUN": 6, "JUIN": 6, "JUL": 7, "JUIL": 7, "AUG": 8, "AOUT": 8, "AOU": 8, "SEP": 9, "SEPT": 9,
    "OCT": 10, "OKT": 10, "NOV": 11, "DEC": 12, "DEZ": 12,
}


def find_dates(text: str) -> set[tuple[int, int, int]]:
    """Every date written on the page, as (day, month, year); 2-digit years stay 2-digit
    (year < 100) and are compared on their last two digits."""
    out: set[tuple[int, int, int]] = set()
    # 1964-08-12 (before the separators are blanked)
    for y, m, d in re.findall(r"\b(\d{4}) ?- ?(\d{1,2}) ?- ?(\d{1,2})\b", text):
        out.add((int(d), int(m), int(y)))
    # 12.08.1964, 12/08/64, 12 08 1964 — OCR also prints '.' as ':' or ','
    numeric = re.sub(r"\s+", " ", re.sub(r"[./:,-]", " ", text))
    for d, m, y in re.findall(r"\b(\d{1,2}) (\d{1,2}) (\d{4}|\d{2})\b", numeric):
        out.add((int(d), int(m), int(y)))
    # 23 APR/AVR 87, 15 OCT 1973, 27AUG/AOUT 22 (bilingual month, OCR "A0UT")
    t = re.sub(r"\s+", " ", to_mrz_alphabet(text, german=False))
    for d, mon, y in re.findall(r"\b(\d{1,2}) ?([A-Z]{3,5})(?: [A-Z0-9]{3,5})? ?(\d{4}|\d{2})\b", t):
        if mon in _MONTHS:
            out.add((int(d), _MONTHS[mon], int(y)))
    return {(d, m, y) for d, m, y in out if 1 <= d <= 31 and 1 <= m <= 12}


def date_on_page(iso: str, page_dates: set[tuple[int, int, int]]) -> bool:
    y, m, d = (int(x) for x in iso.split("-"))
    return any(dd == d and mm == m and (yy == y or (yy < 100 and yy == y % 100)) for dd, mm, yy in page_dates)


# ─── OCR engine (lazy, shared) ─────────────────────────────────────────────────
class VisualZoneOCR:
    """RapidOCR (PP-OCR models on onnxruntime, CPU). Loaded on first use; when the
    package is missing the printed-zone check reports `skip` instead of failing."""

    def __init__(self, max_side: int = 1600) -> None:
        self.max_side = max_side
        self._engine = None
        self._error: str | None = None
        self._lock = threading.Lock()

    def _load(self):
        if self._engine is None and self._error is None:
            try:
                from rapidocr_onnxruntime import RapidOCR

                # onnxruntime's default (all logical cores) was 5x slower here than 8 threads
                threads = max(1, min(8, (os.cpu_count() or 2) // 2))
                self._engine = RapidOCR(intra_op_num_threads=threads, inter_op_num_threads=1)
            except Exception as exc:   # missing package, broken install
                self._error = f"{type(exc).__name__}: {exc}"
                log.warning("Visual-zone OCR unavailable: %s", self._error)
        return self._engine

    @property
    def error(self) -> str | None:
        return self._error

    def read(self, rgb: np.ndarray) -> list[tuple[str, float]] | None:
        import cv2

        with self._lock:
            engine = self._load()
            if engine is None:
                return None
            h, w = rgb.shape[:2]
            s = self.max_side / max(h, w)
            img = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgb
            result, _ = engine(np.ascontiguousarray(img), use_cls=False)
        return [(str(text), float(score)) for _, text, score in (result or [])]


_ocr = VisualZoneOCR()


def get_ocr() -> VisualZoneOCR:
    return _ocr


def _is_mrz_text(text: str) -> bool:
    t = text.replace(" ", "")
    return "<<" in t or (len(t) >= 25 and t.count("<") >= 2)


# ─── the checks ────────────────────────────────────────────────────────────────
def check_specimen(f: dict, page_text: str | None) -> Check:
    reasons = []
    if f["issuing_country"] in SPECIMEN_STATES:
        reasons.append(f"issuing state {f['issuing_country']} = {SPECIMEN_STATES[f['issuing_country']]}")
    if f["nationality"] in SPECIMEN_STATES and f["nationality"] != f["issuing_country"]:
        reasons.append(f"nationality {f['nationality']} = {SPECIMEN_STATES[f['nationality']]}")
    ident = SAMPLE_IDENTITIES.get((f["surname"], f["given_names"]))
    if ident:
        reasons.append(ident)
    if f["passport_number"] in SAMPLE_NUMBERS:
        reasons.append(SAMPLE_NUMBERS[f["passport_number"]])
    if page_text:
        # whole words only: MUSTER must not fire on the surname MUSTERMANN
        words = to_mrz_alphabet(page_text).split()
        hits = sorted({w for w in words for s in SPECIMEN_WORDS if len(w) >= 5 and
                       (w == s or (len(s) >= 6 and difflib.SequenceMatcher(None, w, s).ratio() >= 0.85))})
        if hits:
            reasons.append("printed on the page: " + ", ".join(hits))
    if reasons:
        return Check("specimen", "Specimen / sample document", "fail",
                     "Not a real document: " + "; ".join(reasons) + ".")
    return Check("specimen", "Specimen / sample document", "pass", "No specimen markers found.")


def check_dates(f: dict, today: date | None = None) -> list[Check]:
    today = today or date.today()
    birth = date.fromisoformat(f["birth_date"]) if f.get("birth_date") else None
    expiry = date.fromisoformat(f["expiry_date"]) if f.get("expiry_date") else None
    out = []
    problems = []
    if birth is None:
        problems.append("the date of birth is not a real calendar date")
    if expiry is None:
        problems.append("the expiry date is not a real calendar date")
    if birth and birth > today:
        problems.append(f"date of birth {birth} is in the future")
    if birth and (today.year - birth.year) > MAX_AGE_YEARS:
        problems.append(f"holder would be over {MAX_AGE_YEARS} years old")
    if birth and expiry and expiry <= birth:
        problems.append("the document expires before the holder was born")
    if expiry and (expiry - today).days > 365.25 * MAX_VALIDITY_YEARS + 31:      # one month of margin
        problems.append(f"expiry {expiry} is more than {MAX_VALIDITY_YEARS} years away; no passport is valid that long")
    out.append(Check("date_logic", "Date logic", "fail" if problems else "pass",
                     ("Impossible dates: " + "; ".join(problems) + ".") if problems
                     else "Dates are real and consistent (birth in the past, plausible age, validity ≤ 10 years)."))
    if expiry and expiry < today:
        out.append(Check("expired", "Validity", "warn", f"Expired on {expiry}."))
    elif expiry:
        out.append(Check("expired", "Validity", "pass", f"Valid until {expiry}."))
    return out


def check_number_format(f: dict) -> Check:
    issuer, number = f["issuing_country"], f["passport_number"]
    fmt = NUMBER_FORMATS.get(issuer)
    if not number:
        return Check("number_format", "Passport-number format", "fail", "No passport number in the MRZ.")
    if fmt is None:
        return Check("number_format", "Passport-number format", "skip",
                     f"No reference format for issuer {issuer or '?'} yet.")
    pattern, words = fmt
    if re.fullmatch(pattern, number):
        return Check("number_format", "Passport-number format", "pass", f"{number} matches the {issuer} format ({words}).")
    return Check("number_format", "Passport-number format", "warn",
                 f"{number} does not match the {issuer} format ({words}); older series may differ.")


VIZ_FIELDS = (("surname", "Surname"), ("given_names", "Given names"), ("passport_number", "Passport number"),
              ("birth_date", "Date of birth"), ("expiry_date", "Date of expiry"))
KEY_FIELDS = ("surname", "passport_number", "birth_date")


def check_printed_zone(f: dict, ocr_lines: list[tuple[str, float]] | None, ocr_error: str | None = None,
                       mrz_valid: bool = True) -> tuple[Check, list[dict]]:
    """Look for each MRZ field in the printed (visual) zone of the page."""
    label = "Printed zone matches the MRZ"
    if ocr_lines is None:
        return Check("viz_mrz", label, "skip", f"Page OCR unavailable ({ocr_error or 'not installed'})."), []
    viz = [t for t, s in ocr_lines if s >= 0.5 and not _is_mrz_text(t)]
    if len(viz) < 4:
        return Check("viz_mrz", label, "skip", "Too little readable text outside the MRZ to compare."), []
    raw = " ".join(viz)
    texts = {to_mrz_alphabet(raw, german=True), to_mrz_alphabet(raw, german=False)}
    page_dates = find_dates(raw)
    numbers = _lookalike(re.sub(r"[^A-Za-z0-9]", "", raw))

    fields = []
    for key, name in VIZ_FIELDS:
        value = f.get(key)
        if not value:
            continue
        if key in ("birth_date", "expiry_date"):
            found = date_on_page(value, page_dates)
            shown = value
        elif key == "passport_number":
            found = _lookalike(value) in numbers
            shown = value
        else:
            tokens = [t for t in value.split() if len(t) >= 2]
            found = bool(tokens) and all(max(fuzzy_find(t, x) for x in texts) >= 0.8 for t in tokens)
            shown = value
        fields.append({"field": key, "label": name, "mrz": shown, "found": bool(found)})

    missing = [x for x in fields if not x["found"]]
    key_missing = [x for x in missing if x["field"] in KEY_FIELDS]
    matched = len(fields) - len(missing)
    if not missing:
        return Check("viz_mrz", label, "pass", f"All {len(fields)} MRZ fields found in the printed zone."), fields
    names = ", ".join(x["label"].lower() for x in missing)
    if not mrz_valid:
        # the MRZ failed its own check digits: its values may simply be misread
        return Check("viz_mrz", label, "warn",
                     f"Not found in the printed zone: {names}. The MRZ also fails its check digits, so these "
                     "MRZ values may be misread; compare by eye."), fields
    if len(key_missing) >= 2 and matched >= 2:
        return Check("viz_mrz", label, "fail",
                     f"Not printed on the page: {names}. The printed zone and the MRZ disagree: an altered MRZ or a substituted page."), fields
    return Check("viz_mrz", label, "warn",
                 f"Not found in the printed zone: {names} (an OCR miss, or a value that differs: compare by eye)."), fields


def run_document_checks(f: dict, page_rgb: np.ndarray | None, ocr: VisualZoneOCR | None = None,
                        today: date | None = None) -> dict:
    ocr = ocr or get_ocr()
    lines = ocr.read(page_rgb) if page_rgb is not None else None
    page_text = " ".join(t for t, s in lines if s >= 0.5) if lines else None
    viz_check, viz_fields = check_printed_zone(f, lines, ocr.error, mrz_valid=bool(f.get("valid", True)))
    checks = [check_specimen(f, page_text), *check_dates(f, today), check_number_format(f), viz_check]
    summary = max((c.status for c in checks), key=lambda s: STATUS_ORDER[s])
    return {
        "summary": summary,
        "specimen": checks[0].status == "fail",
        "checks": [asdict(c) for c in checks],
        "printed_zone": viz_fields,
        "ocr_lines": len(lines) if lines is not None else None,
    }
