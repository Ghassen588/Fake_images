"""
mrz_reader.py: passport MRZ reading (ICAO 9303 TD3). Same file as the Kaggle
notebook export (mrz_export/mrz_reader.py), vendored here for the app.

Pipeline
    image ─► YOLO-OBB detector (finds each MRZ line as a rotated box)
          ─► perspective crop of each line to 48×640 grayscale
          ─► CRNN + CTC recognizer (reads 44 characters per line)
          ─► ICAO parser with check-digit validation + OCR-confusion repair
          ─► {surname, given_names, issuing_country, nationality,
              passport_number, birth_date, sex, expiry_date, ...}

Up-side-down / rotated documents are handled by reading each line in both
directions and keeping the reading whose check digits validate.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date

import numpy as np

# ═══════════════════════════════════════════════════════════════════════
# 1. ICAO 9303 standard
# ═══════════════════════════════════════════════════════════════════════
ALPHABET = "<0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"  # CTC classes 1..37, 0 = blank
CHAR2IDX = {c: i + 1 for i, c in enumerate(ALPHABET)}
TD3_LEN = 44


def char_value(c: str) -> int:
    if c.isdigit():
        return int(c)
    if "A" <= c <= "Z":
        return ord(c) - 55
    return 0  # '<'


def check_digit(s: str) -> str:
    return str(sum(char_value(c) * (7, 3, 1)[i % 3] for i, c in enumerate(s)) % 10)


def pad(s: str, n: int) -> str:
    return (s + "<" * n)[:n]


def clean_name_part(s: str) -> str:
    s = re.sub(r"[^A-Z ]", "", s.upper().replace("-", " ").replace("'", ""))
    return "<".join(s.split())


def make_td3(doc: dict) -> tuple[str, str]:
    """Build the two MRZ lines from a document record (used to generate training data)."""
    name = clean_name_part(doc["surname"]) + "<<" + clean_name_part(doc["given_names"])
    line1 = pad(doc.get("doc_type", "P<")[:2].ljust(2, "<") + pad(doc["issuer"], 3) + name, TD3_LEN)
    number = pad(doc["number"], 9)
    personal = pad(doc.get("personal", ""), 14)
    pcd = check_digit(personal) if doc.get("personal") else "<" if doc.get("personal_cd_filler") else "0"
    a = number + check_digit(number)
    b = doc["birth"] + check_digit(doc["birth"])
    c = doc["expiry"] + check_digit(doc["expiry"])
    d = personal + pcd
    composite = check_digit(a + b + c + d)
    line2 = a + pad(doc["nationality"], 3) + b + doc["sex"] + c + d + composite
    assert len(line1) == len(line2) == TD3_LEN, (line1, line2)
    return line1, line2


# Character confusions typical for OCR, used to repair fields by expected type
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "T": "7"}
TO_ALPHA = {v: k for k, v in {"O": "0", "I": "1", "Z": "2", "S": "5", "B": "8", "G": "6"}.items()}


def _digits(s: str) -> str:
    return "".join(TO_DIGIT.get(c, c) for c in s)


def _alpha(s: str) -> str:
    return "".join(TO_ALPHA.get(c, c) for c in s)


def _date(yymmdd: str, future: bool) -> str | None:
    if not re.fullmatch(r"\d{6}", yymmdd):
        return None
    yy, mm, dd = int(yymmdd[:2]), int(yymmdd[2:4]), int(yymmdd[4:])
    this = date.today().year % 100
    century = 2000 if (yy <= this + (20 if future else 0)) else 1900
    try:
        return date(century + yy, mm, dd).isoformat()
    except ValueError:
        return None


# Look-alike pairs in OCR-B that the recognizer confuses inside alphanumeric fields
LOOKALIKE = {"O": "0", "0": "O", "I": "1", "1": "I"}


def _repair_ambiguous(value: str, accept, max_changes: int = 2) -> str | None:
    """Swap up to `max_changes` look-alike characters (O↔0, I↔1) in an alphanumeric
    field and return the *unique* variant that `accept` validates, else None.

    Deliberately narrow, because every extra try is another chance for a wrong value
    to pass a check digit by luck: only O/0 and I/1, at most 2 swaps, the caller must
    require two independent check digits, and an ambiguous outcome (2+ variants pass)
    is rejected."""
    from itertools import combinations

    pos = [i for i, c in enumerate(value) if c in LOOKALIKE]
    for k in range(1, max_changes + 1):
        hits = set()
        for combo in combinations(pos, k):
            chars = list(value)
            for i in combo:
                chars[i] = LOOKALIKE[chars[i]]
            v = "".join(chars)
            if accept(v):
                hits.add(v)
        if len(hits) == 1:
            return hits.pop()
        if hits:
            return None
    return None


def normalize_line(s: str) -> str:
    s = re.sub(r"[^A-Z0-9<]", "", s.upper())
    return (s + "<" * TD3_LEN)[:TD3_LEN]


def _line2_fit(s: str) -> float:
    """How well a 44-char string matches the fixed TD3 line-2 layout."""
    digit = lambda c: c.isdigit() or c in TO_DIGIT
    return (sum(digit(s[i]) for i in (*range(13, 20), *range(21, 28)))
            + 2 * (s[20] in "MF<X") + 0.5 * sum(s[i].isalpha() or s[i] == "<" for i in range(10, 13)))


def align_line2(raw: str) -> str:
    """Re-align a line 2 that was read with missing or extra characters.

    Fields are positional, so a reading 3 characters short shifts nationality, dates
    and check digits into the wrong slots. Shift the text to the offset where dates,
    sex and nationality fit the layout; missing characters become '<' (their field then
    fails its check digit, honestly, instead of corrupting every field after it)."""
    s = re.sub(r"[^A-Z0-9<]", "", raw.upper())
    n = len(s)
    if n == TD3_LEN or n < 25:
        return s
    cands = []
    for k in range(min(0, TD3_LEN - n), max(0, TD3_LEN - n) + 1):       # shift the whole line
        cand = ("<" * k + s) if k >= 0 else s[-k:]
        cands.append(((cand + "<" * TD3_LEN)[:TD3_LEN], abs(k)))
    # or: the recognizer dropped / doubled '<' fillers inside the long filler run before
    # the final check digits (common: 14 identical '<' in a row)
    runs = [m for m in re.finditer(r"<{2,}", s) if m.start() >= 20]
    if runs:
        r = max(runs, key=lambda m: m.end() - m.start())
        d = TD3_LEN - n
        if d > 0 or (r.end() - r.start()) > -d:
            mid = s[:r.start()] + "<" * (r.end() - r.start() + d) + s[r.end():]
            cands.append((mid[:TD3_LEN], 0))

    def composite_ok(c: str) -> bool:
        body = c[0:10] + _digits(c[13:20]) + _digits(c[21:28]) + c[28:43]
        return check_digit(body) == _digits(c[43])

    return max(cands, key=lambda c: (_line2_fit(c[0]) + 3 * composite_ok(c[0]), -c[1]))[0]


def parse_td3(line1: str, line2: str) -> dict:
    """Parse + validate a TD3 MRZ. Repairs O/0, I/1, S/5… confusions per field type."""
    l1, l2 = normalize_line(line1), normalize_line(align_line2(line2))

    number_raw = l2[0:9]
    number_cd = _digits(l2[9])
    nationality = _alpha(l2[10:13])
    birth = _digits(l2[13:19]); birth_cd = _digits(l2[19])
    sex = {"M": "M", "F": "F", "<": "X", "X": "X"}.get(l2[20], l2[20])
    expiry = _digits(l2[21:27]); expiry_cd = _digits(l2[27])
    personal = l2[28:42]; personal_cd = l2[42]
    composite_cd = _digits(l2[43])

    # passport numbers are alphanumeric; if the check fails try digit-repair
    number = number_raw
    repairs: list[str] = []
    if check_digit(number) != number_cd and check_digit(_digits(number)) == number_cd:
        number = _digits(number)
    if check_digit(number) != number_cd:
        tail = number_cd + birth + birth_cd + expiry + expiry_cd + personal + personal_cd
        fixed = _repair_ambiguous(number, lambda v: check_digit(v) == number_cd and check_digit(v + tail) == composite_cd)
        if fixed is not None:
            repairs.append(f"passport number {number.replace('<', '')} → {fixed.replace('<', '')} "
                           "(look-alike characters, confirmed by its check digit and the composite)")
            number = fixed

    checks = {
        "number": check_digit(number) == number_cd,
        "birth_date": check_digit(birth) == birth_cd,
        "expiry_date": check_digit(expiry) == expiry_cd,
        "personal_number": personal_cd in ("<", "0") and personal.strip("<") == "" or check_digit(personal) == _digits(personal_cd),
        "composite": check_digit(number + number_cd + birth + birth_cd + expiry + expiry_cd + personal + personal_cd) == composite_cd,
    }

    issuer = _alpha(l1[2:5])
    names = l1[5:]
    surname, _, given = names.partition("<<")
    surname = _alpha(surname).replace("<", " ").strip()
    given = re.sub(r"<+", " ", _alpha(given)).strip()

    return {
        "document_type": l1[0:2].replace("<", "").strip() or "P",
        "issuing_country": issuer.replace("<", ""),
        "surname": surname,
        "given_names": given,
        "passport_number": number.replace("<", ""),
        "nationality": nationality.replace("<", ""),
        "birth_date": _date(birth, future=False),
        "sex": sex,
        "expiry_date": _date(expiry, future=True),
        "personal_number": personal.replace("<", "") or None,
        "checks": checks,
        "valid": all(checks.values()),
        "valid_score": sum(checks.values()) / len(checks),
        "repairs": repairs,
        "mrz": [l1, l2],                     # exactly as read; corrections are listed in "repairs"
    }


# ═══════════════════════════════════════════════════════════════════════
# 2. Line recognizer: CRNN + CTC
# ═══════════════════════════════════════════════════════════════════════
REC_H, REC_W = 48, 640

try:
    import torch
    import torch.nn as nn

    def _block(cin, cout, pool):
        layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
        if pool:
            layers.append(nn.MaxPool2d(pool))
        return layers

    class CRNN(nn.Module):
        """48×640 grayscale line → 160 time steps → 38 classes (blank + ALPHABET)."""

        def __init__(self, n_classes: int = len(ALPHABET) + 1, hidden: int = 256):
            super().__init__()
            self.cnn = nn.Sequential(
                *_block(1, 64, (2, 2)),          # 24×320
                *_block(64, 128, (2, 2)),        # 12×160
                *_block(128, 256, None),
                *_block(256, 256, (2, 1)),       # 6×160
                *_block(256, 384, None),
                *_block(384, 384, (2, 1)),       # 3×160
                nn.Dropout2d(0.1),
            )
            self.rnn = nn.LSTM(384 * 3, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
            self.fc = nn.Linear(hidden * 2, n_classes)

        def forward(self, x):                    # x: B×1×48×640, normalised to [-1, 1]
            f = self.cnn(x)                      # B×384×3×160
            b, c, h, w = f.shape
            f = f.permute(0, 3, 1, 2).reshape(b, w, c * h)
            f, _ = self.rnn(f)
            return self.fc(f)                    # B×T×C (log-softmax applied by caller)

    def ctc_greedy_decode(logits: "torch.Tensor") -> list[tuple[str, float]]:
        """logits B×T×C → [(text, mean char confidence)]"""
        probs = logits.softmax(-1)
        conf, idx = probs.max(-1)
        out = []
        for seq, cf in zip(idx.cpu().numpy(), conf.cpu().numpy()):
            chars, confs, prev = [], [], 0
            for t, k in enumerate(seq):
                if k != prev and k != 0:
                    chars.append(ALPHABET[k - 1]); confs.append(cf[t])
                prev = k
            out.append(("".join(chars), float(np.mean(confs)) if confs else 0.0))
        return out
except ImportError:  # parsing utilities still usable without torch
    torch = None


def to_rec_tensor_array(gray_crop: np.ndarray) -> np.ndarray:
    """uint8 H×W crop (already 48×640) → float32 1×48×640 in [-1, 1]."""
    return (gray_crop.astype(np.float32) / 127.5 - 1.0)[None]


# ═══════════════════════════════════════════════════════════════════════
# 3. Geometry: oriented box → line crop
# ═══════════════════════════════════════════════════════════════════════
def order_quad(quad: np.ndarray) -> np.ndarray:
    """Any 4 points of a long thin box → [p0,p1,p2,p3] with p0→p1 along the long side,
    p3 below p0 (reading direction chosen so text runs left→right, roughly)."""
    quad = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    c = quad.mean(0)
    ang = np.arctan2(quad[:, 1] - c[1], quad[:, 0] - c[0])
    q = quad[np.argsort(ang)]                      # clockwise in image coords, starting near top-left-ish
    # make p0→p1 the long edge
    if np.linalg.norm(q[1] - q[0]) < np.linalg.norm(q[2] - q[1]):
        q = np.roll(q, -1, axis=0)
    # prefer the orientation whose long axis points rightwards
    if (q[1] - q[0])[0] < 0:
        q = np.roll(q, 2, axis=0)
    return q


def crop_line(img_gray: np.ndarray, quad: np.ndarray, expand: float = 0.08) -> np.ndarray:
    """Perspective-crop an (ordered) line quad to REC_H×REC_W, with a little vertical margin.

    Anti-aliased: the line is first rectified at (about) its native resolution, then
    area-averaged down to 48 px. A direct 100 px → 48 px INTER_LINEAR warp skips source
    pixels and breaks thin strokes (measured: higher character error on sharp photos)."""
    import cv2

    p0, p1, p2, p3 = order_quad(quad)
    down = (p3 - p0) * expand
    # horizontal margin = 0.8 × line height: the OBB box often stops short of the first/last
    # character (tilted pages lost the final check digit at 0.3). Benchmarked: 0.3 → 83/99,
    # 0.8 → 92/99 fully valid; 1.6 → 69/99 (characters get too narrow).
    left = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-6) * np.linalg.norm(p3 - p0) * 0.8
    src = np.float32([p0 - down - left, p1 - down + left, p2 + down + left, p3 + down - left])
    k = float(np.clip(np.linalg.norm(src[3] - src[0]) / REC_H, 1.0, 6.0))   # source px per output px
    w, h = int(round(REC_W * k)), int(round(REC_H * k))
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    M = cv2.getPerspectiveTransform(src, dst)
    flags = cv2.INTER_CUBIC if k == 1.0 else cv2.INTER_LINEAR   # cubic when upsampling small text
    line = cv2.warpPerspective(img_gray, M, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    return line if k == 1.0 else cv2.resize(line, (REC_W, REC_H), interpolation=cv2.INTER_AREA)


def refine_line_extents(img_gray: np.ndarray, quads: list, max_ext: float = 0.6, gap: float = 0.9) -> list[np.ndarray]:
    """Extend each detected MRZ line along its own axis to where the ink really ends.

    On real passports the OBB detector finds the right line position and angle but
    its boxes stop short of both ends (~75% of the line), so the first and last
    characters were never read and every positional field shifted. Here each box is
    widened by up to `max_ext` × its length on both sides, the strip is binarised
    (Otsu) and followed column by column until a blank gap longer than `gap` × line
    height. Solid dark areas (a desk, the page edge) are not counted as ink. The two
    MRZ lines of a TD3 have the same extent, so the union of both is applied to both."""
    import cv2

    qs = [order_quad(q) for q in quads]
    u = np.mean([(q[1] - q[0]) / max(np.linalg.norm(q[1] - q[0]), 1e-6) for q in qs], axis=0)
    u = u / max(np.linalg.norm(u), 1e-6)
    spans = []
    for q in qs:
        p0, p1, p2, p3 = q
        h, L = float(np.linalg.norm(p3 - p0)), float(np.linalg.norm(p1 - p0))
        if h < 2 or L < 2:
            spans.append(None)
            continue
        e = max_ext * L
        hs = 32
        scale = hs / h
        ws = max(8, int(round((L + 2 * e) * scale)))
        src = np.float32([p0 - e * u, p1 + e * u, p2 + e * u, p3 - e * u])
        dst = np.float32([[0, 0], [ws - 1, 0], [ws - 1, hs - 1], [0, hs - 1]])
        strip = cv2.warpPerspective(img_gray, cv2.getPerspectiveTransform(src, dst), (ws, hs),
                                    flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        band = np.ascontiguousarray(strip[int(0.2 * hs):int(0.8 * hs)])
        thr, _ = cv2.threshold(band, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        frac = (band < thr).mean(axis=0)
        ink = frac > 0.06
        # solid dark areas (desk, page edge, photo) are not text: a run of near-full
        # columns wider than ~a character; a single stroke (I, 1, L) is narrow
        solid = np.concatenate(([False], frac > 0.85, [False]))
        edges = np.flatnonzero(np.diff(solid.astype(np.int8)))
        for s0, s1 in zip(edges[::2], edges[1::2]):
            if s1 - s0 > 0.8 * hs:
                ink[s0:s1] = False
        a0, a1 = int(round(e * scale)), min(ws - 1, int(round((e + L) * scale)))
        max_gap = gap * hs
        left = last = a0
        x = a0
        while x > 0 and last - x <= max_gap:
            x -= 1
            if ink[x]:
                last = x
        left = min(a0, last)
        right = last = a1
        x = a1
        while x < ws - 1 and x - last <= max_gap:
            x += 1
            if ink[x]:
                last = x
        right = max(a1, last)
        t0 = float(np.dot(p0, u))
        spans.append((t0 + left / scale - e, t0 + right / scale - e))
    valid = [s for s in spans if s is not None]
    if not valid:
        return qs
    lo, hi = min(s[0] for s in valid), max(s[1] for s in valid)
    out = []
    for q in qs:
        p0, p1, p2, p3 = q
        t0 = float(np.dot(p0, u))
        n0, n1 = p0 + (lo - t0) * u, p0 + (hi - t0) * u
        out.append(np.float32([n0, n1, n1 + (p2 - p1), n0 + (p3 - p0)]))
    return out


def normalize_crop(crop: np.ndarray) -> np.ndarray:
    """Contrast-normalised copy of a line crop: 2nd–98th percentile stretched to 0–255.
    Undoes dim / washed-out / low-contrast captures; returns the crop unchanged when
    it is already full-range (so clean inputs are not altered)."""
    lo, hi = np.percentile(crop, (2, 98))
    if hi - lo < 8 or (lo < 25 and hi > 230):
        return crop
    out = (crop.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return np.clip(out, 0, 255).astype(np.uint8)


# ═══════════════════════════════════════════════════════════════════════
# 4. End-to-end reader
# ═══════════════════════════════════════════════════════════════════════
@dataclass
class MRZResult:
    found: bool
    fields: dict = field(default_factory=dict)
    lines: list = field(default_factory=list)
    line_confidence: float = 0.0
    detector_confidence: float = 0.0
    quads: list = field(default_factory=list)   # [[x,y]*4] in the coordinates of the image that was read
    score: float = 0.0                          # check digits x10 + TD3 structure x3 + line confidence
    det_size: int | None = None                 # detector input size that produced this reading
    crop_mode: str = "raw"                      # raw | norm (contrast-normalised line crops)
    fused: bool = False                         # fields assembled from several readings (see fuse_td3)
    structure: int = 0                          # td3_structure_score of the raw reading (0-6)
    candidates: list = field(default_factory=list)   # every scored reading, for fuse_td3

    @property
    def confidence(self) -> float:
        if not self.found:
            return 0.0
        return round(0.5 * self.fields.get("valid_score", 0) + 0.3 * self.line_confidence + 0.2 * self.detector_confidence, 4)


def score_reading(raw1: str, raw2: str, parsed: dict, line_conf: float, code_ok=None) -> float:
    """Rank readings of the same MRZ without ground truth.

    * check digits that carry information (an empty personal-number field passes
      trivially, also in garbage, so it only counts when filled)
    * TD3 layout: upside-down garbage such as "555555555" passes some check digits
      by coincidence but does not look like an MRZ
    * real calendar dates, and (if `code_ok` is given) real ICAO country codes:
      the issuer has no check digit, so "VNM" misread as "ONM" is otherwise invisible"""
    c = parsed["checks"]
    filled = parsed["personal_number"] is not None
    checks = (c["number"] + c["birth_date"] + c["expiry_date"] + c["composite"] + (c["personal_number"] if filled else 0)) / (5 if filled else 4)
    dates = (parsed["birth_date"] is not None) + (parsed["expiry_date"] is not None)
    codes = (bool(code_ok(parsed["issuing_country"])) + bool(code_ok(parsed["nationality"]))) if code_ok else 0
    return checks * 10 + 3 * td3_structure_score(raw1, raw2) + dates + 1.5 * codes + line_conf


class MRZReader:
    def __init__(self, detector_path: str, recognizer_path: str, device: str | None = None,
                 det_imgsz: int = 960, det_conf: float = 0.25, code_validator=None):
        from ultralytics import YOLO

        self.code_validator = code_validator   # optional: str → bool, "is this a real ICAO state code?"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.det = YOLO(detector_path, task="obb")
        self.det_imgsz, self.det_conf = det_imgsz, det_conf
        self.rec = CRNN()
        state = torch.load(recognizer_path, map_location="cpu", weights_only=True)
        self.rec.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
        self.rec.to(self.device).eval()

    @torch.inference_mode()
    def recognize(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        if not crops:
            return []
        x = torch.from_numpy(np.stack([to_rec_tensor_array(c) for c in crops])).to(self.device)
        return ctc_greedy_decode(self.rec(x))

    def detect(self, img_rgb: np.ndarray, imgsz: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        r = self.det.predict(img_rgb, imgsz=imgsz or self.det_imgsz, conf=self.det_conf, verbose=False, device=self.device)[0]
        if r.obb is None or len(r.obb) == 0:
            return np.zeros((0, 4, 2), np.float32), np.zeros(0)
        return r.obb.xyxyxyxy.cpu().numpy().astype(np.float32), r.obb.conf.cpu().numpy()

    def read(self, img_rgb: np.ndarray, det_sizes: tuple[int, ...] | None = None,
             crop_modes: tuple[str, ...] = ("raw", "norm"), gray: np.ndarray | None = None) -> MRZResult:
        """Detect the MRZ lines and read them; keep the best-scoring reading.

        det_sizes:  detector input sizes, tried in order until every check digit passes.
                    Default (640, configured): the detector truncates long lines at large sizes.
        crop_modes: "raw" line crops and/or "norm" (contrast-normalised) crops; all are
                    recognised in one batch and compete on score.
        gray:       optional grayscale image to crop the lines from (same geometry as
                    img_rgb), so detector and recognizer can each get the input that suits them."""
        import cv2

        if gray is None:
            gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        best: MRZResult | None = None
        fallback = MRZResult(found=False)
        candidates: list[dict] = []
        # 640 first: benchmarked on 50 OCR-B pages it won every time (1024 truncates long
        # lines), same accuracy at ~4.5x less time; the configured size stays as fallback.
        for imgsz in dict.fromkeys(det_sizes or (640, self.det_imgsz)):
            res = self._read_at(img_rgb, gray, imgsz, crop_modes, candidates)
            if not res.found:
                if res.detector_confidence > fallback.detector_confidence:
                    fallback = res
                continue
            if best is None or res.score > best.score:
                best = res
            if self.is_confident(best):
                break
        if best is None:
            return fallback
        if not self.is_plausible(best):
            # text was found, but it is not an MRZ (e.g. the front of an ID card, a header)
            return MRZResult(found=False, quads=best.quads, detector_confidence=best.detector_confidence)
        best.candidates = sorted(candidates, key=lambda c: -c["score"])
        return best

    def is_plausible(self, res: MRZResult) -> bool:
        """Does the best reading look like a TD3 MRZ at all? At least 2 informative check
        digits passing, or the layout (≥3 of the 6 structure cues) plus some real content:
        a real calendar date or (with a code validator) a real state code. Layout alone is
        not enough: other text on the page, read rotated, can look like '<'-padded lines."""
        f = res.fields
        c = f.get("checks", {})
        informative = sum(bool(c.get(k)) for k in ("number", "birth_date", "expiry_date", "composite"))
        if informative >= 2:
            return True
        real_date = f.get("birth_date") is not None or f.get("expiry_date") is not None
        ok = self.code_validator
        real_code = ok is None or bool(ok(f.get("issuing_country", ""))) or bool(ok(f.get("nationality", "")))
        return res.structure >= 3 and (real_date or (ok is not None and real_code))

    def is_confident(self, res: MRZResult) -> bool:
        """Good enough to stop searching: every check digit passes and, when a code
        validator is set, issuer and nationality are real state codes."""
        if not (res.found and res.fields.get("valid")):
            return False
        ok = self.code_validator
        return ok is None or (bool(ok(res.fields["issuing_country"])) and bool(ok(res.fields["nationality"])))

    def _read_at(self, img_rgb, gray, imgsz, crop_modes, candidates: list) -> MRZResult:
        quads, confs = self.detect(img_rgb, imgsz)
        if len(quads) == 0:
            return MRZResult(found=False)
        ordered = [order_quad(q) for q in quads]
        confs = [float(c) for c in confs]
        if len(ordered) == 1:                      # one line found: look for its partner
            ordered, confs = self._find_partner_line(gray, ordered[0], confs[0])
            if len(ordered) < 2:
                return MRZResult(found=False, quads=[q.tolist() for q in ordered],
                                 detector_confidence=confs[0] if confs else 0.0)

        def as_result(b) -> MRZResult:
            (a, c), geom = b["pair"], b["geom"]
            return MRZResult(found=True, fields=b["parsed"], lines=b["parsed"]["mrz"], line_confidence=round(b["lc"], 4),
                             detector_confidence=(confs[a] + confs[c]) / 2,
                             quads=[geom[a].tolist(), geom[c].tolist()],
                             score=b["score"], det_size=imgsz, crop_mode=b["mode"],
                             structure=td3_structure_score(*b["texts"]))

        # Geometry: line boxes extended to the real ink extent first (the detector stops
        # short of both line ends on real passports), raw detector boxes as fallback.
        # Staged recognition (the CRNN is the costly part, ~0.1 s per line on CPU):
        # upright raw crops first; upside-down only if that does not look like an MRZ;
        # contrast-normalised crops only while still not confident.
        best = None
        for gname, geom in (("refined", refine_line_extents(gray, ordered)), ("detector", ordered)):
            down = np.mean([q[3] - q[0] for q in geom], axis=0)
            down = down / (np.linalg.norm(down) + 1e-6)
            raw = [crop_line(gray, q) for q in geom]
            for mode in [m for m in ("raw", "norm") if m in crop_modes]:
                crops = raw if mode == "raw" else [normalize_crop(c) for c in raw]
                if mode == "norm" and "raw" in crop_modes and all(a is b for a, b in zip(crops, raw)):
                    continue                               # crops already full-range: same as raw
                for flip in (False, True):
                    if flip and best is not None and td3_structure_score(*best["texts"]) >= 5:
                        continue                           # upright reading is clearly an MRZ
                    texts = self.recognize([c[::-1, ::-1].copy() for c in crops] if flip else crops)
                    # sort lines top->bottom along the text's own "down" direction
                    order = np.argsort([float(np.dot(q.mean(0), -down if flip else down)) for q in geom])
                    for a, b in zip(order[:-1], order[1:]):
                        (t1, c1), (t2, c2) = texts[a], texts[b]
                        parsed = parse_td3(t1, t2)
                        lc = (c1 + c2) / 2
                        score = score_reading(t1, t2, parsed, lc, self.code_validator)
                        candidates.append({"score": score, "line1": t1, "line2": t2, "line_conf": lc,
                                           "structure": td3_structure_score(t1, t2)})
                        if best is None or score > best["score"]:
                            best = {"score": score, "parsed": parsed, "lc": lc, "pair": (a, b), "geom": geom,
                                    "mode": f"{gname}/{mode}", "texts": (t1, t2)}
                if self.is_confident(as_result(best)):
                    return as_result(best)
        return as_result(best)

    def _find_partner_line(self, gray, q: np.ndarray, conf: float) -> tuple[list, list]:
        """The detector found only one MRZ line. Read it to know which line it is,
        then look for the other one at the usual TD3 line pitch above / below it."""
        line = refine_line_extents(gray, [q])[0]
        text, _ = self.recognize([crop_line(gray, line)])[0]
        is_line2 = _line2_fit(align_line2(text) if len(text) >= 25 else normalize_line(text)) >= 12
        down = (q[3] - q[0])
        best = None
        for k in (2.3, 2.1, 2.5, 1.9, 2.7, 1.7):   # line pitch ≈ 2.3 × detector box height
            shift = down * k * (-1 if is_line2 else 1)
            other = q + shift
            other_line = refine_line_extents(gray, [other])[0]
            t_other, _ = self.recognize([crop_line(gray, other_line)])[0]
            t1, t2 = (t_other, text) if is_line2 else (text, t_other)
            s = score_reading(t1, t2, parse_td3(t1, t2), 0.0, self.code_validator)
            if best is None or s > best[0]:
                best = (s, other)
            if td3_structure_score(t1, t2) >= 5 and parse_td3(t1, t2)["valid_score"] >= 0.6:
                break
        pair = [best[1], q] if is_line2 else [q, best[1]]
        return [order_quad(p) for p in pair], [conf * 0.5, conf] if is_line2 else [conf, conf * 0.5]


# Line-2 segments protected by their own check digit: (start, end incl. check digit)
_CHECKED_SEGMENTS = {"number": (0, 10), "birth_date": (13, 20), "expiry_date": (21, 28), "personal_number": (28, 43)}


def fuse_td3(candidates: list[dict], min_structure: int = 4, min_votes: int = 3) -> dict | None:
    """Assemble the most consistent MRZ from several readings of the same document
    (different crops, detector sizes, image variants).

    * line 2, check-digit-protected fields: each field is taken from the best-ranked
      reading in which *that field's own* check digit passes, then the composite digit
      is verified. A field that fails in every reading stays failed, so an altered MRZ
      (wrong check digit) is still flagged: fusion only fixes OCR misreads.
    * line 1 (names, issuer: no check digits) and the unchecked line-2 characters:
      per-position vote across full-length (44-char) readings, weighted by score.
    Returns the parsed MRZ (parse_td3 format, plus "fused": True) or None."""
    from collections import defaultdict

    cands = [c for c in sorted(candidates, key=lambda c: -c["score"]) if c["structure"] >= min_structure]
    if not cands:
        return None

    def clean(s: str) -> str:
        return re.sub(r"[^A-Z0-9<]", "", s.upper())

    def vote(key: str, fallback: str) -> str:
        full = [(clean(c[key]), c["score"]) for c in cands if len(clean(c[key])) == TD3_LEN]
        if len(full) < min_votes:
            return fallback
        out = []
        for i in range(TD3_LEN):
            w: dict[str, float] = defaultdict(float)
            for s, sc in full:
                w[s[i]] += sc
            out.append(max(w, key=w.get))
        return "".join(out)

    l1 = vote("line1", normalize_line(cands[0]["line1"]))
    l2 = list(vote("line2", normalize_line(cands[0]["line2"])))
    alternatives = [normalize_line(c["line2"]) for c in cands]
    for key, (s, e) in _CHECKED_SEGMENTS.items():
        if parse_td3(l1, "".join(l2))["checks"][key]:
            continue
        for alt in alternatives:
            trial = l2[:s] + list(alt[s:e]) + l2[e:]
            if parse_td3(l1, "".join(trial))["checks"][key]:
                l2 = trial
                break
    if not parse_td3(l1, "".join(l2))["checks"]["composite"]:
        for alt in alternatives:
            trial = l2[:43] + [alt[43]]
            if parse_td3(l1, "".join(trial))["checks"]["composite"]:
                l2 = trial
                break
    parsed = parse_td3(l1, "".join(l2))
    parsed["fused"] = True
    return parsed


def td3_structure_score(raw1: str, raw2: str) -> int:
    """0–6: how much two raw line readings look like a TD3 MRZ (line 1 then line 2)."""
    # raw (unpadded) text: padding with '<' would make short garbage look valid
    l1, l2 = (re.sub(r"[^A-Z0-9<]", "", s.upper()) for s in (raw1, raw2))
    return sum((
        l1[:1] == "P",
        bool(re.fullmatch(r"[A-Z<]{3}", l1[2:5])),
        "<<" in l1[5:-1].rstrip("<"),          # surname/given-names separator, not trailing filler
        len(l2) > 20 and l2[20] in "MF<X",
        len(l1) == TD3_LEN,
        len(l2) == TD3_LEN,
    ))


# ═══════════════════════════════════════════════════════════════════════
# 5. Self-test against the ICAO 9303 specimen
# ═══════════════════════════════════════════════════════════════════════
def _self_test():
    l1 = "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<"
    l2 = "L898902C36UTO7408122F1204159ZE184226B<<<<<10"
    p = parse_td3(l1, l2)
    assert p["valid"], p["checks"]
    assert (p["surname"], p["given_names"], p["issuing_country"], p["passport_number"]) == ("ERIKSSON", "ANNA MARIA", "UTO", "L898902C3")
    assert p["birth_date"] == "1974-08-12" and p["sex"] == "F"
    # OCR confusion repair: O instead of 0 in a date
    p2 = parse_td3(l1, l2.replace("7408122", "74O8122"))
    assert p2["checks"]["birth_date"]
    # round trip
    doc = dict(issuer="TUN", surname="BEN SALAH", given_names="MOHAMED AMINE", number="X1234567",
               nationality="TUN", birth="990315", sex="M", expiry="310101")
    r = parse_td3(*make_td3(doc))
    assert r["valid"] and r["surname"] == "BEN SALAH" and r["given_names"] == "MOHAMED AMINE", r
    return True


_self_test()
