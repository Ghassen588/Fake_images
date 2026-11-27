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


def normalize_line(s: str) -> str:
    s = re.sub(r"[^A-Z0-9<]", "", s.upper())
    return (s + "<" * TD3_LEN)[:TD3_LEN]


def parse_td3(line1: str, line2: str) -> dict:
    """Parse + validate a TD3 MRZ. Repairs O/0, I/1, S/5… confusions per field type."""
    l1, l2 = normalize_line(line1), normalize_line(line2)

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
    if check_digit(number) != number_cd and check_digit(_digits(number)) == number_cd:
        number = _digits(number)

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
        "mrz": [l1, l2],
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
    """Perspective-crop an (ordered) line quad to REC_H×REC_W, with a little vertical margin."""
    import cv2

    p0, p1, p2, p3 = order_quad(quad)
    down = (p3 - p0) * expand
    left = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-6) * np.linalg.norm(p3 - p0) * 0.3
    src = np.float32([p0 - down - left, p1 - down + left, p2 + down + left, p3 + down - left])
    dst = np.float32([[0, 0], [REC_W - 1, 0], [REC_W - 1, REC_H - 1], [0, REC_H - 1]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img_gray, M, (REC_W, REC_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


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
    quads: list = field(default_factory=list)   # [[x,y]*4] in original image coords

    @property
    def confidence(self) -> float:
        if not self.found:
            return 0.0
        return round(0.5 * self.fields.get("valid_score", 0) + 0.3 * self.line_confidence + 0.2 * self.detector_confidence, 4)


class MRZReader:
    def __init__(self, detector_path: str, recognizer_path: str, device: str | None = None,
                 det_imgsz: int = 960, det_conf: float = 0.25):
        from ultralytics import YOLO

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

    def read(self, img_rgb: np.ndarray) -> MRZResult:
        """Detect at the configured size and at 640 (the detector truncates long lines at
        large input sizes), keep the reading with the best check-digit + structure score."""
        import cv2

        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        best: tuple[float, MRZResult] | None = None
        fallback = MRZResult(found=False)
        for imgsz in dict.fromkeys((self.det_imgsz, 640)):
            scored = self._read_at(img_rgb, gray, imgsz)
            if isinstance(scored, MRZResult):          # nothing found at this size
                if scored.detector_confidence > fallback.detector_confidence:
                    fallback = scored
                continue
            if best is None or scored[0] > best[0]:
                best = scored
            if best[1].fields["valid"]:
                break
        return best[1] if best else fallback

    def _read_at(self, img_rgb: np.ndarray, gray: np.ndarray, imgsz: int):
        quads, confs = self.detect(img_rgb, imgsz)
        if len(quads) < 2:
            return MRZResult(found=False, quads=quads.tolist(), detector_confidence=float(confs.max()) if len(confs) else 0.0)

        ordered = [order_quad(q) for q in quads]
        crops = [crop_line(gray, q) for q in ordered]
        flipped = [c[::-1, ::-1].copy() for c in crops]
        reads = self.recognize(crops + flipped)
        n = len(crops)

        best = None
        for flip in (False, True):
            texts = reads[n:] if flip else reads[:n]
            # sort lines top→bottom along the text's own "down" direction
            down = np.mean([q[3] - q[0] for q in ordered], axis=0)
            down = down / (np.linalg.norm(down) + 1e-6) * (-1 if flip else 1)
            order = np.argsort([float(np.dot(q.mean(0), down)) for q in ordered])
            for a, b in zip(order[:-1], order[1:]):
                parsed = parse_td3(texts[a][0], texts[b][0])
                lc = (texts[a][1] + texts[b][1]) / 2
                # check digits alone are not enough: upside-down garbage such as "555555555"
                # passes several of them by coincidence, so the TD3 layout must also match
                score = parsed["valid_score"] * 10 + 3 * td3_structure_score(texts[a][0], texts[b][0]) + lc
                if best is None or score > best[0]:
                    best = (score, parsed, lc, (a, b))
        score, parsed, lc, (a, b) = best
        return score, MRZResult(found=True, fields=parsed, lines=parsed["mrz"], line_confidence=round(lc, 4),
                                detector_confidence=float((confs[a] + confs[b]) / 2),
                                quads=[ordered[a].tolist(), ordered[b].tolist()])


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
