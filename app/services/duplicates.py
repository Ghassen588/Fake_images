"""Links between a new scan and earlier cases.

    same_file      byte-identical upload
    near_image     near-identical picture (resized, recompressed)
    same_number    same issuer + passport number
    same_face      face embeddings above the match threshold (only with models/face/*.onnx)

A link raises the risk only when both MRZs pass their check digits and the two identities
differ: the same person resubmitting the same passport is normal. Identities differ when
the birth dates differ or the names are clearly different, because names carry no check
digit and may be misread by a letter.

Every stored case is compared in memory. That suits thousands of cases, not millions.
"""
from __future__ import annotations

import difflib
import logging
import sqlite3
import threading
from pathlib import Path

import numpy as np
from PIL import Image

from app.core import config, keys, vault
from app.services import forensics
from app.services.preprocessing import to_rgb

log = logging.getLogger("forgescan.duplicates")

PHASH_MAX_BITS = 4          # of 256; different passports on one template were as close as 12
FACE_MIN_COSINE = 0.5       # OpenCV suggests 0.363 for one-to-one checks; stricter for one-to-many
NAME_SAME = 0.75
RULES = {"same_number": "same_number_other_person", "same_face": "same_face_other_person", "near_image": "same_image_other_person"}


class FaceEncoder:
    """YuNet detector + SFace embedding, loaded on first use."""

    def __init__(self, folder: Path) -> None:
        self.files = (folder / "yunet.onnx", folder / "sface.onnx")
        self._models = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return all(f.exists() for f in self.files)

    def embed(self, rgb: np.ndarray) -> np.ndarray | None:
        """Unit-length embedding of the largest face, or None."""
        found = self.faces(rgb, min(1024, max(rgb.shape[:2])), limit=1)
        return found[0][1] if found else None

    def faces(self, rgb: np.ndarray, side: int, limit: int) -> list[tuple[list[float], np.ndarray]]:
        """The largest faces, biggest first: (box [x, y, w, h] in `rgb`, unit-length embedding).
        The image is resized to a long side of `side` before detection."""
        import cv2

        if not self.available:
            return []
        s = side / max(rgb.shape[:2])
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if s != 1:
            bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        with self._lock:
            if self._models is None:
                self._models = (cv2.FaceDetectorYN.create(str(self.files[0]), "", (320, 320), 0.8),
                                cv2.FaceRecognizerSF.create(str(self.files[1]), ""))
            detector, recognizer = self._models
            detector.setInputSize((bgr.shape[1], bgr.shape[0]))
            _, faces = detector.detect(bgr)
            if faces is None:
                return []
            largest = sorted(faces, key=lambda f: -f[2] * f[3])[:limit]
            vectors = [recognizer.feature(recognizer.alignCrop(bgr, f)).ravel().astype(np.float32) for f in largest]
        return [([round(float(v) / s, 1) for v in f[:4]], vec / np.linalg.norm(vec))
                for f, vec in zip(largest, vectors) if np.linalg.norm(vec) > 0]


_encoders: dict[Path, FaceEncoder] = {}


def encoder() -> FaceEncoder:
    folder = config.settings.models_dir / "face"
    return _encoders.setdefault(folder, FaceEncoder(folder))


def phash(rgb: np.ndarray) -> int:
    """256-bit perceptual hash: signs of the low DCT frequencies against their median."""
    import cv2

    gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(gray)[:16, :16].ravel()
    bits = low > np.median(low[1:])
    bits[0] = False                       # overall brightness
    return int("".join("1" if b else "0" for b in bits), 2)


def extract(report: dict, data: bytes) -> dict:
    """What later scans are compared against."""
    rgb = np.asarray(to_rgb(forensics.load_image(data).image))
    mrz = report.get("mrz") or {}
    variant = (mrz.get("preprocessing") or {}).get("variant")
    upright = np.rot90(rgb, k=-1 if variant == "rotate90" else 1) if variant in ("rotate90", "rotate270") else rgb
    person = number = None
    if mrz.get("found") and mrz.get("valid"):
        f = mrz["fields"]
        if f["birth_date"] and f["surname"]:
            person = {"name": f"{f['surname']} {f['given_names']}".strip(), "birth": f["birth_date"]}
        if f["passport_number"]:
            number = keys.blind_index("number", f"{f['issuing_country']}|{f['passport_number']}")
    try:
        face = encoder().embed(np.ascontiguousarray(upright))
    except Exception:          # an optional search must not fail the scan
        log.exception("Face search failed")
        face = None
    flat = np.asarray(Image.fromarray(rgb).resize((32, 32))).std() < 4     # blank pictures all hash alike
    return {"file": keys.blind_index("file", report["file"]["sha256"]), "number": number, "person": person,
            "phash": None if flat else phash(rgb), "face": face}


def different_person(a: dict | None, b: dict | None) -> bool:
    if not a or not b:
        return False
    return a["birth"] != b["birth"] or difflib.SequenceMatcher(None, a["name"], b["name"]).ratio() < NAME_SAME


def find(conn: sqlite3.Connection, new: dict) -> list[dict]:
    links = []
    for row in conn.execute("SELECT id, file_idx, number_idx, features, face FROM cases WHERE features IS NOT NULL"):
        old = vault.open_json(row["features"], f"{row['id']}/features")
        other = different_person(new["person"], old["person"])

        def link(kind: str, value: float | None = None) -> None:
            links.append({"case": row["id"], "kind": kind, "other_person": other, "value": value,
                          "rule": RULES.get(kind) if other else None})

        if row["file_idx"] == new["file"]:
            link("same_file")
        elif new["phash"] is not None and old["phash"] is not None:
            bits = bin(new["phash"] ^ int(old["phash"], 16)).count("1")
            if bits <= PHASH_MAX_BITS:
                link("near_image", bits)
        if new["number"] and row["number_idx"] == new["number"]:
            link("same_number")
        if new["face"] is not None and row["face"]:
            stored = np.frombuffer(vault.open_(row["face"], f"{row['id']}/face"), dtype=np.float32)
            cosine = float(stored @ new["face"])
            if cosine >= FACE_MIN_COSINE:
                link("same_face", round(cosine, 3))
    return sorted(links, key=lambda x: x["rule"] is None)


def save(conn: sqlite3.Connection, case_id: str, new: dict, links: list[dict]) -> None:
    features = {"person": new["person"], "phash": None if new["phash"] is None else f"{new['phash']:064x}"}
    conn.execute("UPDATE cases SET file_idx=?, number_idx=?, features=?, face=? WHERE id=?",
                 (new["file"], new["number"], vault.seal_json(features, f"{case_id}/features"),
                  None if new["face"] is None else vault.seal(new["face"].tobytes(), f"{case_id}/face"), case_id))
    conn.executemany("INSERT INTO links (case_id, other_id, kind, other_person, value) VALUES (?,?,?,?,?)",
                     [(case_id, x["case"], x["kind"], int(x["other_person"]), x["value"]) for x in links])


def links_of(conn: sqlite3.Connection, case_id: str) -> list[dict]:
    """Links in both directions: an earlier case also shows the later ones."""
    rows = conn.execute("""SELECT other_id AS c, kind, other_person, value FROM links WHERE case_id = ?
                           UNION ALL SELECT case_id, kind, other_person, value FROM links WHERE other_id = ?""", (case_id, case_id))
    return [{"case": r["c"], "kind": r["kind"], "other_person": bool(r["other_person"]), "value": r["value"]} for r in rows]
