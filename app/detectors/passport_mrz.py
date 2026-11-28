"""
Passport detector: reads the MRZ with the Kaggle-trained models
(YOLO11n-OBB line detector + CRNN/CTC line recognizer, notebook passport_mrz_reader).

Expected files in models/passport/ (names come from mrz_config.json):
    mrz_detector.pt, mrz_recognizer.pt, mrz_config.json
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from app.core.config import settings
from app.services.countries import resolve_country
from app.services.document_checks import run_document_checks
from app.services.passport_preprocessing import PassportPreprocessor
from app.services.preprocessing import to_rgb

from .base import CountryResult, PassportDetector

log = logging.getLogger("forgescan.passport_mrz")

DEFAULT_CONFIG = {
    "detector": "mrz_detector.pt",
    "recognizer": "mrz_recognizer.pt",
    "det_imgsz": 1024,
    "det_conf": 0.25,
}

CHECK_LABELS = {
    "number": "Passport number",
    "birth_date": "Date of birth",
    "expiry_date": "Date of expiry",
    "personal_number": "Personal number",
    "composite": "Composite (whole line 2)",
}


def passport_dir() -> Path:
    return settings.models_dir / "passport"


def load_mrz_config(folder: Path | None = None) -> dict:
    folder = folder or passport_dir()
    cfg = dict(DEFAULT_CONFIG)
    path = folder / "mrz_config.json"
    if path.exists():
        cfg.update(json.loads(path.read_text(encoding="utf-8")))
    return cfg


def mrz_models_present(folder: Path | None = None) -> bool:
    folder = folder or passport_dir()
    cfg = load_mrz_config(folder)
    return (folder / cfg["detector"]).exists() and (folder / cfg["recognizer"]).exists()


class MRZPassportDetector(PassportDetector):
    name = "mrz-reader"
    version = "kaggle-v1"

    def __init__(self, folder: Path | None = None) -> None:
        super().__init__()
        self.folder = Path(folder or passport_dir())
        self.cfg: dict = {}
        self.reader = None
        self.preprocessor = PassportPreprocessor()
        self._lock = threading.Lock()

    def load(self) -> None:
        import torch

        from app.services.mrz_reader import MRZReader

        self.cfg = load_mrz_config(self.folder)
        det, rec = self.folder / self.cfg["detector"], self.folder / self.cfg["recognizer"]
        if not (det.exists() and rec.exists()):
            log.warning("MRZ models missing in %s (need %s and %s)", self.folder, det.name, rec.name)
            self._loaded = False
            return
        dev = settings.torch_device
        device = ("cuda" if torch.cuda.is_available() else "cpu") if dev == "auto" else dev
        t0 = time.perf_counter()
        self.reader = MRZReader(str(det), str(rec), device=device,
                                det_imgsz=int(self.cfg["det_imgsz"]), det_conf=float(self.cfg["det_conf"]),
                                code_validator=lambda code: bool(code) and resolve_country(code)["known"])
        self.device = device
        log.info("MRZ reader loaded from %s in %.1fs (%s)", self.folder, time.perf_counter() - t0, device)
        self._loaded = True

    def info(self) -> dict:
        data = super().info()
        if self.loaded:
            data.update({"device": self.device, "det_imgsz": self.cfg.get("det_imgsz")})
        return data

    def predict(self, image: Image.Image) -> CountryResult | None:
        t0 = time.perf_counter()
        with self._lock:
            outcome = self.preprocessor.run(image, self.reader)
        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        res = outcome.result
        if not res.found:
            return None

        f = res.fields
        checks = [{"field": k, "label": CHECK_LABELS.get(k, k), "ok": bool(v)} for k, v in f["checks"].items()]
        nationality = resolve_country(f["nationality"]) if f["nationality"] else None
        warnings = list(outcome.warnings)
        for rep in f.get("repairs", []):
            warnings.append(f"OCR correction: {rep}.")
        if res.fused:
            warnings.append("MRZ assembled from several readings (each field confirmed by its own check digit).")
        if not f["valid"]:
            failed = ", ".join(c["label"] for c in checks if not c["ok"])
            warnings.append(f"Check digit mismatch ({failed}): either a misread or a forged/altered MRZ.")
        if f["issuing_country"] and nationality and f["issuing_country"] != f["nationality"]:
            warnings.append("Issuing country differs from nationality (legitimate in some cases, worth a look).")

        # document-level checks (specimen, dates, number format, printed zone vs MRZ),
        # on the page turned the way the MRZ was read
        t1 = time.perf_counter()
        page = np.asarray(to_rgb(image))
        if outcome.variant in ("rotate90", "rotate270"):
            page = np.rot90(page, k=-1 if outcome.variant == "rotate90" else 1)
        doc_checks = run_document_checks(f, page) if settings.document_checks else None
        if doc_checks:
            doc_checks["ms"] = round((time.perf_counter() - t1) * 1000, 1)

        return CountryResult(
            code=f["issuing_country"] or "XXX",
            confidence=res.confidence,
            extra={
                "found": True,
                "valid": bool(f["valid"]),
                "fields": {
                    "document_type": f["document_type"],
                    "surname": f["surname"],
                    "given_names": f["given_names"],
                    "passport_number": f["passport_number"],
                    "issuing_country": f["issuing_country"],
                    "nationality": f["nationality"],
                    "nationality_name": nationality["name"] if nationality else None,
                    "birth_date": f["birth_date"],
                    "sex": f["sex"],
                    "expiry_date": f["expiry_date"],
                    "personal_number": f["personal_number"],
                },
                "checks": checks,
                "document_checks": doc_checks,
                "mrz_lines": res.lines,
                "quads": res.quads,
                "image_size": list(outcome.original_size),
                "preprocessing": outcome.as_dict(),
                "line_confidence": res.line_confidence,
                "detector_confidence": round(res.detector_confidence, 4),
                "warnings": warnings,
                "device": self.device,
                "inference_ms": elapsed,
            },
        )
