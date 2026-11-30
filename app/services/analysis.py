"""Orchestrates one scan: validation → forensics → model → report."""
from __future__ import annotations

import logging
import secrets
import time
from datetime import datetime, timezone

from app.detectors.registry import get_registry
from app.services import forensics, ghost
from app.services.countries import resolve_country

log = logging.getLogger("forgescan.analysis")


def _scan_id(prefix: str) -> str:
    return f"{prefix}-{datetime.now(timezone.utc):%Y%m%d}-{secrets.token_hex(6).upper()}"


def _file_block(filename: str, loaded: forensics.LoadedImage) -> dict:
    return {
        "name": filename,
        "format": loaded.format,
        "width": loaded.width,
        "height": loaded.height,
        "mode": loaded.mode,
        "size_bytes": loaded.size_bytes,
        "sha256": loaded.sha256,
        "md5": loaded.md5,
    }


def _forensics_block(loaded: forensics.LoadedImage) -> dict:
    return {
        "metadata": forensics.extract_metadata(loaded.image),
        "ela": forensics.error_level_analysis(loaded.image),
    }


def upright(image, result):
    """The page turned the way its MRZ was read."""
    variant = (result.extra.get("preprocessing") or {}).get("variant")
    if variant in ("rotate90", "rotate270"):
        return image.rotate(-90 if variant == "rotate90" else 90, expand=True)
    return image


def check_portrait(image, result, detector) -> dict:
    """Run the photo-authenticity model on the passport's portrait, page turned upright."""
    if result is None or not detector.loaded or detector.simulated:
        return {"status": "unavailable"}
    try:
        a = detector.predict(upright(image, result))
    except Exception:       # the MRZ result must survive a failing photo model
        log.exception("Portrait check failed")
        return {"status": "error"}
    if a is None:
        return {"status": "unavailable"}
    prep = a.extra.get("preprocessing") or {}
    if prep.get("face_detected") is False:
        return {"status": "no_face"}
    return {"status": "ok", "verdict": a.verdict.value, "confidence": round(float(a.confidence), 4),
            "scores": {k: round(float(v), 4) for k, v in a.scores.items()}, "extra": a.extra}


def analyze_passport(filename: str, data: bytes) -> dict:
    started = time.perf_counter()
    loaded = forensics.load_image(data)
    detector = get_registry().passport

    result = detector.predict(loaded.image) if detector.loaded else None
    country = None
    if result is not None:
        country = {**resolve_country(result.code), "confidence": round(float(result.confidence), 4), "extra": result.extra}
    # model ran but found nothing → tell the UI apart from "no model"
    mrz = result.extra if result is not None else ({"found": False} if detector.loaded else None)

    return {
        "scan_id": _scan_id("PSP"),
        "mode": "passport",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "file": _file_block(filename, loaded),
        "model": detector.info(),
        "country": country,
        "mrz": mrz,
        "portrait": None if detector.simulated else check_portrait(loaded.image, result, get_registry().image),
        "ghost": None if detector.simulated or result is None else ghost.check(upright(loaded.image, result)),
        "forensics": _forensics_block(loaded),
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def analyze_image(filename: str, data: bytes) -> dict:
    started = time.perf_counter()
    loaded = forensics.load_image(data)
    detector = get_registry().image

    result = detector.predict(loaded.image) if detector.loaded else None
    authenticity = None
    if result is not None:
        authenticity = {
            "verdict": result.verdict.value,
            "confidence": round(float(result.confidence), 4),
            "scores": {k: round(float(v), 4) for k, v in result.scores.items()},
            "extra": result.extra,
        }

    return {
        "scan_id": _scan_id("IMG"),
        "mode": "image",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "file": _file_block(filename, loaded),
        "model": detector.info(),
        "authenticity": authenticity,
        "forensics": _forensics_block(loaded),
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
    }
