"""Orchestrates one scan: validation → forensics → model → report."""
from __future__ import annotations

import secrets
import time
from datetime import datetime, timezone

from app.detectors.registry import get_registry
from app.services import forensics
from app.services.countries import resolve_country


def _scan_id(prefix: str) -> str:
    return f"{prefix}-{datetime.now(timezone.utc):%Y%m%d}-{secrets.token_hex(3).upper()}"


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
