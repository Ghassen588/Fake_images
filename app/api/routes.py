from __future__ import annotations

import platform

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.core.config import settings
from app.detectors.registry import get_registry
from app.services import analysis
from app.services.forensics import InvalidImageError

router = APIRouter(prefix="/api", tags=["analysis"])


async def _read(upload: UploadFile) -> bytes:
    data = await upload.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB limit.")
    return data


@router.get("/health")
def health() -> dict:
    reg = get_registry()
    return {
        "status": "online",
        "app": settings.app_name,
        "version": settings.version,
        "demo_mode": settings.demo_mode,
        "python": platform.python_version(),
        "limits": {"max_upload_mb": settings.max_upload_mb, "formats": list(settings.allowed_formats)},
        "detectors": {"passport": reg.passport.info(), "image": reg.image.info()},
    }


@router.post("/analyze/passport")
async def analyze_passport(file: UploadFile = File(...)) -> dict:
    data = await _read(file)
    try:
        return await run_in_threadpool(analysis.analyze_passport, file.filename or "upload", data)
    except InvalidImageError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/analyze/image")
async def analyze_image(file: UploadFile = File(...)) -> dict:
    data = await _read(file)
    try:
        return await run_in_threadpool(analysis.analyze_image, file.filename or "upload", data)
    except InvalidImageError as exc:
        raise HTTPException(422, str(exc)) from exc
