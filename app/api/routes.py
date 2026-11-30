from __future__ import annotations

import platform

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.api.deps import client_ip, current_user, require
from app.core.config import settings
from app.detectors.registry import get_registry
from app.services import analysis, audit, cases, duplicates, risk
from app.services.forensics import InvalidImageError

router = APIRouter(prefix="/api", tags=["analysis"])


async def _read(upload: UploadFile) -> bytes:
    data = await upload.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB limit.")
    return data


can_scan = require("admin", "analyst", "submitter")


def _visible(report: dict, user: dict) -> dict:
    """Submitters get a receipt only: detailed results would teach a forger what to fix."""
    if user["role"] != "submitter":
        return report
    return {"scan_id": report["scan_id"], "mode": report["mode"], "timestamp": report["timestamp"],
            "received": True}


def _scan(analyze, name: str, data: bytes, user: dict, ip: str) -> dict:
    report = analyze(name, data)
    simulated = report["model"]["simulated"]
    if settings.store_cases and not simulated:
        cases.store(report, data, user["username"], ip)        # also compares with earlier cases and scores
    else:
        report["risk"] = None if simulated else risk.assess(report)
        audit.record(user["username"], "scan", report["scan_id"], ip, mode=report["mode"], stored=False)
    return _visible(report, user)


@router.get("/health")
def health(user: dict = Depends(current_user)) -> dict:
    reg = get_registry()
    return {
        "status": "online",
        "app": settings.app_name,
        "version": settings.version,
        "demo_mode": settings.demo_mode,
        "python": platform.python_version(),
        "limits": {"max_upload_mb": settings.max_upload_mb, "formats": list(settings.allowed_formats)},
        "detectors": {"passport": reg.passport.info(), "image": reg.image.info()},
        "face_search": duplicates.encoder().available,
    }


@router.post("/analyze/passport")
async def analyze_passport(request: Request, file: UploadFile = File(...), user: dict = Depends(can_scan)) -> dict:
    data = await _read(file)
    try:
        return await run_in_threadpool(_scan, analysis.analyze_passport, file.filename or "upload", data, user, client_ip(request))
    except InvalidImageError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/analyze/image")
async def analyze_image(request: Request, file: UploadFile = File(...), user: dict = Depends(can_scan)) -> dict:
    data = await _read(file)
    try:
        return await run_in_threadpool(_scan, analysis.analyze_image, file.filename or "upload", data, user, client_ip(request))
    except InvalidImageError as exc:
        raise HTTPException(422, str(exc)) from exc
