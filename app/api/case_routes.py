from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response

from app.api.deps import client_ip, require
from app.services import cases

router = APIRouter(prefix="/api/cases", tags=["cases"])
can_read = require("admin", "analyst", "auditor")
is_admin = require("admin")


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except cases.NotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except cases.CaseError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("")
def search(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0), user: dict = Depends(can_read)) -> dict:
    return cases.search(limit, offset)


@router.get("/{case_id}")
def get(case_id: str, request: Request, user: dict = Depends(can_read)) -> dict:
    return _call(cases.get, case_id, user["username"], client_ip(request))


@router.get("/{case_id}/image")
def image(case_id: str, request: Request, user: dict = Depends(can_read)) -> Response:
    data, media = _call(cases.get_image, case_id, user["username"], client_ip(request))
    return Response(data, media_type=media)


@router.delete("/{case_id}", status_code=204)
def delete(case_id: str, request: Request, user: dict = Depends(is_admin)) -> None:
    _call(cases.delete, case_id, user["username"], client_ip(request))
