from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response

from pydantic import BaseModel, Field

from app.api.deps import client_ip, require
from app.services import cases, dashboard, evaluation, review, rings

router = APIRouter(prefix="/api/cases", tags=["cases"])
can_read = require("admin", "analyst", "auditor")
can_review = require("admin", "analyst")
is_admin = require("admin")
insight_router = APIRouter(prefix="/api", tags=["insight"])


class Note(BaseModel):
    text: str = Field(max_length=2000)


class Decision(BaseModel):
    decision: Literal["approve", "reject"]
    label: Literal["genuine", "fraud", "unknown"]
    reason: str = Field(max_length=2000)


class Second(BaseModel):
    confirm: bool
    reason: str = Field(max_length=2000)


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except cases.NotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except cases.CaseError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("")
def search(status: Literal["active", "open", "claimed", "second_review", "closed", "all"] = "active",
           limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0), user: dict = Depends(can_read)) -> dict:
    return cases.search(status, limit, offset)


@router.get("/{case_id}")
def get(case_id: str, request: Request, user: dict = Depends(can_read)) -> dict:
    case = _call(cases.get, case_id, user["username"], client_ip(request))
    return {**case, "notes": review.notes(case_id)}


@router.get("/{case_id}/image")
def image(case_id: str, request: Request, user: dict = Depends(can_read)) -> Response:
    data, media = _call(cases.get_image, case_id, user["username"], client_ip(request))
    return Response(data, media_type=media)


@router.delete("/{case_id}", status_code=204)
def delete(case_id: str, request: Request, user: dict = Depends(is_admin)) -> None:
    _call(cases.delete, case_id, user["username"], client_ip(request))


@router.post("/{case_id}/claim", status_code=204)
def claim(case_id: str, request: Request, user: dict = Depends(can_review)) -> None:
    _call(review.claim, case_id, user["username"], client_ip(request))


@router.post("/{case_id}/release", status_code=204)
def release(case_id: str, request: Request, user: dict = Depends(can_review)) -> None:
    _call(review.release, case_id, user["username"], user["role"] == "admin", client_ip(request))


@router.post("/{case_id}/notes", status_code=204)
def note(case_id: str, body: Note, request: Request, user: dict = Depends(can_review)) -> None:
    _call(review.add_note, case_id, body.text, user["username"], client_ip(request))


@router.post("/{case_id}/decision", status_code=204)
def decide(case_id: str, body: Decision, request: Request, user: dict = Depends(can_review)) -> None:
    _call(review.decide, case_id, body.decision, body.label, body.reason, user["username"], client_ip(request))


@router.post("/{case_id}/second", status_code=204)
def second(case_id: str, body: Second, request: Request, user: dict = Depends(can_review)) -> None:
    _call(review.second_opinion, case_id, body.confirm, body.reason, user["username"], client_ip(request))


@insight_router.get("/evaluation")
def evaluate(user: dict = Depends(require("admin", "auditor"))) -> dict:
    return evaluation.from_cases()


@insight_router.get("/rings")
def ring_graph(rings_only: bool = True, user: dict = Depends(can_read)) -> dict:
    return rings.graph(rings_only)


@insight_router.get("/dashboard")
def figures(days: int = Query(30, ge=1, le=90), user: dict = Depends(can_read)) -> dict:
    return dashboard.build(days)
