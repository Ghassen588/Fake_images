from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from app.api.deps import COOKIE, client_ip, current_user, require
from app.core import config
from app.services import accounts, audit

router = APIRouter(prefix="/api", tags=["accounts"])


class Login(BaseModel):
    username: str = Field(max_length=100)
    password: str = Field(max_length=256)


class NewUser(Login):
    role: str


class UserChange(BaseModel):
    role: str | None = None
    active: bool | None = None
    password: str | None = Field(None, max_length=256)


class PasswordChange(BaseModel):
    current: str = Field(max_length=256)
    new: str = Field(max_length=256)


@router.post("/auth/login")
def login(body: Login, request: Request, response: Response) -> dict:
    try:
        token, user = accounts.login(body.username, body.password, client_ip(request))
    except accounts.TooManyAttempts as exc:
        raise HTTPException(429, "Too many attempts. Wait 15 minutes.", headers={"Retry-After": "900"}) from exc
    except accounts.AccountError as exc:
        raise HTTPException(401, str(exc)) from exc
    response.set_cookie(COOKIE, token, max_age=int(config.settings.session_hours * 3600), path="/",
                        httponly=True, samesite="strict", secure=config.settings.cookie_secure)
    return user


@router.post("/auth/logout", status_code=204)
def logout(request: Request, response: Response, user: dict = Depends(current_user)) -> None:
    accounts.logout(request.cookies.get(COOKIE), user, client_ip(request))
    response.delete_cookie(COOKIE, path="/", httponly=True, samesite="strict", secure=config.settings.cookie_secure)


@router.get("/auth/me")
def me(user: dict = Depends(current_user)) -> dict:
    return user


@router.post("/auth/password", status_code=204)
def password(body: PasswordChange, request: Request, user: dict = Depends(current_user)) -> None:
    try:
        accounts.change_own_password(user, body.current, body.new, client_ip(request))
    except accounts.AccountError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/users")
def users(user: dict = Depends(require("admin"))) -> list[dict]:
    return accounts.list_users()


@router.post("/users", status_code=201)
def create(body: NewUser, request: Request, user: dict = Depends(require("admin"))) -> dict:
    try:
        return accounts.create_user(body.username, body.password, body.role, user["username"], client_ip(request))
    except accounts.AccountError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.patch("/users/{user_id}")
def update(user_id: int, body: UserChange, request: Request, user: dict = Depends(require("admin"))) -> dict:
    try:
        return accounts.update_user(user_id, user["username"], client_ip(request), body.role, body.active, body.password)
    except accounts.AccountError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/audit")
def audit_log(request: Request, limit: int = Query(100, ge=1, le=500), before: int | None = Query(None, ge=1),
              user: dict = Depends(require("admin", "auditor"))) -> dict:
    audit.record(user["username"], "audit.view", "", client_ip(request))
    return {"integrity": audit.verify(), "entries": audit.entries(limit, before)}
