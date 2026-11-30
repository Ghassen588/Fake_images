"""Who is calling, and are they allowed to."""
from __future__ import annotations

from typing import Callable

from fastapi import Depends, HTTPException, Request

from app.services import accounts

COOKIE = "forgescan_session"


def client_ip(request: Request) -> str:
    return request.client.host if request.client else ""


def current_user(request: Request) -> dict:
    user = accounts.user_for(request.cookies.get(COOKIE))
    if user is None:
        raise HTTPException(401, "Sign in to continue.")
    return user


def require(*roles: str) -> Callable[..., dict]:
    def check(user: dict = Depends(current_user)) -> dict:
        if user["role"] not in roles:
            raise HTTPException(403, "Your role does not allow this.")
        return user
    return check
