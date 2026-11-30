"""Accounts, passwords, sessions and login throttling (standard library only)."""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import time

from app.core import config, db, keys
from app.services import audit

ROLES = ("admin", "analyst", "auditor", "submitter")
MIN_PASSWORD = 12
_N, _R, _P = 2**15, 8, 3
WINDOW_S = 15 * 60
MAX_PER_ACCOUNT_IP, MAX_PER_IP = 5, 20


class AccountError(ValueError):
    """Invalid request; the message is safe to show."""


class TooManyAttempts(Exception):
    pass


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, maxmem=128 * 1024 * 1024, dklen=32)


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = _scrypt(password, salt, _N, _R, _P)
    return "$".join(["scrypt", str(_N), str(_R), str(_P), base64.b64encode(salt).decode(), base64.b64encode(digest).decode()])


def check_password(password: str, stored: str) -> bool:
    _, n, r, p, salt, digest = stored.split("$")
    return hmac.compare_digest(_scrypt(password, base64.b64decode(salt), int(n), int(r), int(p)), base64.b64decode(digest))


# compared against when the account does not exist, so both cases take the same time
_DUMMY = "$".join(["scrypt", str(_N), str(_R), str(_P), base64.b64encode(b"0" * 16).decode(), base64.b64encode(b"0" * 32).decode()])


def _valid_password(password: str) -> None:
    if not MIN_PASSWORD <= len(password) <= 256:
        raise AccountError(f"The password must have between {MIN_PASSWORD} and 256 characters.")


def _valid_role(role: str) -> None:
    if role not in ROLES:
        raise AccountError(f"Role must be one of: {', '.join(ROLES)}.")


def _public(row: sqlite3.Row) -> dict:
    return {"id": row["id"], "username": row["username"], "role": row["role"], "active": bool(row["active"])}


# ─── users ─────────────────────────────────────────────────────────────────────
def list_users() -> list[dict]:
    with db.connect() as conn:
        return [_public(r) for r in conn.execute("SELECT * FROM users ORDER BY username")]


def create_user(username: str, password: str, role: str, actor: str, ip: str = "") -> dict:
    username = username.strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]{3,40}", username):
        raise AccountError("Usernames have 3 to 40 letters, digits, dots, dashes or underscores.")
    _valid_role(role)
    _valid_password(password)
    stored = hash_password(password)
    try:
        with db.connect(write=True) as conn:
            cur = conn.execute("INSERT INTO users (username, password, role, created_at) VALUES (?,?,?,?)",
                               (username, stored, role, time.time()))
            audit.append(conn, actor, "user.create", username, ip, role=role)
            return _public(conn.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone())
    except sqlite3.IntegrityError as exc:
        raise AccountError("That username is already taken.") from exc


def update_user(user_id: int, actor: str, ip: str = "", role: str | None = None, active: bool | None = None,
                password: str | None = None) -> dict:
    if role is not None:
        _valid_role(role)
    if password is not None:
        _valid_password(password)
    stored = hash_password(password) if password is not None else None
    with db.connect(write=True) as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if row is None:
            raise AccountError("No such user.")
        new_role = row["role"] if role is None else role
        new_active = bool(row["active"]) if active is None else active
        if row["role"] == "admin" and row["active"] and not (new_role == "admin" and new_active):
            others = conn.execute("SELECT COUNT(*) FROM users WHERE role='admin' AND active=1 AND id<>?", (user_id,)).fetchone()[0]
            if not others:
                raise AccountError("The last active admin cannot be disabled or demoted.")
        conn.execute("UPDATE users SET role=?, active=?, password=? WHERE id=?",
                     (new_role, int(new_active), stored or row["password"], user_id))
        conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))     # any change signs the user out
        audit.append(conn, actor, "user.update", row["username"], ip, role=new_role, active=new_active,
                     password_changed=stored is not None)
        return _public(conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone())


def change_own_password(user: dict, current: str, new: str, ip: str) -> None:
    with db.connect() as conn:
        row = conn.execute("SELECT password FROM users WHERE id = ?", (user["id"],)).fetchone()
    if row is None or not check_password(current, row["password"]):
        raise AccountError("The current password is wrong.")
    update_user(user["id"], user["username"], ip, password=new)


# ─── login and sessions ────────────────────────────────────────────────────────
def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def login(username: str, password: str, ip: str) -> tuple[str, dict]:
    """→ (session token, user). Raises AccountError (bad credentials) or TooManyAttempts."""
    account = keys.blind_index("login", username.strip().lower())   # people type passwords into this field
    now = time.time()
    with db.connect(write=True) as conn:
        conn.execute("DELETE FROM login_failures WHERE at < ?", (now - WINDOW_S,))
        both = conn.execute("SELECT COUNT(*) FROM login_failures WHERE account=? AND ip=?", (account, ip)).fetchone()[0]
        from_ip = conn.execute("SELECT COUNT(*) FROM login_failures WHERE ip=?", (ip,)).fetchone()[0]
        blocked = both >= MAX_PER_ACCOUNT_IP or from_ip >= MAX_PER_IP
        if not blocked:     # counted before the slow check, so parallel guesses cannot slip through
            conn.execute("INSERT INTO login_failures VALUES (?,?,?)", (now, account, ip))
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username.strip(),)).fetchone()
    if blocked:
        raise TooManyAttempts
    ok = check_password(password, row["password"] if row else _DUMMY) and row is not None and bool(row["active"])
    if not ok:
        audit.record(row["username"] if row else "unknown", "login.failed", "", ip)
        raise AccountError("Wrong username or password.")
    token = secrets.token_urlsafe(32)
    with db.connect(write=True) as conn:
        conn.execute("DELETE FROM login_failures WHERE account=? AND ip=?", (account, ip))
        conn.execute("DELETE FROM sessions WHERE created_at < ?", (now - config.settings.session_hours * 3600,))
        # re-checked here: the account may have been changed during the password check
        done = conn.execute("INSERT INTO sessions SELECT ?, id, ?, ? FROM users WHERE id=? AND active=1 AND password=?",
                            (_token_hash(token), now, now, row["id"], row["password"])).rowcount
        if not done:
            raise AccountError("Wrong username or password.")
        audit.append(conn, row["username"], "login", "", ip)
    return token, _public(row)


def user_for(token: str | None) -> dict | None:
    if not token:
        return None
    now, hashed = time.time(), _token_hash(token)
    with db.connect() as conn:
        row = conn.execute("""SELECT u.*, s.created_at AS s_created, s.last_seen AS s_seen FROM sessions s
                              JOIN users u ON u.id = s.user_id WHERE s.token_hash = ? AND u.active = 1""", (hashed,)).fetchone()
    s = config.settings
    if row is None or now - row["s_created"] > s.session_hours * 3600 or now - row["s_seen"] > s.session_idle_minutes * 60:
        return None
    if now - row["s_seen"] > 60:
        with db.connect(write=True) as conn:
            conn.execute("UPDATE sessions SET last_seen = ? WHERE token_hash = ?", (now, hashed))
    return _public(row)


def logout(token: str | None, user: dict, ip: str) -> None:
    with db.connect(write=True) as conn:
        conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token or ""),))
        audit.append(conn, user["username"], "logout", "", ip)
