"""Authenticated encryption (AES-256-GCM). `context` binds a ciphertext to its place, so a
blob copied onto another case does not decrypt."""
from __future__ import annotations

import json
import os

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app.core import keys


def seal(data: bytes, context: str) -> bytes:
    nonce = os.urandom(12)
    return nonce + AESGCM(keys.derive("vault")).encrypt(nonce, data, context.encode())


def open_(blob: bytes, context: str) -> bytes:
    return AESGCM(keys.derive("vault")).decrypt(blob[:12], blob[12:], context.encode())


def seal_json(value, context: str) -> bytes:
    return seal(json.dumps(value, ensure_ascii=False).encode("utf-8"), context)


def open_json(blob: bytes, context: str):
    return json.loads(open_(blob, context))
