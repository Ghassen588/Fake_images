"""Master key and the purpose-bound keys derived from it.

The key comes from FORGESCAN_DATA_KEY (base64, 32 bytes) or, failing that, from
`master.key` in the data folder (created on first use). Keeping the key next to the
data only protects against a leaked database or image file, not against someone who
copies the whole folder: set FORGESCAN_DATA_KEY from a secret store in production.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import threading
from pathlib import Path

from app.core import config

_lock = threading.Lock()
_cache: dict[str, bytes] = {}


def _decode(text: str, origin: str) -> bytes:
    try:
        key = base64.b64decode(text.strip(), validate=True)
    except ValueError as exc:
        raise RuntimeError(f"{origin} is not valid base64.") from exc
    if len(key) != 32:
        raise RuntimeError(f"{origin} must decode to exactly 32 bytes.")
    return key


def _master() -> bytes:
    env = os.getenv("FORGESCAN_DATA_KEY")
    if env:
        return _decode(env, "FORGESCAN_DATA_KEY")
    path: Path = config.settings.data_dir / "master.key"
    with _lock:
        if str(path) in _cache:
            return _cache[str(path)]
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            key = _decode(path.read_text(encoding="ascii"), str(path))
        else:
            key = os.urandom(32)
            with os.fdopen(fd, "w", encoding="ascii") as fh:
                fh.write(base64.b64encode(key).decode())
        _cache[str(path)] = key
        return key


def derive(purpose: str) -> bytes:
    """Independent 32-byte key for one purpose."""
    return hmac.new(_master(), b"forgescan/v1/" + purpose.encode(), hashlib.sha256).digest()


def blind_index(purpose: str, value: str) -> str:
    """Keyed fingerprint: lets equal values be matched without storing them."""
    return hmac.new(derive("index/" + purpose), value.encode("utf-8"), hashlib.sha256).hexdigest()
