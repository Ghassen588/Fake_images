"""Portrait vs ghost image.

Many passports print the holder a second time, small and faint. Forgers who replace the
main photo often leave (or cannot redo) the ghost, so the two faces stop matching. Needs
the face models (scripts/download_face_models.py). A page without a ghost image is normal.
"""
from __future__ import annotations

import logging

import numpy as np
from PIL import Image

from app.services import duplicates
from app.services.preprocessing import to_rgb

log = logging.getLogger("forgescan.ghost")

SIDE = 1280              # long side the page is resized to before looking for faces
MIN_WIDTH = 40           # at that size; smaller faces cannot be compared (seen: a 28 px one)
SAME, DIFFERENT = 0.363, 0.20      # SFace's published one-to-one threshold; below 0.20 = clearly someone else


def check(page: Image.Image) -> dict:
    """`page` must be upright. status: match | mismatch | unclear | none | unavailable | error"""
    encoder = duplicates.encoder()
    if not encoder.available:
        return {"status": "unavailable"}
    try:
        found = encoder.faces(np.asarray(to_rgb(page)), SIDE, limit=2)
    except Exception:           # an extra check must not fail the scan
        log.exception("Ghost portrait check failed")
        return {"status": "error"}
    smallest = MIN_WIDTH * max(page.size) / SIDE
    if len(found) < 2 or found[1][0][2] < smallest:
        return {"status": "none"}
    (main, a), (second, b) = found
    similarity = round(float(a @ b), 3)
    status = "match" if similarity >= SAME else "mismatch" if similarity < DIFFERENT else "unclear"
    return {"status": status, "similarity": similarity, "boxes": [main, second]}
