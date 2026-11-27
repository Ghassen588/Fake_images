"""
Placeholder and demo detectors.

- Placeholder*: the default. Reports "no model loaded" so the UI shows MODEL OFFLINE
  honestly while every other forensic step still runs.
- Demo*: returns simulated, deterministic results (seeded by image content) so the
  full UI can be previewed. Every simulated result is flagged in the API and UI.
"""
from __future__ import annotations

import hashlib
import random

from PIL import Image

from .base import (
    AuthenticityResult,
    CountryResult,
    ImageDetector,
    PassportDetector,
    Verdict,
)


class PlaceholderPassportDetector(PassportDetector):
    name = "passport-country-extractor"
    version = "pending"

    def load(self) -> None:
        self._loaded = False  # nothing to load yet

    def predict(self, image: Image.Image) -> CountryResult | None:
        return None


class PlaceholderImageDetector(ImageDetector):
    name = "image-authenticity-classifier"
    version = "pending"

    def load(self) -> None:
        self._loaded = False

    def predict(self, image: Image.Image) -> AuthenticityResult | None:
        return None


def _rng_for(image: Image.Image) -> random.Random:
    thumb = image.convert("L").resize((32, 32))
    seed = int(hashlib.sha256(thumb.tobytes()).hexdigest()[:12], 16)
    return random.Random(seed)


class DemoPassportDetector(PassportDetector):
    name = "demo-passport-simulator"
    version = "sim"
    simulated = True

    _CODES = ["TUN", "FRA", "D", "GBR", "USA", "ITA", "ESP", "DZA", "MAR", "CAN", "JPN", "BRA"]

    def predict(self, image: Image.Image) -> CountryResult | None:
        rng = _rng_for(image)
        return CountryResult(code=rng.choice(self._CODES), confidence=round(rng.uniform(0.72, 0.99), 4))


class DemoImageDetector(ImageDetector):
    name = "demo-authenticity-simulator"
    version = "sim"
    simulated = True

    def predict(self, image: Image.Image) -> AuthenticityResult | None:
        rng = _rng_for(image)
        raw = [rng.random() ** 2 for _ in Verdict]
        total = sum(raw)
        scores = {v.value: round(r / total, 4) for v, r in zip(Verdict, raw)}
        best = max(scores, key=scores.get)
        return AuthenticityResult(verdict=Verdict(best), confidence=scores[best], scores=scores)
