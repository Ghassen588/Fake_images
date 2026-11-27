"""
Detector contracts.

To plug in a real model, subclass one of these two classes, implement `load()` and
`predict()`, then point the matching environment variable at your class:

    FORGESCAN_PASSPORT_DETECTOR=app.detectors.my_passport_model:MyPassportDetector
    FORGESCAN_IMAGE_DETECTOR=app.detectors.my_image_model:MyImageDetector

Nothing else in the app needs to change: the API and UI read these result objects.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum

from PIL import Image


# ── Results ────────────────────────────────────────────────────────────────

@dataclass
class CountryResult:
    """Output of a passport model.

    `code` should be the issuing-state code printed in the passport MRZ
    (ICAO 9303 three-letter code, e.g. "TUN", "FRA", "D", "GBR").
    The app turns it into a country name and flag automatically.
    """
    code: str
    confidence: float  # 0.0 – 1.0
    extra: dict = field(default_factory=dict)  # anything else your model returns (MRZ text, boxes…)


class Verdict(str, Enum):
    AUTHENTIC = "AUTHENTIC"
    MANIPULATED = "MANIPULATED"     # spliced / copy-move / photoshopped
    AI_GENERATED = "AI_GENERATED"   # fully synthetic (GAN / diffusion)


@dataclass
class AuthenticityResult:
    """Output of an image authenticity model."""
    verdict: Verdict
    confidence: float  # confidence in `verdict`, 0.0 – 1.0
    scores: dict[str, float] = field(default_factory=dict)  # e.g. {"AUTHENTIC": .1, "MANIPULATED": .7, "AI_GENERATED": .2}
    extra: dict = field(default_factory=dict)


# ── Detectors ──────────────────────────────────────────────────────────────

class BaseDetector(ABC):
    name: str = "unnamed"
    version: str = "0.0"
    simulated: bool = False  # True only for demo detectors

    def __init__(self) -> None:
        self._loaded = False
        self.load_error: str | None = None  # set by the registry when load() crashed

    @property
    def loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        """Load weights here (called once at startup). Set self._loaded = True on success."""
        self._loaded = True

    def info(self) -> dict:
        return {
            "name": self.name,
            "version": self.version,
            "loaded": self.loaded,
            "simulated": self.simulated,
            **({"load_error": self.load_error} if self.load_error else {}),
        }


class PassportDetector(BaseDetector):
    @abstractmethod
    def predict(self, image: Image.Image) -> CountryResult | None:
        """Return the issuing country, or None if no model is available / nothing found."""


class ImageDetector(BaseDetector):
    @abstractmethod
    def predict(self, image: Image.Image) -> AuthenticityResult | None:
        """Return a verdict, or None if no model is available."""
