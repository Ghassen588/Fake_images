"""Builds the active detectors from configuration."""
from __future__ import annotations

import importlib
import logging

from app.core.config import settings

from .base import ImageDetector, PassportDetector
from .placeholder import (
    DemoImageDetector,
    DemoPassportDetector,
    PlaceholderImageDetector,
    PlaceholderPassportDetector,
)

log = logging.getLogger("forgescan.detectors")


def _import_class(path: str):
    module_name, _, class_name = path.partition(":")
    if not class_name:
        raise ValueError(f"Detector path must look like 'package.module:ClassName', got '{path}'")
    return getattr(importlib.import_module(module_name), class_name)


def _build(spec: str, placeholder, demo, base_cls):
    if spec == "placeholder":
        cls = demo if settings.demo_mode else placeholder
    elif spec == "demo":
        cls = demo
    else:
        cls = _import_class(spec)
        if not issubclass(cls, base_cls):
            raise TypeError(f"{spec} must subclass {base_cls.__name__}")
    detector = cls()
    try:
        detector.load()
    except Exception:  # a broken model must not take the whole console down
        log.exception("Failed to load detector %s — falling back to placeholder", spec)
        detector = placeholder()
        detector.load()
    log.info("Detector ready: %s (loaded=%s, simulated=%s)", detector.name, detector.loaded, detector.simulated)
    return detector


class DetectorRegistry:
    def __init__(self) -> None:
        self.passport: PassportDetector = _build(
            settings.passport_detector, PlaceholderPassportDetector, DemoPassportDetector, PassportDetector
        )
        self.image: ImageDetector = _build(
            settings.image_detector, PlaceholderImageDetector, DemoImageDetector, ImageDetector
        )


_registry: DetectorRegistry | None = None


def get_registry() -> DetectorRegistry:
    global _registry
    if _registry is None:
        _registry = DetectorRegistry()
    return _registry
