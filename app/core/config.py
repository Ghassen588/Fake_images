"""Central configuration. Every value can be overridden with an environment variable."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]


def _env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    app_name: str = "FORGESCAN"
    version: str = "1.0.0"

    # Upload limits
    max_upload_mb: int = int(os.getenv("FORGESCAN_MAX_UPLOAD_MB", "15"))
    allowed_formats: tuple[str, ...] = ("JPEG", "PNG", "WEBP", "BMP", "TIFF")

    # Error Level Analysis
    ela_quality: int = int(os.getenv("FORGESCAN_ELA_QUALITY", "90"))
    preview_max_side: int = 900

    # Detector plug-ins: "placeholder", "demo", or "package.module:ClassName"
    passport_detector: str = os.getenv("FORGESCAN_PASSPORT_DETECTOR", "placeholder")
    image_detector: str = os.getenv("FORGESCAN_IMAGE_DETECTOR", "placeholder")

    # Demo mode swaps both placeholders for simulated detectors (UI testing only)
    demo_mode: bool = _env_bool("FORGESCAN_DEMO", False)

    static_dir: Path = BASE_DIR / "static"
    models_dir: Path = BASE_DIR / "models"

    cors_origins: list[str] = field(default_factory=lambda: os.getenv("FORGESCAN_CORS", "").split(",") if os.getenv("FORGESCAN_CORS") else [])

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


settings = Settings()
