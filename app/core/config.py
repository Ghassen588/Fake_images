"""Central configuration. Every value can be overridden with an environment variable."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]


def _env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _default_data_dir() -> Path:
    """Outside the project on purpose: the source tree may be synced (OneDrive) or pushed (git)."""
    base = os.getenv("LOCALAPPDATA") or os.getenv("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "Forgescan"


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

    # Detector plug-ins: "auto", "placeholder", "demo", "face_forensics", or "package.module:ClassName"
    # "auto" (image)    = Kaggle face-forensics ensemble when its checkpoints are in models/, else placeholder.
    # "auto" (passport) = Kaggle MRZ reader when models/passport/ holds its weights, else placeholder.
    passport_detector: str = os.getenv("FORGESCAN_PASSPORT_DETECTOR", "auto")   # auto = MRZ reader if models/passport/ has the weights
    image_detector: str = os.getenv("FORGESCAN_IMAGE_DETECTOR", "auto")

    # Face-forensics ensemble (photo authenticity)
    image_model_config: str = os.getenv("FORGESCAN_IMAGE_MODEL_CONFIG", "forensics_config.json")
    torch_device: str = os.getenv("FORGESCAN_DEVICE", "auto")   # auto | cpu | cuda | cuda:0
    face_crop: bool = _env_bool("FORGESCAN_FACE_CROP", True)
    tta: bool = _env_bool("FORGESCAN_TTA", True)                 # horizontal-flip TTA, as in the notebook

    # Passport document checks after the MRZ read: specimen, dates, number format, printed zone vs MRZ (page OCR)
    document_checks: bool = _env_bool("FORGESCAN_DOCUMENT_CHECKS", True)

    # Demo mode swaps both placeholders for simulated detectors (UI testing only)
    demo_mode: bool = _env_bool("FORGESCAN_DEMO", False)

    # Accounts, cases, audit log and keys (never inside the project folder)
    data_dir: Path = Path(os.getenv("FORGESCAN_DATA_DIR") or _default_data_dir())
    session_hours: float = float(os.getenv("FORGESCAN_SESSION_HOURS", "8"))
    session_idle_minutes: float = float(os.getenv("FORGESCAN_SESSION_IDLE_MINUTES", "30"))
    cookie_secure: bool = _env_bool("FORGESCAN_COOKIE_SECURE", False)   # set to 1 behind HTTPS

    # Case storage (encrypted) and how long it is kept
    store_cases: bool = _env_bool("FORGESCAN_STORE_CASES", True)
    image_retention_days: float = float(os.getenv("FORGESCAN_IMAGE_RETENTION_DAYS", "30"))
    case_retention_days: float = float(os.getenv("FORGESCAN_CASE_RETENTION_DAYS", "365"))

    face_retention_days: float = float(os.getenv("FORGESCAN_FACE_RETENTION_DAYS", "90"))   # face embeddings (biometric)

    # Review deadlines, in hours after the scan
    review_hours: float = float(os.getenv("FORGESCAN_REVIEW_HOURS", "24"))
    urgent_review_hours: float = float(os.getenv("FORGESCAN_URGENT_REVIEW_HOURS", "4"))   # recommendation = reject

    # Risk rules (points and thresholds); empty = app/core/risk_rules.json
    risk_rules: str = os.getenv("FORGESCAN_RISK_RULES", "")

    static_dir: Path = BASE_DIR / "static"
    models_dir: Path = Path(os.getenv("FORGESCAN_MODELS_DIR", str(BASE_DIR / "models")))

    cors_origins: list[str] = field(default_factory=lambda: os.getenv("FORGESCAN_CORS", "").split(",") if os.getenv("FORGESCAN_CORS") else [])

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


settings = Settings()
