"""
Photo-authenticity detector: ConvNeXt-Small + EfficientNet-B2 ensemble
trained in Kaggle notebook44e53f2014 (3 classes: normal / ai_generated / photoshopped).

Inference is a faithful port of the notebook's FaceAuthenticityAnalyzer:
  face-aware square crop -> Resize(256, BICUBIC) -> ToTensor -> Normalize(ImageNet)
  -> each model: average logits of original + horizontal flip (TTA)
  -> weighted sum of logits (0.65 / 0.35) -> softmax(logits / temperature)
  -> AUTHENTIC if P(normal) >= threshold, else the larger of AI / photoshopped.

Expected files in models/ (names come from forensics_config.json):
  convnext_small_3class.pth, efficientnet_b2_3class.pth, forensics_config.json
"""
from __future__ import annotations

import base64
import io
import json
import logging
import threading
import time
from pathlib import Path

from PIL import Image

from app.core.config import settings
from app.services.preprocessing import FacePreprocessor, PreprocessConfig

from .base import AuthenticityResult, ImageDetector, Verdict

log = logging.getLogger("forgescan.face_forensics")

# Same values as the notebook's CFG; used when forensics_config.json is absent.
DEFAULT_CONFIG: dict = {
    "class_names": ["normal", "ai_generated", "photoshopped"],
    "img_size": 256,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "temperature": 1.0,
    "calibrated": False,
    "authenticity_threshold": 0.50,
    "models": [
        {"name": "convnext_small", "timm_id": "convnext_small.fb_in22k_ft_in1k_384",
         "checkpoint": "convnext_small_3class.pth", "weight": 0.65},
        {"name": "efficientnet_b2", "timm_id": "tf_efficientnet_b2.ns_jft_in1k",
         "checkpoint": "efficientnet_b2_3class.pth", "weight": 0.35},
    ],
}

CLASS_TO_VERDICT = {
    "normal": Verdict.AUTHENTIC,
    "ai_generated": Verdict.AI_GENERATED,
    "photoshopped": Verdict.MANIPULATED,
}


def load_model_config(models_dir: Path, filename: str) -> dict:
    path = models_dir / filename
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))  # deep copy
    if path.exists():
        cfg.update(json.loads(path.read_text(encoding="utf-8")))
        cfg.setdefault("calibrated", cfg.get("temperature", 1.0) != 1.0)
    return cfg


def checkpoints_present(models_dir: Path | None = None, filename: str | None = None) -> bool:
    models_dir = models_dir or settings.models_dir
    cfg = load_model_config(models_dir, filename or settings.image_model_config)
    return any((models_dir / m["checkpoint"]).exists() for m in cfg["models"])


def _clean_state_dict(state: dict) -> dict:
    if "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    return {k.removeprefix("module."): v for k, v in state.items()}


def _thumb_data_url(img: Image.Image, size: int) -> str:
    buf = io.BytesIO()
    img.convert("RGB").resize((size, size), Image.BICUBIC).save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class FaceForensicsImageDetector(ImageDetector):
    name = "face-forensics-ensemble"
    version = "kaggle-v1"

    def __init__(self, models_dir: Path | None = None, config_file: str | None = None) -> None:
        super().__init__()
        self.models_dir = Path(models_dir or settings.models_dir)
        self.config_file = config_file or settings.image_model_config
        self.cfg: dict = {}
        self.models: list[tuple[str, object, float]] = []  # (name, net, weight)
        self.device = None
        self.transform = None
        self.preprocessor: FacePreprocessor | None = None
        self._lock = threading.Lock()

    # ── loading ──────────────────────────────────────────────────────
    def load(self) -> None:
        import timm
        import torch
        from torchvision import transforms

        self.cfg = load_model_config(self.models_dir, self.config_file)
        n_classes = len(self.cfg["class_names"])
        unknown = set(self.cfg["class_names"]) - CLASS_TO_VERDICT.keys()
        if unknown:
            raise ValueError(f"Unknown class names in config: {unknown}")

        dev = settings.torch_device
        self.device = torch.device("cuda" if dev == "auto" and torch.cuda.is_available() else ("cpu" if dev == "auto" else dev))

        for spec in self.cfg["models"]:
            ckpt = self.models_dir / spec["checkpoint"]
            if not ckpt.exists():
                log.warning("Checkpoint missing, skipping %s: %s", spec["name"], ckpt)
                continue
            t0 = time.perf_counter()
            net = timm.create_model(spec["timm_id"], pretrained=False, num_classes=n_classes)
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            net.load_state_dict(_clean_state_dict(state))
            net.to(self.device).eval()
            self.models.append((spec["name"], net, float(spec["weight"])))
            log.info("Loaded %s (%s) in %.1fs", spec["name"], ckpt.name, time.perf_counter() - t0)

        if not self.models:
            self._loaded = False
            log.warning("No face-forensics checkpoints found in %s", self.models_dir)
            return

        # Renormalise weights if a model is missing, so probabilities stay comparable
        total = sum(w for _, _, w in self.models)
        self.models = [(n, m, w / total) for n, m, w in self.models]

        size = int(self.cfg["img_size"])
        # EXACT copy of the notebook's eval_tf
        self.transform = transforms.Compose([
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(self.cfg["mean"], self.cfg["std"]),
        ])
        self.preprocessor = FacePreprocessor(PreprocessConfig(img_size=size, face_crop=settings.face_crop))
        self.name = "ensemble:" + "+".join(n for n, _, _ in self.models)
        self._loaded = True

    def info(self) -> dict:
        data = super().info()
        if self.loaded:
            data.update({
                "device": str(self.device),
                "members": [{"name": n, "weight": round(w, 3)} for n, _, w in self.models],
                "temperature": self.cfg.get("temperature", 1.0),
                "calibrated": bool(self.cfg.get("calibrated")),
                "face_detection": self.preprocessor.face_detection_available if self.preprocessor else False,
            })
        return data

    # ── inference ────────────────────────────────────────────────────
    def prepare(self, image: Image.Image):
        """Preprocessing only (exposed for tests and the Kaggle parity check)."""
        prepared = self.preprocessor(image)
        return prepared, self.transform(prepared.crop).unsqueeze(0)

    def edit_map(self, x, class_index: int, prepared) -> dict | None:
        """Grad-CAM: which parts of the model input pushed towards the suspicious class.
        A coarse 8×8 grid in the source image's coordinates, 0–100. It explains the model's
        verdict; it does not prove that those pixels were edited."""
        import torch
        import torch.nn.functional as F

        total = None
        for _, net, weight in self.models:
            with torch.no_grad():
                features = net.forward_features(x)
            features = features.detach().requires_grad_(True)
            with torch.enable_grad():
                grad, = torch.autograd.grad(net.forward_head(features)[0, class_index], features)
            cam = F.relu((grad.mean(dim=(2, 3), keepdim=True) * features.detach()).sum(dim=1, keepdim=True))
            peak = float(cam.max())
            if peak > 0:
                cam = F.interpolate(cam / peak, size=(8, 8), mode="bilinear", align_corners=False)[0, 0] * weight
                total = cam if total is None else total + cam
        if total is None:
            return None
        grid = (total / total.max() * 100).round().int().cpu().tolist()
        return {"grid": grid, "box": list(prepared.crop_box), "image_size": list(prepared.image_size)}

    def predict(self, image: Image.Image) -> AuthenticityResult | None:
        import torch
        import torch.nn.functional as F

        t0 = time.perf_counter()
        with self._lock, torch.inference_mode():
            prepared, x = self.prepare(image)
            x = x.to(self.device)
            batch = torch.cat([x, torch.flip(x, dims=[-1])]) if settings.tta else x

            temperature = float(self.cfg.get("temperature", 1.0))
            ens_logits = None
            per_model = {}
            for name, net, weight in self.models:
                logits = net(batch).float().mean(dim=0, keepdim=True)  # TTA average
                per_model[name] = F.softmax(logits / temperature, dim=-1)[0].cpu().tolist()
                ens_logits = weight * logits if ens_logits is None else ens_logits + weight * logits
            probs = F.softmax(ens_logits / temperature, dim=-1)[0].cpu().tolist()

        names = self.cfg["class_names"]
        p = dict(zip(names, probs))
        p_normal, p_ai, p_ps = p["normal"], p["ai_generated"], p["photoshopped"]

        if p_normal >= float(self.cfg["authenticity_threshold"]):
            verdict, confidence = Verdict.AUTHENTIC, p_normal
        else:
            verdict = Verdict.AI_GENERATED if p_ai >= p_ps else Verdict.MANIPULATED
            confidence = p_ai + p_ps  # manipulation risk

        heat = None
        if verdict is not Verdict.AUTHENTIC:
            try:
                with self._lock:
                    heat = self.edit_map(x.clone(), names.index("ai_generated" if verdict is Verdict.AI_GENERATED else "photoshopped"), prepared)
            except Exception:      # an explanation must not cost us the verdict
                log.exception("Heatmap failed")

        def to_verdict_keys(values: list[float]) -> dict:
            return {CLASS_TO_VERDICT[n].value: round(v, 4) for n, v in zip(names, values)}

        return AuthenticityResult(
            verdict=verdict,
            confidence=confidence,
            scores=to_verdict_keys(probs),
            extra={
                "manipulation_risk": round(p_ai + p_ps, 4),
                "threshold": float(self.cfg["authenticity_threshold"]),
                "temperature": temperature,
                "calibrated": bool(self.cfg.get("calibrated")),
                "per_model": {n: to_verdict_keys(v) for n, v in per_model.items()},
                "preprocessing": prepared.as_dict(),
                "edit_map": heat,
                "model_input": _thumb_data_url(prepared.crop, int(self.cfg["img_size"])),
                "warnings": prepared.warnings,
                "tta": settings.tta,
                "device": str(self.device),
                "inference_ms": round((time.perf_counter() - t0) * 1000, 1),
            },
        )
