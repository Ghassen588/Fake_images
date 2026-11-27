"""
TEMPLATE — copy this file to start integrating your trained models.

Activate with:
    FORGESCAN_IMAGE_DETECTOR=app.detectors.example_template:MobileNetImageDetector
    FORGESCAN_PASSPORT_DETECTOR=app.detectors.example_template:MRZPassportDetector

Everything below the imports is a sketch: replace the TODOs with your code.
"""
from __future__ import annotations

from PIL import Image

from app.core.config import settings

from .base import AuthenticityResult, CountryResult, ImageDetector, PassportDetector, Verdict


class MobileNetImageDetector(ImageDetector):
    """Example: quantised MobileNetV3 classifier (AUTHENTIC / MANIPULATED / AI_GENERATED)."""

    name = "mobilenetv3-int8"
    version = "1.0"
    weights = settings.models_dir / "image_detector.pt"   # or .onnx / .tflite

    CLASSES = [Verdict.AUTHENTIC, Verdict.MANIPULATED, Verdict.AI_GENERATED]

    def load(self) -> None:
        # import torch
        # self.model = torch.jit.load(self.weights, map_location="cpu").eval()
        # self.transform = ...  # resize 224, normalise, optional ELA channel
        self._loaded = self.weights.exists()

    def predict(self, image: Image.Image) -> AuthenticityResult | None:
        # x = self.transform(image.convert("RGB")).unsqueeze(0)
        # with torch.inference_mode():
        #     probs = self.model(x).softmax(-1)[0].tolist()
        probs = [1.0, 0.0, 0.0]  # TODO: replace with model output
        scores = {c.value: p for c, p in zip(self.CLASSES, probs)}
        best = max(range(len(probs)), key=probs.__getitem__)
        return AuthenticityResult(verdict=self.CLASSES[best], confidence=probs[best], scores=scores)


class MRZPassportDetector(PassportDetector):
    """Example: OCR the MRZ and read the issuing-state code (characters 3–5 of line 1)."""

    name = "mrz-ocr"
    version = "1.0"

    def load(self) -> None:
        # e.g. from passporteye import read_mrz   /   import easyocr
        self._loaded = True

    def predict(self, image: Image.Image) -> CountryResult | None:
        # mrz_line1 = ocr(image)            -> "P<TUNBEN<SALAH<<..."
        # code = mrz_line1[2:5].replace("<", "")
        code = None  # TODO
        if not code:
            return None
        return CountryResult(code=code, confidence=0.9, extra={"mrz_line1": "..."})
