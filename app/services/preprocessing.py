"""
Inference preprocessing for the face-forensics ensemble.

Designed to reproduce exactly what the models saw on Kaggle, and nothing else.

What the models were trained on (notebook44e53f2014):
  * face-centred, SQUARE portraits: FFHQ, CIPLAB (600x600), FFHQR, SFHQ-T2I
  * train: RandomResizedCrop(256, scale .82-1, ratio .92-1.08) + flip + jitter + JPEG q62-100
  * eval : Resize((256, 256), BICUBIC) -> ToTensor -> Normalize(ImageNet)
  * NO ELA, no denoising, no sharpening -> those must never reach the model

So the only job here is to turn an arbitrary upload into a face-centred square
crop that looks like the training distribution, then hand it to the *same*
eval transform. Rules (in order):

  1. EXIF orientation is already fixed upstream; transparent pixels go on white.
  2. Face found and it is small (narrower than 40% of the width -> wide shot):
     square crop around it with 35% margin per side (notebook's own rule).
  3. Face found, already large, but image is not square-ish:
     square crop centred on the face (notebook would squash -> distortion).
  4. No face, aspect ratio within the training range (0.92-1.08): use as-is.
  5. No face, non-square: square crop (centre; portrait images biased upward).

The crop is returned at full resolution; resizing to 256 happens in the
detector with the exact torchvision transform used for evaluation.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

log = logging.getLogger("forgescan.preprocessing")


@dataclass(frozen=True)
class PreprocessConfig:
    img_size: int = 256
    face_crop: bool = True
    wide_shot_ratio: float = 0.40      # crop tighter when face width < 40% of image width
    face_pad: float = 0.35              # margin on each side of the face box (notebook value)
    aspect_min: float = 0.92            # RandomResizedCrop ratio range seen in training
    aspect_max: float = 1.08
    portrait_bias: float = 0.35         # vertical anchor for faceless tall images (0=top, .5=centre)
    detect_max_side: int = 1600         # downscale before Haar detection, for speed
    min_face_px: int = 32               # min face size at detection scale
    min_face_confidence: float = 1.0    # Haar level weight; below this a box is ignored
    low_res_px: int = 128               # warn when the crop is smaller than this


@dataclass
class PreparedImage:
    crop: Image.Image                         # RGB, full-res, square-ish, ready for eval transform
    strategy: str                             # as_is | face_crop | face_square | center_square
    image_size: tuple[int, int]               # (w, h) of the oriented source image
    crop_box: tuple[int, int, int, int]       # (x1, y1, x2, y2) in source coords
    face_box: tuple[int, int, int, int] | None = None
    face_detected: bool = False
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "image_size": list(self.image_size),
            "crop_box": list(self.crop_box),
            "face_box": list(self.face_box) if self.face_box else None,
            "face_detected": self.face_detected,
            "crop_size": [self.crop.width, self.crop.height],
        }


def to_rgb(image: Image.Image) -> Image.Image:
    """RGB conversion that does not expose hidden colours under transparent pixels."""
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return image.convert("RGB")


class FacePreprocessor:
    def __init__(self, cfg: PreprocessConfig | None = None) -> None:
        self.cfg = cfg or PreprocessConfig()
        self._detector = None
        if self.cfg.face_crop:
            self._detector = self._load_haar()

    # ── face detection ───────────────────────────────────────────────
    @staticmethod
    def _load_haar():
        try:
            import cv2
        except ImportError:
            log.warning("opencv not installed: face cropping disabled")
            return None
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(path)
        if cascade.empty():
            log.warning("Haar cascade not found at %s: face cropping disabled", path)
            return None
        return cascade

    @property
    def face_detection_available(self) -> bool:
        return self._detector is not None

    def detect_face(self, rgb: Image.Image) -> tuple[int, int, int, int] | None:
        """Largest frontal face as (x, y, w, h) in source coordinates, or None."""
        if self._detector is None:
            return None
        import cv2

        w, h = rgb.size
        scale = min(1.0, self.cfg.detect_max_side / max(w, h))
        small = rgb if scale == 1.0 else rgb.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
        gray = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2GRAY)
        # detectMultiScale3 returns a confidence per box. Picking the most confident
        # box (not the largest, as the notebook did) avoids false positives on clothing.
        faces, _, weights = self._detector.detectMultiScale3(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(self.cfg.min_face_px, self.cfg.min_face_px), outputRejectLevels=True,
        )
        candidates = [(float(wt), tuple(int(v) for v in box)) for box, wt in zip(faces, weights) if float(wt) >= self.cfg.min_face_confidence]
        if not candidates:
            return None
        _, (x, y, fw, fh) = max(candidates, key=lambda c: (c[0], c[1][2] * c[1][3]))
        inv = 1.0 / scale
        return int(x * inv), int(y * inv), int(fw * inv), int(fh * inv)

    # ── geometry ─────────────────────────────────────────────────────
    @staticmethod
    def _square_window(cx: float, cy: float, side: float, w: int, h: int) -> tuple[int, int, int, int]:
        """Square of `side` centred on (cx, cy), shifted (not truncated) to stay inside the image."""
        side = int(round(min(side, w, h)))
        x1 = int(round(cx - side / 2))
        y1 = int(round(cy - side / 2))
        x1 = min(max(0, x1), w - side)
        y1 = min(max(0, y1), h - side)
        return x1, y1, x1 + side, y1 + side

    def _aspect_ok(self, w: int, h: int) -> bool:
        return self.cfg.aspect_min <= w / h <= self.cfg.aspect_max

    # ── main entry ───────────────────────────────────────────────────
    def __call__(self, image: Image.Image) -> PreparedImage:
        rgb = to_rgb(image)
        w, h = rgb.size
        warnings: list[str] = []

        face = self.detect_face(rgb) if self.cfg.face_crop else None
        face_box = None
        if face is not None:
            fx, fy, fw, fh = face
            face_box = (fx, fy, fx + fw, fy + fh)
            cx, cy = fx + fw / 2, fy + fh / 2
            if fw / w < self.cfg.wide_shot_ratio:
                side = max(fw, fh) * (1 + 2 * self.cfg.face_pad)
                box, strategy = self._square_window(cx, cy, side, w, h), "face_crop"
            elif not self._aspect_ok(w, h):
                box, strategy = self._square_window(cx, cy, min(w, h), w, h), "face_square"
            else:
                box, strategy = (0, 0, w, h), "as_is"
        else:
            if self.cfg.face_crop and self.face_detection_available:
                warnings.append("No frontal face detected. The model was trained on face portraits, so this result is less reliable.")
            if self._aspect_ok(w, h):
                box, strategy = (0, 0, w, h), "as_is"
            else:
                side = min(w, h)
                cy = (h - side) * self.cfg.portrait_bias + side / 2 if h > w else h / 2
                box, strategy = self._square_window(w / 2, cy, side, w, h), "center_square"

        crop = rgb.crop(box) if box != (0, 0, w, h) else rgb
        if min(crop.size) < self.cfg.low_res_px:
            warnings.append(f"Low-resolution input ({crop.width}x{crop.height}px) upscaled to {self.cfg.img_size}px; fine detail is lost.")

        return PreparedImage(
            crop=crop, strategy=strategy, image_size=(w, h), crop_box=tuple(int(v) for v in box),
            face_box=face_box, face_detected=face is not None, warnings=warnings,
        )
