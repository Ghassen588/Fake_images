"""
Image preprocessing for the passport MRZ models (YOLO11n-OBB line detector + CRNN/CTC
line recognizer, see app/services/mrz_reader.py).

Design: the models were trained on synthetic, evenly lit, flat passport pages. Real
uploads are phone photos: tilted, in perspective, shadowed, dim, blurred, tiny or huge.
Enhancing every upload would also alter the clean ones the models already read well,
so this module works as a *cascade*: the least modified version of the image is read
first, and stronger corrections are tried only while the MRZ check digits still fail.
The ICAO check digits are the referee: they tell, without ground truth, which reading
is right.

    upload (EXIF orientation already applied upstream)
      │
      ├─ 1. normalise      RGB, alpha on white, long side clamped to [min_side, max_side]
      ├─ 2. assess         brightness, contrast, sharpness, glare, resolution → warnings
      ├─ 3. cascade        original → illumination-corrected → document-rectified
      │                    → sharpened → rotated 90°/270° (only while nothing is found)
      │                    each read at 2 detector sizes (640 first); stop at the first fully valid MRZ
      │                    (line crops: anti-aliased, raw + contrast-normalised, both ways up;
      │                     see mrz_reader.crop_line / normalize_crop)
      ├─ 4. fuse           if still invalid: per-field check-digit voting across every
      │                    reading of every variant (mrz_reader.fuse_td3)
      └─ 5. map back       MRZ boxes returned in the original upload's coordinates

All geometric steps carry a 3×3 homography (original → variant) so boxes can be
mapped back exactly for the UI overlay.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator

import numpy as np
from PIL import Image

from app.services.preprocessing import to_rgb

log = logging.getLogger("forgescan.passport_preprocessing")


@dataclass(frozen=True)
class PassportPreprocessConfig:
    # 1. resolution: MRZ characters must stay legible, but beyond ~2.5k px only cost grows
    min_side: int = 1000            # upscale (bicubic) when the long side is below this
    max_side: int = 2560            # downscale (area) when the long side is above this
    # 3. cascade
    det_sizes: tuple[int, ...] | None = None   # None = reader default (640, then configured size)
    time_budget_ms: float = 4500    # no new variant is started past this
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    doc_min_area: float = 0.15      # page must cover ≥15% of the photo to be rectified
    doc_max_area: float = 0.92      # …and less than this (else it is already a scan)
    doc_margin: float = 0.06        # border kept around the rectified page (fraction of its long side)
    sharpen_amount: float = 1.2     # unsharp mask strength
    try_rotations: bool = True
    # 4. fusion
    fuse: bool = True
    # 2. quality thresholds (measured on the image scaled to a 1000 px long side)
    blur_threshold: float = 80.0    # variance of Laplacian below → blurry
    dark_threshold: float = 70.0    # mean gray below → under-exposed
    contrast_threshold: float = 35.0  # p95 - p5 below → washed out
    glare_threshold: float = 0.02   # fraction of saturated pixels above → glare
    low_res_side: int = 800         # original long side below → low resolution


# ─── data ──────────────────────────────────────────────────────────────────────
@dataclass
class Variant:
    name: str
    rgb: np.ndarray                 # H×W×3 uint8, what the detector sees
    H: np.ndarray                   # 3×3 homography: original upload → this variant
    note: str = ""


@dataclass
class Attempt:
    variant: str
    found: bool
    valid_score: float
    score: float
    ms: float


@dataclass
class PassportPreprocessOutcome:
    result: object                  # MRZResult, quads mapped to original upload coords
    variant: str | None             # variant that produced the result
    original_size: tuple[int, int]
    working_size: tuple[int, int]
    quality: dict
    warnings: list[str]
    attempts: list[Attempt] = field(default_factory=list)
    fused: bool = False
    total_ms: float = 0.0

    def as_dict(self) -> dict:
        return {
            "variant": self.variant,
            "fused": self.fused,
            "original_size": list(self.original_size),
            "working_size": list(self.working_size),
            "quality": self.quality,
            "attempts": [a.__dict__ for a in self.attempts],
            "total_ms": round(self.total_ms, 1),
        }


VARIANT_LABELS = {
    "original": "Original upload (resolution-normalised)",
    "illumination": "Shadow / exposure correction (flat-field + CLAHE)",
    "document": "Passport page detected and perspective-rectified",
    "sharpen": "Sharpened (unsharp mask) for a soft / blurred capture",
    "rotate90": "Rotated 90° clockwise",
    "rotate270": "Rotated 90° counter-clockwise",
}


# ─── geometry helpers ──────────────────────────────────────────────────────────
def _scale_h(s: float) -> np.ndarray:
    return np.array([[s, 0, 0], [0, s, 0], [0, 0, 1]], dtype=np.float64)


def map_quads(quads: list, H: np.ndarray) -> list:
    """Map [[x,y]*4] quads through homography H."""
    import cv2

    if not quads:
        return []
    pts = np.asarray(quads, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 4, 2).round(1).tolist()


def order_corners(pts: np.ndarray) -> np.ndarray:
    """4 points → [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


# ─── preprocessor ──────────────────────────────────────────────────────────────
class PassportPreprocessor:
    def __init__(self, cfg: PassportPreprocessConfig | None = None) -> None:
        self.cfg = cfg or PassportPreprocessConfig()

    # 1. normalise -------------------------------------------------------------
    def normalize(self, image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        """→ (RGB uint8 array, homography original → normalised)."""
        import cv2

        rgb = np.asarray(to_rgb(image))
        h, w = rgb.shape[:2]
        long_side = max(w, h)
        s = 1.0
        if long_side > self.cfg.max_side:
            s = self.cfg.max_side / long_side
            interp = cv2.INTER_AREA          # area-averaging: no aliasing of the thin MRZ strokes
        elif long_side < self.cfg.min_side:
            s = self.cfg.min_side / long_side
            interp = cv2.INTER_CUBIC
        if s != 1.0:
            rgb = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)
        return np.ascontiguousarray(rgb), _scale_h(s)

    # 2. assess ----------------------------------------------------------------
    def assess(self, rgb: np.ndarray, original_size: tuple[int, int]) -> tuple[dict, list[str]]:
        import cv2

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        s = 1000 / max(gray.shape)
        if s < 1:
            gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        p5, p95 = np.percentile(gray, (5, 95))
        q = {
            "brightness": round(float(gray.mean()), 1),
            "contrast": round(float(p95 - p5), 1),
            "sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1),
            "glare": round(float((gray >= 250).mean()), 4),
            "resolution": list(original_size),
        }
        c, warnings = self.cfg, []
        if max(original_size) < c.low_res_side:
            warnings.append(f"Low resolution ({original_size[0]}×{original_size[1]} px): MRZ characters may be too small to read reliably.")
        if q["sharpness"] < c.blur_threshold:
            warnings.append("The photo looks blurred or out of focus; hold the camera steady, closer to the MRZ.")
        if q["brightness"] < c.dark_threshold:
            warnings.append("The photo is under-exposed (too dark).")
        if q["contrast"] < c.contrast_threshold:
            warnings.append("Very low contrast (washed out or dim capture).")
        if q["glare"] > c.glare_threshold:
            warnings.append("Glare / reflections detected; tilt the passport slightly to avoid the light source.")
        return q, warnings

    # 3. variants --------------------------------------------------------------
    def illumination(self, rgb: np.ndarray) -> np.ndarray:
        """Flat-field correction (divide by the blurred background → removes shadows and
        light gradients, keeps dark ink dark) followed by CLAHE on luminance."""
        import cv2

        h, w = rgb.shape[:2]
        k = max(15, (max(h, w) // 25) | 1)                         # odd kernel ≫ stroke width
        small = cv2.resize(rgb, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k // 4 | 1, k // 4 | 1)))
        bg = cv2.GaussianBlur(cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR), (0, 0), k / 6)
        flat = rgb.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)
        flat = np.clip(flat * 235.0, 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(flat, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=self.cfg.clahe_clip, tileGridSize=(self.cfg.clahe_grid, self.cfg.clahe_grid))
        lab[..., 0] = clahe.apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    def find_document(self, rgb: np.ndarray) -> np.ndarray | None:
        """Corners (tl, tr, br, bl) of the passport page in rgb coordinates, or None."""
        import cv2

        h, w = rgb.shape[:2]
        s = 800 / max(h, w)
        small = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgb
        s = min(s, 1.0)
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
        area_img = gray.shape[0] * gray.shape[1]
        best = None
        for edges in (cv2.Canny(gray, 40, 120), cv2.Canny(gray, 20, 60)):
            edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
                area = cv2.contourArea(cnt)
                if not (self.cfg.doc_min_area * area_img <= area <= self.cfg.doc_max_area * area_img):
                    continue
                hull = cv2.convexHull(cnt)
                approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    best = approx.reshape(4, 2).astype(np.float32) / s
                    break
            if best is not None:
                break
        return order_corners(best) if best is not None else None

    def rectify(self, rgb: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import cv2

        tl, tr, br, bl = corners
        out_w = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
        out_h = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
        # keep a margin around the page: an edge-to-edge crop puts the MRZ against the
        # image border, unlike the training pages, and the detector then misses/clips it
        m = int(round(self.cfg.doc_margin * max(out_w, out_h)))
        dst = np.float32([[m, m], [m + out_w - 1, m], [m + out_w - 1, m + out_h - 1], [m, m + out_h - 1]])
        M = cv2.getPerspectiveTransform(corners, dst)
        fill = tuple(int(v) for v in np.median(rgb.reshape(-1, 3), axis=0))   # neutral backdrop colour
        warped = cv2.warpPerspective(rgb, M, (out_w + 2 * m, out_h + 2 * m), flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
        return warped, M.astype(np.float64)

    def sharpen(self, rgb: np.ndarray) -> np.ndarray:
        import cv2

        sigma = max(1.0, max(rgb.shape[:2]) / 1200)
        blur = cv2.GaussianBlur(rgb, (0, 0), sigma)
        return cv2.addWeighted(rgb, 1 + self.cfg.sharpen_amount, blur, -self.cfg.sharpen_amount, 0)

    @staticmethod
    def rotate(rgb: np.ndarray, clockwise: bool) -> tuple[np.ndarray, np.ndarray]:
        import cv2

        h, w = rgb.shape[:2]
        if clockwise:   # (x, y) → (h-1-y, x)
            return cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE), np.array([[0, -1, h - 1], [1, 0, 0], [0, 0, 1]], np.float64)
        # (x, y) → (y, w-1-x)
        return cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE), np.array([[0, 1, 0], [-1, 0, w - 1], [0, 0, 1]], np.float64)

    def variants(self, rgb: np.ndarray, H0: np.ndarray, state: dict, quality: dict | None = None) -> Iterator[Variant]:
        """Lazily yields the cascade. `state["found"]` is updated by the caller; rotations
        are only generated while no MRZ has been found at all, sharpening only for soft images."""
        yield Variant("original", rgb, H0)
        yield Variant("illumination", self.illumination(rgb), H0)
        corners = self.find_document(rgb)
        if corners is not None:
            warped, M = self.rectify(rgb, corners)
            state["document_corners"] = corners
            yield Variant("document", warped, M @ H0)
        if quality is None or quality.get("sharpness", 0) < 2 * self.cfg.blur_threshold:
            yield Variant("sharpen", self.sharpen(rgb), H0)
        if self.cfg.try_rotations and not state.get("found"):
            for cw, name in ((True, "rotate90"), (False, "rotate270")):
                if state.get("found"):
                    break
                rot, R = self.rotate(rgb, cw)
                yield Variant(name, rot, R @ H0)

    # 3-5. run the cascade -----------------------------------------------------
    def run(self, image: Image.Image, reader, on_attempt: Callable[[Attempt], None] | None = None) -> PassportPreprocessOutcome:
        """Preprocess `image` and read its MRZ with `reader` (an MRZReader, or anything
        with a compatible `read(rgb, det_sizes=...)`)."""
        from app.services.mrz_reader import MRZResult, fuse_td3

        t0 = time.perf_counter()
        original_size = image.size
        rgb, H0 = self.normalize(image)
        quality, warnings = self.assess(rgb, original_size)

        state: dict = {"found": False}
        best, best_variant, best_H = None, None, None
        attempts: list[Attempt] = []
        all_candidates: list[dict] = []
        for v in self.variants(rgb, H0, state, quality):
            if attempts and (time.perf_counter() - t0) * 1000 > self.cfg.time_budget_ms:
                log.info("Passport preprocessing: time budget reached after %d variants", len(attempts))
                break
            t = time.perf_counter()
            res = reader.read(v.rgb, det_sizes=self.cfg.det_sizes)
            att = Attempt(v.name, res.found, float(res.fields.get("valid_score", 0.0)) if res.found else 0.0,
                          round(float(getattr(res, "score", 0.0)), 3), round((time.perf_counter() - t) * 1000, 1))
            attempts.append(att)
            if on_attempt:
                on_attempt(att)
            if not res.found:
                continue
            state["found"] = True
            all_candidates.extend(getattr(res, "candidates", []) or [])
            if best is None or res.score > best.score:
                best, best_variant, best_H = res, v.name, v.H
            confident = getattr(reader, "is_confident", None)
            if confident(best) if confident else best.fields.get("valid"):
                break

        fused = False
        if best is None:
            best = MRZResult(found=False)
        else:
            if self.cfg.fuse and not best.fields.get("valid") and all_candidates:
                f = fuse_td3(all_candidates)
                if f is not None and f["valid_score"] > best.fields.get("valid_score", 0):
                    best.fields, best.lines, best.fused, fused = f, f["mrz"], True, True
            best.quads = map_quads(best.quads, np.linalg.inv(best_H))   # → original coords
            best.candidates = []                                         # internal, not for the API

        if not best.found:
            warnings.append("No MRZ found in any preprocessing variant (original, lighting-corrected, "
                            "rectified, sharpened, rotated).")
        return PassportPreprocessOutcome(
            result=best, variant=best_variant, original_size=original_size,
            working_size=(rgb.shape[1], rgb.shape[0]), quality=quality, warnings=warnings,
            attempts=attempts, fused=fused, total_ms=(time.perf_counter() - t0) * 1000,
        )
