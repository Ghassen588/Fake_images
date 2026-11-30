"""
Model-independent forensics that run on every upload:

- strict image validation (real decode, not just the extension)
- SHA-256 / MD5 fingerprints
- EXIF metadata, with flags for editing software
- Error Level Analysis (ELA): re-compresses the image and amplifies the
  difference, so regions edited after the last save stand out.
"""
from __future__ import annotations

import base64
import hashlib
import io
from dataclasses import dataclass

from PIL import Image, ImageChops, ImageEnhance, ImageOps, UnidentifiedImageError
from PIL.ExifTags import TAGS

from app.core.config import settings


class InvalidImageError(ValueError):
    pass


_EDITING_SOFTWARE = (
    "photoshop", "gimp", "lightroom", "affinity", "pixelmator", "paint.net", "canva",
    "snapseed", "picsart", "facetune", "faceapp", "photopea", "illustrator", "corel",
    "stable diffusion", "midjourney", "dall", "firefly", "comfyui", "automatic1111", "novelai",
)

_EXIF_KEEP = (
    "Make", "Model", "Software", "DateTime", "DateTimeOriginal", "DateTimeDigitized",
    "LensModel", "ExposureTime", "FNumber", "ISOSpeedRatings", "FocalLength",
    "ImageDescription", "Artist", "Copyright", "ProcessingSoftware", "HostComputer",
)


@dataclass
class LoadedImage:
    image: Image.Image
    format: str
    width: int
    height: int
    mode: str
    size_bytes: int
    sha256: str
    md5: str


def load_image(data: bytes) -> LoadedImage:
    if not data:
        raise InvalidImageError("Empty file.")
    if len(data) > settings.max_upload_bytes:
        raise InvalidImageError(f"File exceeds {settings.max_upload_mb} MB limit.")
    try:
        probe = Image.open(io.BytesIO(data))
        probe.verify()  # integrity check
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidImageError("File is not a readable image.") from exc

    fmt = (image.format or "").upper()
    if fmt not in settings.allowed_formats:
        raise InvalidImageError(f"Unsupported format '{fmt or 'unknown'}'. Allowed: {', '.join(settings.allowed_formats)}.")

    return LoadedImage(
        image=ImageOps.exif_transpose(image) or image,
        format=fmt,
        width=image.width,
        height=image.height,
        mode=image.mode,
        size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        md5=hashlib.md5(data).hexdigest(),
    )


def extract_metadata(image: Image.Image) -> dict:
    exif_out: dict[str, str] = {}
    try:
        exif = image.getexif()
        merged = dict(exif)
        try:
            merged.update(exif.get_ifd(0x8769))  # Exif sub-IFD (DateTimeOriginal, ISO…)
        except Exception:
            pass
        for tag_id, value in merged.items():
            tag = TAGS.get(tag_id, str(tag_id))
            if tag in _EXIF_KEEP:
                if isinstance(value, bytes):
                    value = value.decode(errors="ignore")
                exif_out[tag] = str(value).strip("\x00 ")[:120]
    except Exception:
        pass

    info_software = " ".join(str(v) for k, v in image.info.items() if isinstance(v, str) and k.lower() in {"software", "parameters", "comment", "description"})
    haystack = (" ".join(exif_out.values()) + " " + info_software).lower()
    software_hits = sorted({s for s in _EDITING_SOFTWARE if s in haystack})

    flags = []
    if software_hits:
        flags.append({"level": "warn", "message": f"Editing / generation software signature: {', '.join(software_hits)}"})
    if not exif_out:
        flags.append({"level": "info", "message": "No EXIF metadata (stripped, screenshot, or generated image)"})
    elif "Make" not in exif_out and "Model" not in exif_out:
        flags.append({"level": "info", "message": "No camera make/model in EXIF"})
    if "parameters" in {k.lower() for k in image.info}:
        flags.append({"level": "warn", "message": "PNG 'parameters' chunk found (typical of Stable Diffusion output)"})

    return {"exif": exif_out, "software_signatures": software_hits, "flags": flags}


def _to_data_url(image: Image.Image, fmt: str = "JPEG", quality: int = 85) -> str:
    buf = io.BytesIO()
    image.save(buf, format=fmt, quality=quality)
    mime = "image/jpeg" if fmt == "JPEG" else f"image/{fmt.lower()}"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode()}"


def _shrink(image: Image.Image) -> Image.Image:
    img = image.copy()
    img.thumbnail((settings.preview_max_side, settings.preview_max_side))
    return img


def error_level_analysis(image: Image.Image, quality: int | None = None) -> dict:
    quality = quality or settings.ela_quality
    rgb = _shrink(image.convert("RGB"))

    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    recompressed = Image.open(buf)

    diff = ImageChops.difference(rgb, recompressed)
    extrema = diff.getextrema()
    max_diff = max(ch[1] for ch in extrema) or 1
    amplified = ImageEnhance.Brightness(diff).enhance(255.0 / max_diff)

    gray = diff.convert("L")
    hist = gray.histogram()
    total = sum(hist) or 1
    mean = sum(i * c for i, c in enumerate(hist)) / total
    high_ratio = sum(hist[20:]) / total  # share of pixels with a strong error level

    return {
        "quality": quality,
        "max_error": int(max_diff),
        "mean_error": round(mean, 3),
        "high_error_ratio": round(high_ratio, 5),
        "heatmap": _to_data_url(amplified),
    }


def preview(image: Image.Image) -> str:
    return _to_data_url(_shrink(image.convert("RGB")))
