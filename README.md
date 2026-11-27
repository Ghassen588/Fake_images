# FORGESCAN — Forgery Intelligence Console

A cybersecurity-ops style web console for detecting fake passports and manipulated images.
Part of *Project 1: Lightweight Fake / Tampered Image Detector* (Green AI + Cybersecurity + Image Processing).

| Mode | What it does today | What plugs in later |
|---|---|---|
| **01 · Passport analysis** | Upload, validation, ELA, EXIF, hashes | Country-extraction model → name, ISO code, flag, confidence |
| **02 · Photo authenticity** | Upload, validation, ELA, EXIF + editing-software detection, hashes | Classifier → AUTHENTIC / PHOTOSHOPPED / AI-GENERATED + scores |

Until a model is connected, the console shows **MODEL OFFLINE** for that slot instead of an invented answer. Everything else already runs on real data.

---

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run.py                      # → http://127.0.0.1:8000
python run.py --demo               # simulated model outputs, to preview the full UI
```

API docs (Swagger): <http://127.0.0.1:8000/docs> · Tests: `pytest`

Sample files to try are in `samples/`. `tampered.jpg` has a pasted block that lights up in the ELA view.

### Console controls
| Key | Action |
|---|---|
| `1` / `2` | Switch mode |
| `O` | Open file picker (drag & drop and Ctrl+V paste also work) |
| `Enter` | Execute scan |
| `Esc` | Clear target |

After a scan, use **ORIGINAL / ELA / SPLIT** above the viewer. In SPLIT you can drag the divider. **EXPORT** downloads the JSON report. Click a history entry to recall it.

---

## Project structure

```
forgescan/
├── run.py                      # launcher (--demo, --port, --reload)
├── requirements.txt
├── app/
│   ├── main.py                 # FastAPI app factory, serves UI + API
│   ├── core/config.py          # all settings (env-overridable)
│   ├── api/routes.py           # /api/health, /api/analyze/passport, /api/analyze/image
│   ├── services/
│   │   ├── analysis.py         # scan pipeline: validate → forensics → model → report
│   │   ├── forensics.py        # image validation, hashes, EXIF, Error Level Analysis
│   │   └── countries.py        # ICAO/ISO code → country name + flag
│   └── detectors/
│       ├── base.py             # ★ model contracts (PassportDetector, ImageDetector)
│       ├── placeholder.py      # offline + demo detectors
│       ├── registry.py         # picks the detector from config
│       └── example_template.py # ★ starting point for your models
├── models/                     # put weights here (git-ignored)
├── static/                     # frontend (no build step)
│   ├── index.html
│   ├── css/style.css
│   └── js/app.js
├── samples/                    # test images
└── tests/test_api.py
```

---

## Plugging in a model

1. Copy `app/detectors/example_template.py` (e.g. to `app/detectors/my_models.py`).
2. Implement `load()` (load weights from `models/`, set `self._loaded = True`) and `predict(image: PIL.Image)`.
   - **Passport:** return `CountryResult(code="TUN", confidence=0.97)`. `code` is the MRZ issuing-state code (ICAO 9303, e.g. `TUN`, `FRA`, `D`). Name and flag are resolved for you.
   - **Photo:** return `AuthenticityResult(verdict=Verdict.MANIPULATED, confidence=0.88, scores={"AUTHENTIC": .07, "MANIPULATED": .88, "AI_GENERATED": .05})`.
3. Point the app at your class:

```bash
# Linux / macOS
export FORGESCAN_PASSPORT_DETECTOR=app.detectors.my_models:MyPassportDetector
export FORGESCAN_IMAGE_DETECTOR=app.detectors.my_models:MyImageDetector
# Windows PowerShell
$env:FORGESCAN_IMAGE_DETECTOR="app.detectors.my_models:MyImageDetector"

python run.py
```

The status pills turn green (**LOADED**) and results appear automatically. If a model fails to load, the app logs the error and falls back to OFFLINE without crashing.

> Brief's suggested pipeline: ELA preprocessing → MobileNetV3 / EfficientNet-Lite → INT8 quantization. `forensics.error_level_analysis()` is ready to reuse in your model's preprocessing.

---

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `FORGESCAN_PASSPORT_DETECTOR` | `placeholder` | `placeholder`, `demo`, or `module:Class` |
| `FORGESCAN_IMAGE_DETECTOR` | `placeholder` | same |
| `FORGESCAN_DEMO` | `0` | `1` = simulated outputs for both placeholders |
| `FORGESCAN_MAX_UPLOAD_MB` | `15` | upload limit |
| `FORGESCAN_ELA_QUALITY` | `90` | JPEG quality used for ELA |
| `FORGESCAN_CORS` | — | comma-separated origins, if the UI is hosted elsewhere |

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/health` | — | status, limits, detector states |
| POST | `/api/analyze/passport` | multipart `file` | `scan_id`, `file`, `model`, `country` (or `null`), `forensics` |
| POST | `/api/analyze/image` | multipart `file` | `scan_id`, `file`, `model`, `authenticity` (or `null`), `forensics` |

Uploads are verified by actually decoding the image. Accepted formats: JPEG, PNG, WEBP, BMP, TIFF. Invalid files return `422`.
