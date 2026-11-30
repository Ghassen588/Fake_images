# FORGESCAN — Forgery Intelligence Console

A cybersecurity-ops style web console for detecting fake passports and manipulated images.
Part of *Project 1: Lightweight Fake / Tampered Image Detector* (Green AI + Cybersecurity + Image Processing).

| Mode | What it does today | What plugs in later |
|---|---|---|
| **01 · Passport analysis** | Upload, validation, ELA, EXIF, hashes | Country-extraction model → name, ISO code, flag, confidence |
| **02 · Photo authenticity** | **Kaggle ensemble (ConvNeXt-Small + EfficientNet-B2)** → REAL / PHOTOSHOPPED / AI-GENERATED, plus ELA, EXIF, hashes | — |

If a model's weights are missing, its slot shows **MODEL OFFLINE** instead of an invented answer. Everything else still runs on real data.

---

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
# CPU-only PyTorch (≈200 MB instead of ≈2.5 GB). Skip this line if you have an NVIDIA GPU.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
# put convnext_small_3class.pth and efficientnet_b2_3class.pth in models/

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
│   │   ├── preprocessing.py    # face-aware square crop matched to the training data
│   │   ├── passport_preprocessing.py  # passport cascade: normalise → assess → variants → fuse
│   │   ├── mrz_reader.py       # MRZ detector + recognizer + ICAO parser
│   │   └── countries.py        # ICAO/ISO code → country name + flag
│   └── detectors/
│       ├── base.py             # ★ model contracts (PassportDetector, ImageDetector)
│       ├── placeholder.py      # offline + demo detectors
│       ├── registry.py         # picks the detector from config ("auto" finds the weights)
│       ├── face_forensics.py   # ★ Kaggle ensemble: TTA, temperature, verdict rule
│       └── example_template.py # ★ starting point for your models
├── models/                     # weights (git-ignored) + forensics_config.json (tracked)
├── kaggle/calibrate_and_export.py  # run on Kaggle: calibration + preprocessing study
├── static/                     # frontend (no build step)
│   ├── index.html
│   ├── css/style.css
│   └── js/app.js
├── samples/                    # test images
└── tests/test_api.py
```

---

## Passport model (Kaggle MRZ reader)

Reads the two MRZ lines at the bottom of the passport photo page and extracts surname, given names,
issuing country, nationality, passport number, date of birth, sex and expiry date, then validates the
5 ICAO check digits. A failed check digit is flagged as a misread or a possible forgery.

Put the Kaggle export (`mrz_export.zip`) files here; the app picks them up automatically:
```
models/passport/
├── mrz_detector.pt      # YOLO11n-OBB, finds the two MRZ lines (any rotation)
├── mrz_recognizer.pt    # CRNN + CTC, reads 44 characters per line
└── mrz_config.json      # detector input size / threshold + training metrics
```
(`.pt` files may download as `.zip`: rename them back to `.pt`, don't unzip.)
The reading code is vendored in `app/services/mrz_reader.py` (started from the export; the app copy adds
anti-aliased line crops, contrast-normalised crops, TD3 structure scoring and multi-reading fusion).

### Passport preprocessing (`app/services/passport_preprocessing.py`)

The models were trained on flat, evenly lit synthetic pages; uploads are phone photos. Enhancing every
upload would also change the clean ones the models already read well, so preprocessing is a **cascade**
judged by the ICAO check digits: the least-modified image is read first, stronger corrections only run
while check digits still fail.

1. **Normalise:** EXIF orientation (done on upload), RGB with transparency on white, long side clamped to
   1000–2560 px (bicubic up, area-average down).
2. **Assess:** brightness, contrast, sharpness (variance of Laplacian), glare, resolution → user warnings.
3. **Cascade:** `original` → `illumination` (flat-field shadow removal + CLAHE) → `document` (page found
   and perspective-rectified) → `sharpen` (unsharp mask) → `rotate90` / `rotate270` (only if no MRZ was
   found at all). Each variant is detected at two input sizes (640, then the configured one) and stops at the first
   fully valid MRZ.
4. **Line geometry:** on real passports the detector finds each MRZ line's position and angle but its
   box stops short of both ends, so each box is extended along the line to where the ink really ends
   (both lines share one extent). If only one line is detected, the other is searched at the TD3 line
   pitch. A line read with missing/extra characters is re-aligned on the fixed line-2 layout so
   nationality and dates never shift. Text that does not look like an MRZ (e.g. an ID-card front) is
   rejected as "no MRZ" instead of being parsed.
5. **Line crops for the recognizer:** rectified at native resolution then area-downscaled to 48×640
   (no aliasing), read raw and contrast-normalised, both ways up; the best-scoring reading wins.
6. **Fusion:** if no single reading validates, each check-digit-protected field is taken from a reading
   where *its own* check digit passes, and name characters are voted across readings. A field that fails
   in every reading stays failed, so an altered MRZ is still flagged.
7. **Look-alike repair:** `O`↔`0` / `I`↔`1` confusions inside the alphanumeric passport number are
   corrected only when the field's check digit *and* the composite both confirm a unique fix; every
   correction is shown to the user as a warning.
8. MRZ boxes are mapped back to the upload's coordinates through the variant's homography.

The report shows which variant succeeded, every attempt and the quality metrics.

### Document checks (`app/services/document_checks.py`)

A valid MRZ proves little alone: the check-digit algorithm is public, so forgers compute correct digits.
After the MRZ is read, these checks run and appear in the report as pass / warn / fail / skip:

| Check | Fails or warns when |
|---|---|
| Specimen / sample | Issuer is UTO (Utopia, ICAO's fictional state), a published sample identity (Erika Mustermann, Anna Maria Eriksson…), or a word such as SPECIMEN / MUSTER is printed on the page |
| Date logic | A date is not a real calendar date, birth is in the future, age over 120, expiry before birth, or validity over 10 years |
| Validity | The document has expired (warn) |
| Passport-number format | The number does not match its issuer's pattern (D, GBR, USA, FRA so far; others skip) |
| Printed zone vs MRZ | The page is read with OCR (RapidOCR, CPU, ~2–4 s) and the MRZ's surname, given names, number, birth and expiry dates are looked for in it. Two key fields missing → fail (altered MRZ or substituted page); one → warn; softened to warn when the MRZ itself fails its check digits (likely a misread) |

Disable with `FORGESCAN_DOCUMENT_CHECKS=0`. Without `rapidocr_onnxruntime` installed, the printed-zone check reports `skip`.

## Photo-authenticity model (Kaggle ensemble)

Source: Kaggle notebook `notebook44e53f2014`. Three classes (normal / ai_generated / photoshopped),
trained on FFHQ, StyleGAN (140k), SFHQ-T2I diffusion faces, CIPLAB and FFHQR retouches.

| Member | Val macro-acc | Checkpoint | Ensemble weight |
|---|---|---|---|
| ConvNeXt-Small (in22k) | 93.07% (epoch 8/8) | `convnext_small_3class.pth` | 0.65 |
| EfficientNet-B2 (Noisy Student) | 90.80% (epoch 5/8, run ran out of RAM) | `efficientnet_b2_3class.pth` | 0.35 |

**Inference pipeline** (`app/services/preprocessing.py` → `app/detectors/face_forensics.py`):

1. EXIF orientation fixed, transparency flattened onto white.
2. Face-aware square crop. The models only ever saw face-centred square portraits:
   - small face in a wide shot → square crop around the face with 35% margin (notebook rule, improved: picks the most confident face, not the largest, and shifts the square instead of cutting it);
   - large face in a non-square photo → square crop centred on the face (the notebook would have squashed it);
   - no face → used as-is if almost square (aspect 0.92–1.08, the training range), otherwise square centre crop. A warning is shown, because the model is face-specific.
3. `Resize((256,256), BICUBIC) → ToTensor → Normalize(ImageNet)`: byte-for-byte the notebook's `eval_tf` (enforced by a test).
4. Horizontal-flip TTA, weighted logit ensemble, `softmax(logits / temperature)`.
5. Verdict: REAL if P(real) ≥ threshold (0.50), otherwise AI-GENERATED or PHOTOSHOPPED, whichever is larger.

**Not** applied on purpose: ELA, denoising, sharpening, JPEG re-compression. The models were never trained on those, so they would only add a train/serve mismatch. ELA is still computed, but only as a separate visual layer for the analyst.

**Calibration.** The Kaggle run crashed before the calibration cell, so `models/forensics_config.json` ships with `temperature = 1.0` (shown as UNCALIBRATED in the UI). Run `kaggle/calibrate_and_export.py` on Kaggle and copy the resulting `forensics_config.json` into `models/`.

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

## First sign-in

```bash
python manage.py create-user YOUR_NAME --role admin     # asks for a password (12+ characters)
python run.py
```

Accounts, cases, the audit log and the encryption key live in `%LOCALAPPDATA%\Forgescan` (Linux: `~/.local/share/Forgescan`),
outside the project on purpose. **Back up `master.key`: without it stored cases cannot be read.** In production set
`FORGESCAN_DATA_KEY` (base64, 32 bytes) from a secret store instead. The server refuses to listen beyond this computer
unless `FORGESCAN_COOKIE_SECURE=1` is set, which requires an HTTPS proxy in front.

| Role | Can do |
|---|---|
| `admin` | everything, including users and deleting cases |
| `analyst` | scan, review and decide cases |
| `auditor` | read cases, audit log and evaluation |
| `submitter` | upload only; gets a receipt, never the result |

## Operations

- **Audit log:** every sign-in, scan, case view and decision, chained with a keyed MAC (`python manage.py verify-audit`).
- **Cases:** reports and images are encrypted (AES-256-GCM). Images are kept 30 days, face embeddings 90, cases 365.
- **Risk:** points and thresholds in `app/core/risk_rules.json`. They are starting values, not validated. Missing evidence is never approved.
- **Review:** claim, decide, label. A rejection needs a second analyst.
- **Duplicates:** same file, near-identical image, passport number and face. Face search is off until you run
  `python scripts/download_face_models.py`; embeddings are biometric data, so check your legal basis first.
- **Second portrait:** the main photo is compared with the ghost image (needs the face models).
- **Heatmap:** shows which areas drove a suspicious photo verdict. It explains the model; it is not proof of an edit.
- **Fraud rings and dashboard:** groups of linked cases, volumes, late cases, fraud share and analyst disagreement.
- **Evaluation:** `python scripts/evaluate.py manifest.csv` on an independent labelled set; the console shows the same figures for reviewed cases.

Not included: multi-factor sign-in, liveness, NFC, ID cards (TD1), background jobs, key rotation. Not a substitute for a legal review.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `FORGESCAN_PASSPORT_DETECTOR` | `placeholder` | `placeholder`, `demo`, or `module:Class` |
| `FORGESCAN_IMAGE_DETECTOR` | `auto` | `auto` = Kaggle ensemble if weights are in `models/`, else placeholder; also `face_forensics`, `placeholder`, `demo`, `module:Class` |
| `FORGESCAN_MODELS_DIR` | `models/` | where weights + `forensics_config.json` live |
| `FORGESCAN_DEVICE` | `auto` | `cpu`, `cuda`, `cuda:0` … |
| `FORGESCAN_FACE_CROP` | `1` | `0` disables face detection/cropping |
| `FORGESCAN_TTA` | `1` | `0` disables flip TTA (≈2× faster, slightly less accurate) |
| `FORGESCAN_DEMO` | `0` | `1` = simulated outputs for both placeholders |
| `FORGESCAN_MAX_UPLOAD_MB` | `15` | upload limit |
| `FORGESCAN_ELA_QUALITY` | `90` | JPEG quality used for ELA |
| `FORGESCAN_DATA_DIR` | see First sign-in | accounts, cases, key |
| `FORGESCAN_DATA_KEY` | — | base64 32-byte key, instead of `master.key` |
| `FORGESCAN_COOKIE_SECURE` | `0` | `1` behind HTTPS |
| `FORGESCAN_SESSION_HOURS` / `_SESSION_IDLE_MINUTES` | `8` / `30` | session limits |
| `FORGESCAN_STORE_CASES` | `1` | `0` = keep nothing |
| `FORGESCAN_IMAGE_RETENTION_DAYS` / `_FACE_RETENTION_DAYS` / `_CASE_RETENTION_DAYS` | `30` / `90` / `365` | retention |
| `FORGESCAN_REVIEW_HOURS` / `_URGENT_REVIEW_HOURS` | `24` / `4` | review deadlines |
| `FORGESCAN_RISK_RULES` | — | another rules file |
| `FORGESCAN_CORS` | — | comma-separated origins, if the UI is hosted elsewhere |

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/health` | — | status, limits, detector states |
| POST | `/api/analyze/passport` | multipart `file` | `scan_id`, `file`, `model`, `country` (or `null`), `forensics` |
| POST | `/api/analyze/image` | multipart `file` | `scan_id`, `file`, `model`, `authenticity` (or `null`), `forensics` |

Uploads are verified by actually decoding the image. Accepted formats: JPEG, PNG, WEBP, BMP, TIFF. Invalid files return `422`.
