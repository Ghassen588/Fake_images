# Integrating the Kaggle photo-authenticity models: step by step

Branch: `integrate-face-forensics` · Models: `convnext_small_3class.pth`, `efficientnet_b2_3class.pth`

---

## What I found in the Kaggle notebook

| Item | Finding | Consequence for the app |
|---|---|---|
| Classes | `normal`, `ai_generated`, `photoshopped` (index 0/1/2) | mapped to REAL / AI-GENERATED / PHOTOSHOPPED |
| Training data | face-centred **square** portraits (FFHQ, StyleGAN, SFHQ-T2I, CIPLAB, FFHQR) | inputs must be face-centred squares → face-aware crop |
| Eval transform | `Resize((256,256), BICUBIC) → ToTensor → Normalize(ImageNet)` | reproduced exactly (a test checks equality) |
| Augmentations | RandomResizedCrop ratio 0.92–1.08, flip, colour jitter, **JPEG q62–100** | small aspect changes and JPEG are fine; big squashing is not |
| ELA | **not used** in training | ELA must never be fed to the model; it stays a visual layer |
| Inference | flip TTA, logit ensemble 0.65/0.35, temperature, P(normal) ≥ 0.5 | ported 1:1 |
| ConvNeXt-Small | finished 8/8 epochs, best val macro-acc **93.07%** | ✔ |
| EfficientNet-B2 | **kernel died at epoch 6 (out of RAM)**; saved checkpoint = epoch 5, **90.80%** | ✔ usable |
| Calibration/test/export cells | **never ran** (`In [ ]`) → no temperature, no test score, no `forensics_config.json` | app ships a default config (T = 1.0); calibrate with step 6 |
| Latent bug | `calibrate_temperature()` uses logits made under `torch.inference_mode()` → would crash | fixed in `kaggle/calibrate_and_export.py` |
| Face cropper | picks the *largest* Haar box and truncates the square at image borders | app picks the *most confident* box and shifts the square inside the image |

---

## Step 1: Get the code into your repo

**Option A: git patch (recommended)**
```bash
cd Fake_images
git checkout -b integrate-face-forensics
git am < integrate-face-forensics.patch       # creates the commit for you
```

**Option B: copy files.** Unzip `forgescan_face_forensics_update.zip` at the root of the repo and let it overwrite. Files:

| Status | File |
|---|---|
| NEW | `app/services/preprocessing.py` |
| NEW | `app/detectors/face_forensics.py` |
| NEW | `kaggle/calibrate_and_export.py` |
| NEW | `tests/test_face_forensics.py` |
| NEW | `docs/INTEGRATION_STEPS.md` |
| CHANGED | `app/core/config.py`: `auto` detector, models dir, device, face-crop, TTA settings |
| CHANGED | `app/detectors/registry.py`: `auto` / `face_forensics` resolution |
| CHANGED | `models/forensics_config.json`: new, tracked default config |
| CHANGED | `models/README.md`, `.gitignore` (keep config tracked, weights ignored) |
| CHANGED | `requirements.txt`: torch, torchvision, timm, opencv 4.x, numpy |
| CHANGED | `static/js/app.js`, `static/css/style.css`, `static/index.html`: model-input preview, face/crop overlay, per-model bars, calibration tag |
| CHANGED | `tests/test_api.py`: isolated from real weights |
| CHANGED | `README.md` |

## Step 2: Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU build, ~200 MB
pip install -r requirements.txt
```
With an NVIDIA GPU, skip the first `pip` line. `FORGESCAN_DEVICE=auto` uses CUDA automatically.

## Step 3: Put the weights in `models/`

```
models/
├── convnext_small_3class.pth      (198 MB, from Kaggle Output → face_forensics_v2)
├── efficientnet_b2_3class.pth     ( 31 MB)
├── forensics_config.json          (already there)
└── README.md
```
The file names must match exactly. They're git-ignored, so they won't be pushed to GitHub.

## Step 4: Run the tests

```bash
pytest -q
```
Expect **32 passed**. The model tests build both architectures with random weights in a temp folder, so they run even without your real checkpoints.

## Step 5: Run the app and check it

```bash
python run.py
```
- Terminal: `Loaded convnext_small …` and `Loaded efficientnet_b2 …`
- Browser http://127.0.0.1:8000: the **IMG-MODEL** pill is green **LOADED**
- Mode **02**, drop a face photo, then **EXECUTE SCAN**. You should see:
  - an amber **FACE** box and a dashed **MODEL CROP** on the photo
  - the verdict, with REAL / PHOTOSHOPPED / AI-GENERATED bars
  - a **MODEL INPUT** thumbnail: the exact 256×256 image the network received
  - per-model bars (ConvNeXt vs EfficientNet)
  - an amber **UNCALIBRATED T=1.000** tag, until Step 6 is done

CPU speed: about 0.3–0.8 s per photo with TTA. `FORGESCAN_TTA=0` roughly halves that.

## Step 6: Calibrate on Kaggle (recommended, about 30 min, no retraining)

1. Open the notebook on Kaggle → **Edit** (or **Copy & Edit**).
2. Right panel → **Add Input** → **Your Work** → `notebook44e53f2014` (this attaches its output with the two `.pth` files).
3. Accelerator **GPU T4 x2**. Run **cells 1, 2, 3 only** (setup, data split, transforms/datasets).
   ⚠ Do **not** run cell 4: it retrains for about 7 hours.
4. Add a new cell, paste all of `kaggle/calibrate_and_export.py`, and run it. It prints:
   - **[B]** calibrated temperature and the calibration error before/after
   - **[C]** best ensemble weight on validation (kept only if ≥ 0.3 points better than 0.65)
   - **[D]** best authenticity threshold on validation (kept only if ≥ 0.3 points better than 0.50)
   - **[E]** the real-world **test report**: per model + ensemble, per-source accuracy, AUC
   - **[F]** the **preprocessing study** (table below)
5. Output tab → download `face_forensics_v2/forensics_config.json` (plus `preprocessing_study.csv` and `confusion_matrix.png` for your report).

## Step 7: Install the calibrated config

Copy the downloaded `forensics_config.json` over `models/forensics_config.json` and restart `python run.py`.
The tag turns green: **CALIBRATED T=x.xxx**. Commit this file, since it's small and part of the model.

## Step 8: Commit and push

```bash
git add -A
git status            # make sure no .pth file is listed
git commit -m "Calibrated face-forensics config"   # if you applied the patch in step 1, the code commit already exists
git push -u origin integrate-face-forensics
```
Then open a pull request into `main` on GitHub.

---

## Reading the preprocessing study (Step 6, [F])

Each row re-runs the ensemble on the same test images with one preprocessing change:

| Variant | What it tells you |
|---|---|
| baseline (= app, eval_tf) | reference: what the app does |
| resize BILINEAR / NEAREST | sensitivity to the interpolation method (expect a small drop; justifies BICUBIC) |
| JPEG q=85 / q=60 | robustness to social-media / WhatsApp re-compression (training used q62–100, so expect small drops) |
| low-res 128 / 64 px | how small a face can be before results degrade (calibrates the app's low-resolution warning) |
| tight framing 80% / 60% | face too zoomed-in |
| loose framing +15% / +35% | face too small in frame; checks the app's 35% face margin |
| aspect squash 4:3 / 16:9 | what happens if you resize a non-square photo without cropping (why the app square-crops) |
| ELA map as input | proof that feeding ELA to these models is wrong |

Paste this table into your report's "Image processing" section: it's measured evidence for each preprocessing choice. If a framing variant does clearly *better* than baseline, tell me and I'll adjust `face_pad` in `PreprocessConfig`.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| IMG-MODEL shows **OFFLINE** | the `.pth` names or folder are wrong; check `models/` or set `FORGESCAN_MODELS_DIR` |
| Log: `Failed to load detector … No module named 'timm'` | `pip install -r requirements.txt` |
| Log: `Haar cascade not found` | you have OpenCV 5: `pip install "opencv-python-headless<5"` |
| `Error(s) in loading state_dict` | a checkpoint doesn't match its `timm_id` in `forensics_config.json` |
| Slow on CPU | `FORGESCAN_TTA=0`, or run on GPU |
| Every non-face photo gets a warning | expected: the models were trained on faces only |
| Kaggle cell dies with out-of-memory | lower `EVAL_WORKERS = 0` and `EVAL_BATCH = 32` at the top of the script |

## If you retrain later

The original run ran out of RAM during EfficientNet. That's typically caused by DataLoader workers each holding copies of the large Python path lists, plus `nn.DataParallel`. Use `num_workers=2`, store paths as a NumPy string array, and train one architecture per notebook version. Also put the calibration code from `kaggle/calibrate_and_export.py` in the same run, so `forensics_config.json` is always exported.
