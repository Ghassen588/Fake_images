# models/

Weights are git-ignored (too large for GitHub). Put these files here:

| File | From | Size |
|---|---|---|
| `convnext_small_3class.pth` | Kaggle notebook output `face_forensics_v2/` | ~198 MB |
| `efficientnet_b2_3class.pth` | Kaggle notebook output `face_forensics_v2/` | ~31 MB |
| `forensics_config.json` | tracked in git; replace with the calibrated one from `kaggle/calibrate_and_export.py` | 1 KB |

With both `.pth` files present, the app picks the ensemble automatically (`FORGESCAN_IMAGE_DETECTOR=auto`).
If only one is present, it runs that model alone.
