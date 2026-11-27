# =============================================================================
#  FORGESCAN · Kaggle cell — calibrate, evaluate, study preprocessing, export
# =============================================================================
#  WHERE TO RUN: in a copy of notebook44e53f2014 on Kaggle (GPU T4 x2).
#
#  1. "Add Input" → "Your Work" → notebook44e53f2014 (its OUTPUT holds the two
#     .pth files), or upload the two .pth files as a private Dataset.
#  2. Run cells 1, 2, 3 of the notebook (config, data split, transforms/datasets).
#     DO NOT run cell 4 (training). It takes ~7 h and crashed with an
#     out-of-memory error last time.
#  3. Paste this whole file into a new cell and run it (~20–30 min).
#  4. Download  /kaggle/working/face_forensics_v2/forensics_config.json
#     (+ preprocessing_study.csv, confusion_matrix.png) and copy
#     forensics_config.json into the app's  models/  folder.
#
#  What it does
#   A. Ensemble logits (with flip TTA, exactly like the notebook) on VAL and TEST
#   B. Temperature scaling on VAL                    → calibrated percentages
#   C. Ensemble weight search on VAL (0.65 default)  → kept only if clearly better
#   D. Authenticity threshold search on VAL (0.50)   → kept only if clearly better
#   E. Full report on the 100% real-world TEST set (per model + ensemble)
#   F. Preprocessing study on TEST: how accuracy reacts to resize method, JPEG,
#      low resolution, framing (tight/loose), aspect squashing and ELA input.
#      This is the evidence behind the app's preprocessing choices.
#   G. Writes forensics_config.json in the format the app expects
# =============================================================================
import io
import json
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image, ImageChops, ImageEnhance
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader
from torchvision import transforms

# ---- settings ---------------------------------------------------------------
STUDY_SAMPLES = globals().get("STUDY_SAMPLES", 1800)  # test images used per preprocessing variant
EVAL_WORKERS = globals().get("EVAL_WORKERS", 2)       # low on purpose: the last run died of RAM
EVAL_BATCH = globals().get("EVAL_BATCH", 64)
MIN_GAIN_PP = 0.3                                     # tuned values must beat defaults by >= 0.3 points on VAL
CKPT_NAMES = {spec["name"]: f"{spec['name']}_3class.pth" for spec in CFG["models"]}


def find_ckpt_dir():
    if globals().get("CKPT_DIR"):
        return Path(CKPT_DIR)
    for root in (Path("/kaggle/input"), Path("/kaggle/working")):
        hits = sorted(root.rglob(CKPT_NAMES["convnext_small"])) if root.exists() else []
        if hits:
            return hits[0].parent
    raise FileNotFoundError("convnext_small_3class.pth not found. Add the previous notebook output as input.")


CKPT_DIR_FOUND = find_ckpt_dir()
print("Checkpoints:", CKPT_DIR_FOUND)
for n, f in CKPT_NAMES.items():
    print(f"  {n:<16} {'OK' if (CKPT_DIR_FOUND / f).exists() else 'MISSING'}")


# ---- helpers ----------------------------------------------------------------
def load_net(timm_id, path):
    net = timm.create_model(timm_id, pretrained=False, num_classes=3)
    state = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    return net.to(DEVICE).eval()


def make_loader(records, tf):
    return DataLoader(FaceForensicsDataset(records, tf, is_train=False), batch_size=EVAL_BATCH,
                      shuffle=False, num_workers=EVAL_WORKERS, pin_memory=torch.cuda.is_available())


@torch.inference_mode()
def tta_logits(net, loader):
    out, ys, srcs = [], [], []
    for x, y, s in loader:
        x = x.to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
            lg = 0.5 * (net(x) + net(torch.flip(x, dims=[-1])))
        out.append(lg.float().cpu()); ys.append(y); srcs.extend(s)
    return torch.cat(out), torch.cat(ys), srcs


def macro_acc(pred, y):
    return float(np.mean([(pred[y == c] == c).mean() for c in range(3) if (y == c).any()])) * 100


def binary_metrics(probs, y, thr):
    is_real = y == 0
    pred_real = probs[:, 0] >= thr
    bal = 0.5 * (pred_real[is_real].mean() + (~pred_real[~is_real]).mean()) * 100
    auc = roc_auc_score((~is_real).astype(int), 1 - probs[:, 0])
    return bal, auc


def fit_temperature(logits, labels):
    # Logits come from inference_mode → clone into normal tensors, otherwise autograd fails.
    # (The original notebook's calibrate_temperature() has this same latent bug.)
    logits, labels = logits.detach().clone().float(), labels.detach().clone()
    log_t = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp().clamp(0.3, 5.0), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(0.3, 5.0))


def ece(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return total * 100


# ---- A. logits on VAL / TEST -------------------------------------------------
t0 = time.time()
val_loader_e, test_loader_e = make_loader(val_recs, eval_tf), make_loader(test_recs, eval_tf)
member_specs = [s for s in CFG["models"] if (CKPT_DIR_FOUND / CKPT_NAMES[s["name"]]).exists()]
V, T = {}, {}
for spec in member_specs:
    net = load_net(spec["timm_id"], CKPT_DIR_FOUND / CKPT_NAMES[spec["name"]])
    V[spec["name"]], val_y, _ = tta_logits(net, val_loader_e)
    T[spec["name"]], test_y, test_src = tta_logits(net, test_loader_e)
    del net; torch.cuda.empty_cache()
    print(f"[A] {spec['name']} logits done ({time.time() - t0:.0f}s)")
val_np, test_np = val_y.numpy(), test_y.numpy()
names = [s["name"] for s in member_specs]


def ensemble(store, w_first):
    if len(names) == 1:
        return store[names[0]]
    return w_first * store[names[0]] + (1 - w_first) * store[names[1]]


# ---- B/C. weight search + temperature ---------------------------------------
default_w = member_specs[0]["weight"] / sum(s["weight"] for s in member_specs)
grid = np.round(np.arange(0, 1.0001, 0.05), 2) if len(names) == 2 else [1.0]
w_scores = {w: macro_acc(ensemble(V, w).argmax(1).numpy(), val_np) for w in grid}
best_w = max(w_scores, key=w_scores.get)
chosen_w = best_w if w_scores[best_w] - w_scores.get(round(default_w, 2), 0) >= MIN_GAIN_PP else default_w
print(f"[C] VAL macro acc @ default w={default_w:.2f}: {w_scores.get(round(default_w, 2), float('nan')):.2f}%  | best w={best_w:.2f}: {w_scores[best_w]:.2f}%  → using w={chosen_w:.2f}")

ens_val, ens_test = ensemble(V, chosen_w), ensemble(T, chosen_w)
TEMPERATURE = fit_temperature(ens_val, val_y)
p_val_raw = F.softmax(ens_val, -1).numpy()
p_val = F.softmax(ens_val / TEMPERATURE, -1).numpy()
print(f"[B] temperature = {TEMPERATURE:.4f} | VAL ECE {ece(p_val_raw, val_np):.2f}% → {ece(p_val, val_np):.2f}%")

# ---- D. threshold search -----------------------------------------------------
thr_grid = np.round(np.arange(0.30, 0.701, 0.01), 2)
thr_scores = {t: binary_metrics(p_val, val_np, t)[0] for t in thr_grid}
best_thr = max(thr_scores, key=thr_scores.get)
chosen_thr = float(best_thr) if thr_scores[best_thr] - thr_scores[0.5] >= MIN_GAIN_PP else 0.5
print(f"[D] VAL balanced binary acc @0.50: {thr_scores[0.5]:.2f}% | best @{best_thr:.2f}: {thr_scores[best_thr]:.2f}% → using {chosen_thr:.2f}")

# ---- E. TEST report ----------------------------------------------------------
p_test = F.softmax(ens_test / TEMPERATURE, -1).numpy()
pred_test = p_test.argmax(1)
print("\n=== TEST (100% real-world) — 3-class report, ensemble ===")
print(classification_report(test_np, pred_test, target_names=CFG["class_names"], digits=4))
rows = []
for n in names:
    pm = F.softmax(T[n] / TEMPERATURE, -1).numpy()
    rows.append((n, macro_acc(pm.argmax(1), test_np), *binary_metrics(pm, test_np, chosen_thr)))
rows.append(("ENSEMBLE", macro_acc(pred_test, test_np), *binary_metrics(p_test, test_np, chosen_thr)))
summary = pd.DataFrame(rows, columns=["model", "macro_acc_3cls", "binary_bal_acc", "binary_auc"]).round(4)
print(summary.to_string(index=False))

print("\nPer-source accuracy (ensemble):")
per_source = {}
for s in sorted(set(test_src)):
    idx = np.array([i for i, x in enumerate(test_src) if x == s])
    per_source[s] = round(float((pred_test[idx] == test_np[idx]).mean() * 100), 2)
    print(f"  {s:<16} n={len(idx):>5}  {per_source[s]:6.2f}%")

cm = confusion_matrix(test_np, pred_test)
fig, ax = plt.subplots(figsize=(6, 5))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(3)); ax.set_yticks(range(3))
ax.set_xticklabels(CFG["class_names"], rotation=20); ax.set_yticklabels(CFG["class_names"])
for i in range(3):
    for j in range(3):
        ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Ensemble — real-world test")
plt.tight_layout(); plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=150); plt.close(fig)

# ---- F. preprocessing study --------------------------------------------------
def _jpeg(q):
    def op(img):
        buf = io.BytesIO(); img.save(buf, "JPEG", quality=q); buf.seek(0)
        return Image.open(buf).convert("RGB")
    return op


def _lowres(side):
    return lambda img: img.resize((side, side), Image.BICUBIC)


def _center_zoom(frac):  # tighter framing: keep the central `frac` of the image
    def op(img):
        w, h = img.size; cw, ch = int(w * frac), int(h * frac)
        l, t = (w - cw) // 2, (h - ch) // 2
        return img.crop((l, t, l + cw, t + ch))
    return op


def _loose(pad):  # looser framing: add `pad` of reflected border per side (face looks smaller)
    def op(img):
        a = np.asarray(img); p = int(a.shape[0] * pad)
        return Image.fromarray(np.pad(a, ((p, p), (p, p), (0, 0)), mode="reflect"))
    return op


def _squash(ratio):  # simulate a non-square photo resized without cropping (aspect distortion)
    return lambda img: img.resize((img.width, int(img.height / ratio)), Image.BICUBIC)


def _ela(q=90):
    def op(img):
        buf = io.BytesIO(); img.save(buf, "JPEG", quality=q); buf.seek(0)
        diff = ImageChops.difference(img, Image.open(buf).convert("RGB"))
        mx = max(e[1] for e in diff.getextrema()) or 1
        return ImageEnhance.Brightness(diff).enhance(255.0 / mx)
    return op


norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
resize_bicubic = transforms.Resize((CFG["img_size"], CFG["img_size"]), interpolation=transforms.InterpolationMode.BICUBIC)


def tf_with(op=None, interp=transforms.InterpolationMode.BICUBIC):
    steps = [transforms.Lambda(op)] if op else []
    steps += [transforms.Resize((CFG["img_size"], CFG["img_size"]), interpolation=interp), transforms.ToTensor(), norm]
    return transforms.Compose(steps)


VARIANTS = {
    "baseline (= app, eval_tf)":      tf_with(),
    "resize BILINEAR":                tf_with(interp=transforms.InterpolationMode.BILINEAR),
    "resize NEAREST":                 tf_with(interp=transforms.InterpolationMode.NEAREST),
    "JPEG q=85 (social media)":       tf_with(_jpeg(85)),
    "JPEG q=60 (WhatsApp-like)":      tf_with(_jpeg(60)),
    "low-res 128px":                  tf_with(_lowres(128)),
    "low-res 64px":                   tf_with(_lowres(64)),
    "tight framing (centre 80%)":     tf_with(_center_zoom(0.80)),
    "tight framing (centre 60%)":     tf_with(_center_zoom(0.60)),
    "loose framing (+15% border)":    tf_with(_loose(0.15)),
    "loose framing (+35% border)":    tf_with(_loose(0.35)),
    "aspect squash 4:3":              tf_with(_squash(4 / 3)),
    "aspect squash 16:9":             tf_with(_squash(16 / 9)),
    "ELA map as input (don't!)":      tf_with(_ela()),
}

rng_study = np.random.default_rng(SEED)
study_idx = rng_study.choice(len(test_recs), size=min(STUDY_SAMPLES, len(test_recs)), replace=False)
study_recs = [test_recs[i] for i in sorted(study_idx)]
nets = [(s["name"], load_net(s["timm_id"], CKPT_DIR_FOUND / CKPT_NAMES[s["name"]])) for s in member_specs]
study_rows = []
for vname, tf in VARIANTS.items():
    loader = make_loader(study_recs, tf)
    store = {}
    for n, net in nets:
        store[n], ys, _ = tta_logits(net, loader)
    probs = F.softmax(ensemble(store, chosen_w) / TEMPERATURE, -1).numpy()
    y = ys.numpy()
    bal, auc = binary_metrics(probs, y, chosen_thr)
    study_rows.append({"variant": vname, "macro_acc_3cls": macro_acc(probs.argmax(1), y),
                       "binary_bal_acc": bal, "binary_auc": auc,
                       "mean_p_real_on_real": float(probs[y == 0, 0].mean())})
    print(f"[F] {vname:<30} macro {study_rows[-1]['macro_acc_3cls']:6.2f}% | bin {bal:6.2f}% | AUC {auc:.4f}")
del nets; torch.cuda.empty_cache()

study = pd.DataFrame(study_rows)
base = study.iloc[0]
study["Δ_macro_vs_baseline"] = study["macro_acc_3cls"] - base["macro_acc_3cls"]
study = study.round(4)
study.to_csv(OUT_DIR / "preprocessing_study.csv", index=False)
print("\n=== PREPROCESSING STUDY (test subset, n=%d) ===" % len(study_recs))
print(study.to_string(index=False))

# ---- G. export ----------------------------------------------------------------
export = {
    "class_names": CFG["class_names"],
    "class_to_idx": CFG["class_to_idx"],
    "idx_to_class": CFG["idx_to_class"],
    "img_size": CFG["img_size"],
    "mean": IMAGENET_MEAN,
    "std": IMAGENET_STD,
    "temperature": round(TEMPERATURE, 6),
    "calibrated": True,
    "authenticity_threshold": chosen_thr,
    "models": [
        {"name": s["name"], "timm_id": s["timm_id"], "checkpoint": CKPT_NAMES[s["name"]],
         "weight": round(chosen_w if i == 0 else 1 - chosen_w, 4) if len(member_specs) == 2 else 1.0}
        for i, s in enumerate(member_specs)
    ],
    "metrics": {
        "test_summary": summary.to_dict(orient="records"),
        "test_per_source_acc": per_source,
        "val_weight_search": {str(k): round(v, 3) for k, v in w_scores.items()},
        "val_threshold_search_best": {"threshold": float(best_thr), "balanced_acc": round(thr_scores[best_thr], 3)},
        "preprocessing_study": study.to_dict(orient="records"),
    },
}
with open(OUT_DIR / "forensics_config.json", "w", encoding="utf-8") as f:
    json.dump(export, f, indent=2)
print(f"\nSaved → {OUT_DIR / 'forensics_config.json'}  (total {time.time() - t0:.0f}s)")
print("Download it and copy it to the app's models/ folder.")
