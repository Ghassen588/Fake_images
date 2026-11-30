"""
Tests for the Kaggle face-forensics integration.

They build the two real architectures (ConvNeXt-Small, EfficientNet-B2) with
RANDOM weights and save them in the exact format the notebook produced, so the
whole pipeline is exercised without needing the real 230 MB of checkpoints.
"""
import io
import json
import shutil

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")
transforms = pytest.importorskip("torchvision.transforms")

from app.services.preprocessing import FacePreprocessor, PreprocessConfig, to_rgb  # noqa: E402

SPECS = [
    ("convnext_small", "convnext_small.fb_in22k_ft_in1k_384"),
    ("efficientnet_b2", "tf_efficientnet_b2.ns_jft_in1k"),
]


# ── fixtures ────────────────────────────────────────────────────────────
@pytest.fixture(scope="session")
def fake_models(tmp_path_factory):
    """models/ folder with randomly initialised checkpoints in the notebook's format."""
    d = tmp_path_factory.mktemp("models")
    torch.manual_seed(0)
    for name, tid in SPECS:
        net = timm.create_model(tid, pretrained=False, num_classes=3, drop_rate=0.25)
        torch.save(net.state_dict(), d / f"{name}_3class.pth")  # same as notebook: EMA state_dict
    return d


@pytest.fixture(scope="session")
def detector(fake_models):
    from app.detectors.face_forensics import FaceForensicsImageDetector

    det = FaceForensicsImageDetector(models_dir=fake_models)
    det.load()
    assert det.loaded
    return det


def _noise(w, h, seed=0, mode="RGB"):
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr).convert(mode)


# ── preprocessing ───────────────────────────────────────────────────────
def test_square_input_without_face_is_used_as_is():
    prep = FacePreprocessor()(_noise(300, 300))
    assert prep.strategy == "as_is" and prep.crop.size == (300, 300)


def test_near_square_within_training_ratio_is_not_cropped():
    prep = FacePreprocessor()(_noise(320, 300))  # ratio 1.067 within 0.92-1.08
    assert prep.strategy == "as_is"


@pytest.mark.parametrize("size", [(900, 600), (600, 1000), (4000, 300)])
def test_non_square_becomes_square_inside_bounds(size):
    prep = FacePreprocessor()(_noise(*size))
    x1, y1, x2, y2 = prep.crop_box
    assert prep.strategy == "center_square"
    assert x2 - x1 == y2 - y1 == min(size)
    assert 0 <= x1 and 0 <= y1 and x2 <= size[0] and y2 <= size[1]


def test_tall_image_crop_is_biased_upwards():
    prep = FacePreprocessor()(_noise(600, 1000))
    _, y1, _, _ = prep.crop_box
    assert y1 < (1000 - 600) / 2  # above centre, where faces usually are


def test_square_window_shifts_instead_of_truncating():
    box = FacePreprocessor._square_window(cx=10, cy=10, side=200, w=500, h=400)
    assert box == (0, 0, 200, 200)
    box = FacePreprocessor._square_window(cx=495, cy=395, side=200, w=500, h=400)
    assert box == (300, 200, 500, 400)


def test_transparent_png_goes_on_white():
    img = Image.new("RGBA", (64, 64), (255, 0, 0, 0))  # fully transparent red
    assert to_rgb(img).getpixel((5, 5)) == (255, 255, 255)


def test_low_resolution_warning():
    prep = FacePreprocessor()(_noise(64, 64))
    assert any("Low-resolution" in w for w in prep.warnings)


def test_face_crop_on_real_portrait():
    data = pytest.importorskip("skimage.data")
    portrait = Image.fromarray(data.astronaut())
    canvas = Image.new("RGB", (1600, 900), (90, 110, 130))
    canvas.paste(portrait.resize((400, 400)), (900, 300))  # small face in a wide shot

    prep = FacePreprocessor()(canvas)
    assert prep.face_detected and prep.strategy == "face_crop"
    fx1, fy1, fx2, fy2 = prep.face_box
    x1, y1, x2, y2 = prep.crop_box
    assert x1 <= fx1 and y1 <= fy1 and x2 >= fx2 and y2 >= fy2  # face inside crop
    assert x2 - x1 == y2 - y1                                   # square
    assert 1.5 < (x2 - x1) / (fx2 - fx1) < 1.9                  # ~1.7x face (35% pad each side)


def test_face_crop_can_be_disabled():
    prep = FacePreprocessor(PreprocessConfig(face_crop=False))(_noise(300, 300))
    assert prep.strategy == "as_is" and not prep.warnings


# ── parity with the notebook ────────────────────────────────────────────
def test_tensor_matches_notebook_eval_tf_exactly(detector):
    """For an already-framed square image the app must produce the SAME tensor as eval_tf."""
    eval_tf = transforms.Compose([
        transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    img = _noise(600, 600, seed=3)
    _, x = detector.prepare(img)
    expected = eval_tf(img.convert("RGB")).unsqueeze(0)
    assert torch.equal(x, expected)


# ── detector ────────────────────────────────────────────────────────────
def test_prediction_structure(detector):
    res = detector.predict(_noise(400, 400, seed=1))
    assert set(res.scores) == {"AUTHENTIC", "AI_GENERATED", "MANIPULATED"}
    assert abs(sum(res.scores.values()) - 1) < 1e-3
    assert set(res.extra["per_model"]) == {"convnext_small", "efficientnet_b2"}
    assert res.extra["model_input"].startswith("data:image/jpeg;base64,")
    assert 0 <= res.confidence <= 1


def test_verdict_rule_matches_notebook(detector):
    res = detector.predict(_noise(400, 400, seed=2))
    s, thr = res.scores, res.extra["threshold"]
    if s["AUTHENTIC"] >= thr:
        assert res.verdict.value == "AUTHENTIC"
    else:
        expected = "AI_GENERATED" if s["AI_GENERATED"] >= s["MANIPULATED"] else "MANIPULATED"
        assert res.verdict.value == expected
        assert abs(res.confidence - (1 - s["AUTHENTIC"])) < 1e-3


def test_flip_tta_makes_prediction_mirror_invariant(detector):
    img = _noise(256, 256, seed=4)
    a = detector.predict(img).scores
    b = detector.predict(img.transpose(Image.FLIP_LEFT_RIGHT)).scores
    for k in a:
        assert abs(a[k] - b[k]) < 1e-3


def test_temperature_from_config_is_applied(fake_models, tmp_path):
    from app.detectors.face_forensics import DEFAULT_CONFIG, FaceForensicsImageDetector

    for f in fake_models.iterdir():
        shutil.copy(f, tmp_path / f.name)  # copy, not symlink: symlinks need admin rights on Windows
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    cfg["temperature"] = 3.0
    (tmp_path / "forensics_config.json").write_text(json.dumps(cfg))

    det = FaceForensicsImageDetector(models_dir=tmp_path)
    det.load()
    res = det.predict(_noise(300, 300, seed=5))
    assert res.extra["temperature"] == 3.0


def test_single_checkpoint_still_works(fake_models, tmp_path):
    from app.detectors.face_forensics import FaceForensicsImageDetector

    shutil.copy(fake_models / "efficientnet_b2_3class.pth", tmp_path)
    det = FaceForensicsImageDetector(models_dir=tmp_path)
    det.load()
    assert det.loaded and [n for n, _, _ in det.models] == ["efficientnet_b2"]
    assert det.models[0][2] == pytest.approx(1.0)  # weight renormalised


def test_dataparallel_prefix_is_stripped(fake_models, tmp_path):
    from app.detectors.face_forensics import FaceForensicsImageDetector

    state = torch.load(fake_models / "efficientnet_b2_3class.pth", weights_only=True)
    torch.save({f"module.{k}": v for k, v in state.items()}, tmp_path / "efficientnet_b2_3class.pth")
    det = FaceForensicsImageDetector(models_dir=tmp_path)
    det.load()
    assert det.loaded


# ── API end to end (auto-selection) ─────────────────────────────────────
def test_api_auto_selects_ensemble(monkeypatch, fake_models):
    from tests.test_api import _client

    with _client(monkeypatch, demo=False, models_dir=fake_models) as client:
        health = client.get("/api/health").json()
        assert health["detectors"]["image"]["loaded"] is True
        assert health["detectors"]["image"]["name"].startswith("ensemble:")

        buf = io.BytesIO()
        _noise(500, 400).save(buf, "JPEG")
        body = client.post("/api/analyze/image", files={"file": ("x.jpg", buf.getvalue(), "image/jpeg")}).json()
        assert body["authenticity"]["verdict"] in {"AUTHENTIC", "AI_GENERATED", "MANIPULATED"}
        assert body["authenticity"]["extra"]["preprocessing"]["strategy"] == "center_square"


def test_edit_map_covers_the_model_crop(fake_models):
    import numpy as np
    from PIL import Image
    from app.detectors.face_forensics import FaceForensicsImageDetector

    det = FaceForensicsImageDetector(models_dir=fake_models)
    det.load()
    det.cfg["authenticity_threshold"] = 1.1          # force a suspicious verdict
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 400, 3), np.uint8))
    out = det.predict(img)
    heat = out.extra["edit_map"]
    assert heat["box"] == out.extra["preprocessing"]["crop_box"] and heat["image_size"] == [400, 300]
    assert len(heat["grid"]) == 8 and max(max(r) for r in heat["grid"]) == 100 and min(min(r) for r in heat["grid"]) >= 0
    det.cfg["authenticity_threshold"] = 0.0
    assert det.predict(img).extra["edit_map"] is None
