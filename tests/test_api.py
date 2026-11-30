import io
import os

import pytest
from fastapi.testclient import TestClient
from PIL import Image


def _png(color=(30, 120, 200), size=(320, 200), fmt="PNG", **save_kw) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, fmt, **save_kw)
    return buf.getvalue()


def _client(monkeypatch, demo: bool, models_dir=None, role: str | None = "admin") -> TestClient:
    """Fresh app with fresh settings + registry for each mode.

    models_dir defaults to an empty folder so these tests behave the same
    whether or not real weights are present in models/.
    """
    import importlib
    import tempfile

    monkeypatch.setenv("FORGESCAN_DEMO", "1" if demo else "0")
    monkeypatch.setenv("FORGESCAN_DATA_DIR", tempfile.mkdtemp(prefix="fs_data_"))
    monkeypatch.delenv("FORGESCAN_DATA_KEY", raising=False)
    monkeypatch.setenv("FORGESCAN_MODELS_DIR", str(models_dir or tempfile.mkdtemp(prefix="fs_models_")))
    import app.core.config as config
    importlib.reload(config)
    import app.detectors.registry as registry
    importlib.reload(registry)
    import app.services.forensics as forensics
    importlib.reload(forensics)
    import app.detectors.face_forensics as face_forensics
    importlib.reload(face_forensics)
    import app.services.analysis as analysis
    importlib.reload(analysis)
    import app.api.routes as routes
    importlib.reload(routes)
    import app.main as main
    importlib.reload(main)
    client = TestClient(main.app)
    if role:
        sign_in(client, "tester", role)
    return client


PASSWORD = "correct horse battery"


def sign_in(client: TestClient, username: str, role: str) -> None:
    from app.core import db
    from app.services import accounts
    db.init()
    accounts.create_user(username, PASSWORD, role, "test")
    assert client.post("/api/auth/login", json={"username": username, "password": PASSWORD}).status_code == 200


@pytest.fixture
def client(monkeypatch):
    with _client(monkeypatch, demo=False) as c:
        yield c


@pytest.fixture
def demo_client(monkeypatch):
    with _client(monkeypatch, demo=True) as c:
        yield c


def test_index_and_static(client):
    assert "FORGESCAN" in client.get("/").text
    assert client.get("/static/js/app.js").status_code == 200
    assert client.get("/static/css/style.css").status_code == 200


def test_health_reports_offline_models(client):
    h = client.get("/api/health").json()
    assert h["status"] == "online"
    assert h["demo_mode"] is False
    assert h["detectors"]["passport"]["loaded"] is False
    assert h["detectors"]["image"]["loaded"] is False


def test_passport_offline_still_runs_forensics(client):
    r = client.post("/api/analyze/passport", files={"file": ("p.png", _png(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["country"] is None
    assert body["file"]["width"] == 320 and len(body["file"]["sha256"]) == 64
    assert body["forensics"]["ela"]["heatmap"].startswith("data:image/jpeg;base64,")


def test_image_offline(client):
    r = client.post("/api/analyze/image", files={"file": ("x.jpg", _png(fmt="JPEG"), "image/jpeg")})
    assert r.status_code == 200
    assert r.json()["authenticity"] is None


def test_rejects_non_image(client):
    r = client.post("/api/analyze/image", files={"file": ("evil.png", b"not an image", "image/png")})
    assert r.status_code == 422


def test_rejects_unsupported_format(client):
    buf = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buf, "GIF")
    r = client.post("/api/analyze/image", files={"file": ("a.gif", buf.getvalue(), "image/gif")})
    assert r.status_code == 422


def test_software_signature_flag(client):
    img = Image.new("RGB", (64, 64), (10, 10, 10))
    exif = img.getexif()
    exif[0x0131] = "Adobe Photoshop 25.0"  # Software tag
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif)
    body = client.post("/api/analyze/image", files={"file": ("e.jpg", buf.getvalue(), "image/jpeg")}).json()
    assert "photoshop" in body["forensics"]["metadata"]["software_signatures"]


def test_demo_mode_returns_simulated_results(demo_client):
    p = demo_client.post("/api/analyze/passport", files={"file": ("p.png", _png(), "image/png")}).json()
    assert p["model"]["simulated"] is True
    assert p["country"]["name"] and p["country"]["flag"]

    i = demo_client.post("/api/analyze/image", files={"file": ("i.png", _png(), "image/png")}).json()
    assert i["authenticity"]["verdict"] in {"AUTHENTIC", "MANIPULATED", "AI_GENERATED"}
    assert abs(sum(i["authenticity"]["scores"].values()) - 1) < 0.01


@pytest.mark.parametrize("code,name", [("TUN", "Tunisia"), ("D", "Germany"), ("FRA", "France"), ("tn", "Tunisia")])
def test_country_resolution(code, name):
    from app.services.countries import resolve_country
    assert name in resolve_country(code)["name"]


def test_unknown_country_code():
    from app.services.countries import resolve_country
    assert resolve_country("ZZZ")["known"] is False
