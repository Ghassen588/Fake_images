"""Passport preprocessing: geometry, cascade control and multi-reading fusion.
The MRZ models are replaced by fake readers, so no weights are needed."""
import numpy as np
import pytest
from PIL import Image

cv2 = pytest.importorskip("cv2")

from app.services.mrz_reader import MRZResult, fuse_td3, parse_td3, td3_structure_score  # noqa: E402
from app.services.passport_preprocessing import (  # noqa: E402
    PassportPreprocessConfig,
    PassportPreprocessor,
    map_quads,
)

L1 = "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<"
L2 = "L898902C36UTO7408122F1204159ZE184226B<<<<<10"


def _cand(l1, l2, score=20.0):
    return {"score": score, "line1": l1, "line2": l2, "line_conf": 0.9, "structure": td3_structure_score(l1, l2)}


class ScriptedReader:
    """Returns a scripted MRZResult per call, records what it was given."""

    def __init__(self, results):
        self.results, self.seen = list(results), []

    def read(self, rgb, **_):
        self.seen.append(rgb.shape)
        return self.results.pop(0) if self.results else MRZResult(found=False)


def _found(l2=L2, quads=None):
    f = parse_td3(L1, l2)
    return MRZResult(found=True, fields=f, lines=f["mrz"], line_confidence=0.9, detector_confidence=0.9,
                     quads=quads or [[[100, 600], [900, 600], [900, 640], [100, 640]]] * 2,
                     score=f["valid_score"] * 10 + 18, candidates=[_cand(L1, l2)])


# ── normalisation / geometry ──────────────────────────────────────────────
@pytest.mark.parametrize("size, expected_long", [((400, 300), 1000), ((5000, 3000), 2560), ((1600, 1200), 1600)])
def test_normalize_clamps_resolution(size, expected_long):
    rgb, H = PassportPreprocessor().normalize(Image.new("RGB", size, (200, 200, 200)))
    assert max(rgb.shape[:2]) == expected_long
    assert H[0, 0] == pytest.approx(expected_long / max(size))


def test_normalize_puts_transparency_on_white():
    img = Image.new("RGBA", (1200, 800), (255, 0, 0, 0))
    rgb, _ = PassportPreprocessor().normalize(img)
    assert tuple(rgb[10, 10]) == (255, 255, 255)


@pytest.mark.parametrize("clockwise", [True, False])
def test_rotation_homography_matches_pixels(clockwise):
    rgb = np.zeros((300, 500, 3), np.uint8)
    rgb[40, 70] = 255                                     # (x=70, y=40)
    rot, R = PassportPreprocessor.rotate(rgb, clockwise)
    (x, y), = map_quads([[[70, 40]] * 4], R)[0][:1]
    assert rot[int(round(y)), int(round(x))].max() == 255


def test_map_quads_round_trip():
    H = np.array([[0.9, 0.1, 30], [-0.05, 1.1, 12], [1e-4, 2e-4, 1]])
    q = [[[10, 20], [400, 25], [402, 60], [12, 58]]]
    back = map_quads(map_quads(q, H), np.linalg.inv(H))
    assert np.allclose(back, q, atol=0.2)


def test_document_is_found_and_rectified():
    canvas = np.full((900, 1300, 3), 70, np.uint8)
    page = np.array([[250, 180], [1080, 120], [1120, 720], [210, 760]], np.int32)
    cv2.fillPoly(canvas, [page], (225, 230, 220))
    p = PassportPreprocessor()
    corners = p.find_document(canvas)
    assert corners is not None
    assert np.abs(corners - page).max() < 12
    warped, M = p.rectify(canvas, corners)
    m = int(round(0.06 * max(warped.shape[:2]) / 1.12))
    assert warped[m + 20:-m - 20, m + 20:-m - 20].mean() > 200   # page fills the inside, desk cropped away


def test_illumination_flattens_a_shadow():
    h, w = 800, 1200
    img = np.full((h, w, 3), 220, np.float32)
    img[600:640, 100:1100] = 20                           # "MRZ" ink
    img *= np.linspace(1.0, 0.3, w)[None, :, None]        # strong side shadow
    img = img.astype(np.uint8)
    out = PassportPreprocessor().illumination(img)
    paper_l, paper_r = out[100:300, 50:200].mean(), out[100:300, 1000:1150].mean()
    assert abs(paper_l - paper_r) < 25                    # was 220 vs 66 before
    assert out[610:630, 900:1000].mean() < paper_r - 80   # ink still dark on the shadowed side


# ── cascade control ───────────────────────────────────────────────────────
def test_cascade_stops_at_first_valid_reading():
    reader = ScriptedReader([_found()])
    out = PassportPreprocessor().run(Image.new("RGB", (1500, 1000), (200, 200, 200)), reader)
    assert out.result.fields["valid"] and out.variant == "original"
    assert len(reader.seen) == 1 and len(out.attempts) == 1


def test_cascade_escalates_until_valid():
    bad = L2.replace("7408122", "7408123")                # misread birth date
    reader = ScriptedReader([_found(bad), _found(L2)])
    out = PassportPreprocessor().run(Image.new("RGB", (1500, 1000), (200, 200, 200)), reader)
    assert [a.variant for a in out.attempts] == ["original", "illumination"]
    assert out.variant == "illumination" and out.result.fields["valid"]


def test_rotations_only_tried_when_nothing_found():
    reader = ScriptedReader([])                           # never finds anything
    out = PassportPreprocessor().run(Image.new("RGB", (1500, 1000), (200, 200, 200)), reader)
    assert [a.variant for a in out.attempts][-2:] == ["rotate90", "rotate270"]
    assert not out.result.found and any("No MRZ" in w for w in out.warnings)

    bad = L2.replace("7408122", "7408123")
    reader = ScriptedReader([_found(bad)] * 6)            # found but never valid
    out = PassportPreprocessor().run(Image.new("RGB", (1500, 1000), (200, 200, 200)), reader)
    assert not any(a.variant.startswith("rotate") for a in out.attempts)


def test_quads_are_mapped_back_to_upload_coordinates():
    # 500×400 upload is upscaled ×2 to 1000×800; the reader answers in working coordinates
    reader = ScriptedReader([_found(quads=[[[100, 600], [900, 600], [900, 640], [100, 640]]] * 2)])
    out = PassportPreprocessor().run(Image.new("RGB", (500, 400), (200, 200, 200)), reader)
    assert out.working_size == (1000, 800)
    assert np.allclose(out.result.quads[0], [[50, 300], [450, 300], [450, 320], [50, 320]])


def test_time_budget_limits_variants():
    reader = ScriptedReader([])
    cfg = PassportPreprocessConfig(time_budget_ms=0)
    out = PassportPreprocessor(cfg).run(Image.new("RGB", (1500, 1000), (200, 200, 200)), reader)
    assert len(out.attempts) == 1


# ── fusion ────────────────────────────────────────────────────────────────
def test_fusion_combines_fields_confirmed_by_their_own_check_digit():
    a = L2.replace("L898902C3", "L898902CB")              # number misread in reading A
    b = L2.replace("1204159", "1204158")                  # expiry misread in reading B
    assert not parse_td3(L1, a)["valid"] and not parse_td3(L1, b)["valid"]
    fused = fuse_td3([_cand(L1, a, 25), _cand(L1, b, 24)])
    assert fused["valid"] and fused["fused"]
    assert fused["passport_number"] == "L898902C3" and fused["expiry_date"] == "2012-04-15"


def test_fusion_cannot_repair_a_tampered_field():
    forged = L2.replace("7408122", "7508122")             # birth year edited, check digit unchanged
    fused = fuse_td3([_cand(L1, forged, 25), _cand(L1, forged, 24), _cand(L1, forged, 23)])
    assert not fused["checks"]["birth_date"] and not fused["valid"]


def test_fusion_votes_line1_characters():
    noisy = [L1.replace("ERIKSSON", "ERIKSS0N"), L1, L1.replace("ANNA", "ANMA")]
    fused = fuse_td3([_cand(l, L2, 20 + i) for i, l in enumerate(noisy)])
    assert fused["surname"] == "ERIKSSON" and fused["given_names"] == "ANNA MARIA"


def test_fusion_ignores_garbage_readings():
    assert fuse_td3([_cand("18TBZET1787EHZZT887Z0LBE", "5555555555VI8VN5VNNQ550SS9")]) is None


# ── look-alike repair ─────────────────────────────────────────────────────
def test_zero_read_as_letter_o_is_repaired_and_reported():
    # real benchmark failure: B0N22PA4L read as BON22PA4L
    from app.services.mrz_reader import make_td3

    doc = dict(issuer="ESP", surname="OKAFOR", given_names="SOFIA", number="B0N22PA4L",
               nationality="ESP", birth="770227", sex="M", expiry="331012")
    l1, l2 = make_td3(doc)
    p = parse_td3(l1, "BON" + l2[3:])
    assert p["valid"] and p["passport_number"] == "B0N22PA4L"
    assert p["repairs"] and "BON22PA4L" in p["repairs"][0]


def test_lookalike_repair_does_not_rescue_a_forged_number():
    forged = L2.replace("L898902C3", "L898912C3")         # digit changed, check digit not updated
    p = parse_td3(L1, forged)
    assert not p["checks"]["number"] and not p["repairs"]


def test_clean_mrz_has_no_repairs():
    assert parse_td3(L1, L2)["repairs"] == []


# ── real-passport geometry fixes ──────────────────────────────────────────
def test_short_line2_is_realigned_so_nationality_and_dates_stay_correct():
    # real failure: the first 3 characters of line 2 were cut off, shifting every field
    p = parse_td3(L1, L2[3:])
    assert p["nationality"] == "UTO" and p["birth_date"] == "1974-08-12" and p["expiry_date"] == "2012-04-15"
    assert p["passport_number"] != "L898902C3"              # the missing characters are not invented


def test_dropped_filler_characters_are_restored():
    short = L2.replace("<<<<<10", "<<<10")                  # recognizer dropped two '<'
    p = parse_td3(L1, short)
    assert p["valid"]


def test_line_extent_is_extended_to_the_real_ink():
    img = np.full((300, 1400), 235, np.uint8)
    for x in range(100, 1300, 27):                          # a "line" of glyphs from x=100 to 1300
        cv2.rectangle(img, (x, 130), (x + 4, 160), 20, -1)       # vertical stroke
        cv2.rectangle(img, (x, 130), (x + 16, 134), 20, -1)      # + top bar: a glyph-like shape
    box = np.float32([[400, 125], [1000, 125], [1000, 165], [400, 165]])   # detector: middle only
    (q,) = __import__("app.services.mrz_reader", fromlist=["x"]).refine_line_extents(img, [box])
    assert q[0][0] < 110 and q[1][0] > 1300


def test_text_that_is_not_an_mrz_is_rejected():
    from app.services.mrz_reader import MRZReader

    garbage = MRZResult(found=True, fields=parse_td3("BUNDESREPUBLVKDEUTSCHLAN06", "<<<<<<PERSONALAUSVVEXSVD00C0WQP<W0"),
                        structure=td3_structure_score("BUNDESREPUBLVKDEUTSCHLAN06", "<<<<<<PERSONALAUSVVEXSVD00C0WQP<W0"))
    reader = MRZReader.__new__(MRZReader)
    reader.code_validator = None
    assert not reader.is_plausible(garbage)
    real = MRZResult(found=True, fields=parse_td3(L1, L2), structure=td3_structure_score(L1, L2))
    assert reader.is_plausible(real)
