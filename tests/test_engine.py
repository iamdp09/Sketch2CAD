"""Engine acceptance tests from SPEC.md ("The beta is done when").

Synthetic sketches are generated fresh into a temp folder for every run.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import ezdxf
import pytest

import synth
from engine import EngineError, convert
from engine.dxf import write_dxf
from test_dwg_spike import extents as geom_extents

ROOT = Path(__file__).resolve().parents[1]
TOOL_DIR = ROOT / "dwg-export"
TOOL_DLL = TOOL_DIR / "bin" / "Release" / "net10.0" / "dwg-export.dll"


@pytest.fixture(scope="module")
def sketches(tmp_path_factory):
    out = tmp_path_factory.mktemp("synthetic")
    return {gen.__name__: gen(out) for gen in synth.ALL} | {"_dir": out}


@pytest.fixture(scope="module")
def results(sketches):
    res = {}
    for name, sk in sketches.items():
        if name == "_dir":
            continue
        res[name] = convert(sk.path, width_in=sk.width_in, height_in=sk.height_in,
                            mode="stretch")
    return res


def counts(geom):
    return geom["report"]["counts"]


def assert_size(geom, sk):
    tol = geom["report"]["tolerance"]
    assert abs(geom["width"] - sk.width_in) <= tol, (geom["width"], sk.width_in, tol)
    assert abs(geom["height"] - sk.height_in) <= tol, (geom["height"], sk.height_in, tol)


# ---------- shape-specific criteria ----------

def test_rectangle_gives_4_lines(results, sketches):
    g = results["rectangle"]
    assert counts(g) == {"line": 4}
    assert g["report"]["openEnds"] == 0
    for e in g["entities"]:
        (x0, y0), (x1, y1) = e["start"], e["end"]
        assert x0 == x1 or y0 == y1, e  # regularized to exact horizontal/vertical
    assert_size(g, sketches["rectangle"])


def test_circle_gives_1_circle(results, sketches):
    g = results["circle"]
    assert counts(g) == {"circle": 1}
    tol = g["report"]["tolerance"]
    assert abs(g["entities"][0]["radius"] - 12.0) <= tol
    assert_size(g, sketches["circle"])


def test_arch_gives_lines_and_arc_no_spline(results, sketches):
    g = results["arch"]
    c = counts(g)
    assert c.get("spline", 0) == 0
    assert c.get("arc", 0) == 1
    assert c.get("line", 0) == 2
    assert set(c) == {"line", "arc"}
    arc = next(e for e in g["entities"] if e["type"] == "arc")
    tol = g["report"]["tolerance"]
    assert abs(arc["radius"] - 16.0) <= tol         # 200 px / 12.5 px per inch
    sweep = (arc["endAngle"] - arc["startAngle"]) % 360
    assert abs(sweep - 180) <= 3
    assert g["report"]["openEnds"] == 2             # the two feet of the arch
    assert_size(g, sketches["arch"])


def test_floor_plan(results, sketches):
    g = results["floor_plan"]
    assert counts(g) == {"line": 6}
    assert g["report"]["openEnds"] == 0
    assert_size(g, sketches["floor_plan"])


def test_freeform_gives_curves_not_short_lines(results, sketches):
    g = results["freeform"]
    c = counts(g)
    assert c.get("line", 0) == 0
    assert c.get("spline", 0) + c.get("arc", 0) >= 1
    assert sum(c.values()) <= 6
    assert_size(g, sketches["freeform"])


def test_blank_margins_size(results, sketches):
    g = results["margins"]
    assert counts(g) == {"line": 4}
    assert_size(g, sketches["margins"])


# ---------- criteria that apply to every sketch ----------

NAMES = [gen.__name__ for gen in synth.ALL]


@pytest.mark.parametrize("name", NAMES)
def test_size_matches_input(results, sketches, name):
    assert_size(results[name], sketches[name])


@pytest.mark.parametrize("name", NAMES)
def test_max_deviation_within_tolerance(results, name):
    r = results[name]["report"]
    assert r["maxDeviation"] <= r["tolerance"], r


@pytest.mark.parametrize("name", NAMES)
def test_lower_left_at_origin(results, name):
    g = results[name]
    xmin, ymin, xmax, ymax = geom_extents(g["entities"])
    assert abs(xmin) < 1e-6 and abs(ymin) < 1e-6
    assert abs(xmax - g["width"]) < 1e-6 and abs(ymax - g["height"]) < 1e-6


@pytest.mark.parametrize("name", NAMES)
def test_dxf_passes_audit(results, tmp_path, name):
    g = results[name]
    p = tmp_path / f"{name}.dxf"
    write_dxf(g, p)
    doc = ezdxf.readfile(p)
    assert doc.dxfversion == "AC1024"  # R2010
    assert doc.header["$INSUNITS"] == 1
    assert doc.header["$LUNITS"] == 4
    auditor = doc.audit()
    assert not auditor.has_errors, [str(e.message) for e in auditor.errors]
    types = {}
    for e in doc.modelspace():
        t = e.dxftype().lower()
        types[t] = types.get(t, 0) + 1
    assert types == counts(g)


@pytest.fixture(scope="module")
def dwg_tool():
    subprocess.run(["dotnet", "build", "-c", "Release", "--nologo", "-v", "q"],
                   cwd=TOOL_DIR, check=True, capture_output=True)
    return TOOL_DLL


@pytest.mark.parametrize("name", NAMES)
def test_dwg_reads_back_with_same_counts_and_extents(results, dwg_tool, tmp_path, name):
    g = results[name]
    src = tmp_path / f"{name}.json"
    src.write_text(json.dumps(g))
    dwg = tmp_path / f"{name}.dwg"
    w = subprocess.run(["dotnet", str(dwg_tool), "write", str(src), str(dwg)],
                       capture_output=True, text=True)
    assert w.returncode == 0, w.stderr
    r = subprocess.run(["dotnet", str(dwg_tool), "read", str(dwg)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    back = json.loads(r.stdout)
    assert back["counts"] == counts(g)
    ext = geom_extents(back["entities"])
    assert ext == pytest.approx((0.0, 0.0, g["width"], g["height"]), abs=1e-3)


# ---------- sizing modes, tolerance, settings ----------

def test_keep_proportions_width(sketches):
    sk = sketches["rectangle"]
    g = convert(sk.path, width_in=96.0, mode="width")
    tol = g["report"]["tolerance"]
    assert abs(g["width"] - 96.0) <= tol
    assert abs(g["height"] - 60.0) <= tol


def test_keep_proportions_height(sketches):
    sk = sketches["arch"]
    g = convert(sk.path, height_in=80.0, mode="height")
    tol = g["report"]["tolerance"]
    assert abs(g["height"] - 80.0) <= tol
    assert abs(g["width"] - 64.0) <= tol


def test_ratio_warning(sketches):
    sk = sketches["rectangle"]
    ok = convert(sk.path, width_in=48.0, height_in=30.3, mode="stretch")
    assert not ok["report"]["warnings"]
    bad = convert(sk.path, width_in=48.0, height_in=40.0, mode="stretch")
    assert any("ratio" in w.lower() for w in bad["report"]["warnings"])
    tol = bad["report"]["tolerance"]
    assert abs(bad["height"] - 40.0) <= tol


def test_default_tolerance(results, sketches):
    for name in NAMES:
        r = results[name]["report"]
        px_in = 1.0 / sketches[name].px_per_in
        assert r["tolerance"] == pytest.approx(max(1 / 16, 1.5 * px_in), rel=0.02)


def test_custom_tolerance_and_no_regularize(sketches):
    sk = sketches["rectangle"]
    g = convert(sk.path, width_in=48.0, height_in=30.0, tolerance=0.25, regularize=False)
    assert g["report"]["tolerance"] == 0.25
    assert counts(g) == {"line": 4}


# ---------- readable errors ----------

def test_blank_image_error(sketches):
    with pytest.raises(EngineError, match="(?i)blank"):
        convert(synth.blank(sketches["_dir"]), width_in=10, height_in=10)


def test_photo_error(sketches):
    with pytest.raises(EngineError, match="(?i)photo"):
        convert(synth.photo_like(sketches["_dir"]), width_in=10, height_in=10)


def test_invalid_dimensions(sketches):
    sk = sketches["rectangle"]
    with pytest.raises(EngineError):
        convert(sk.path, width_in=0, height_in=10)
    with pytest.raises(EngineError):
        convert(sk.path, width_in=10, mode="stretch")
    with pytest.raises(EngineError):
        convert(sk.path, width_in=10, height_in=10, tolerance=-1)


# ---------- command line ----------

def test_cli(sketches, tmp_path):
    sk = sketches["rectangle"]
    out = tmp_path / "result.dxf"
    js = tmp_path / "result.json"
    ov = tmp_path / "overlay.png"
    r = subprocess.run(
        [sys.executable, "-m", "engine", str(sk.path), "--width", "4'", "--height", "2'6\"",
         "--out", str(out), "--json", str(js), "--overlay", str(ov)],
        cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert out.exists() and ov.exists()
    g = json.loads(js.read_text())
    assert counts(g) == {"line": 4}
    assert math.isclose(g["width"], 48.0, abs_tol=g["report"]["tolerance"])


def test_cli_bad_size(sketches, tmp_path):
    sk = sketches["rectangle"]
    r = subprocess.run(
        [sys.executable, "-m", "engine", str(sk.path), "--width", "abc", "--height", "2'",
         "--out", str(tmp_path / "x.dxf")],
        cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0
    assert "width" in r.stderr.lower()


# ---------- regression: sharp corners at the extremes ----------

def test_rotated_rectangle_size(tmp_path):
    """The skeleton cuts sharp corners short; the size must still match."""
    import stress
    _, path, kw, _ = stress.rotated_rect(tmp_path)
    g = convert(path, **kw)
    assert counts(g) == {"line": 4}
    assert abs(g["width"] - kw["width_in"]) <= g["report"]["tolerance"]
    assert g["report"]["maxDeviation"] <= g["report"]["tolerance"]


# ---------- exact final size ----------

EXACT = 0.001   # inches


@pytest.mark.parametrize("name", NAMES)
def test_size_exact(results, sketches, name):
    g, sk = results[name], sketches[name]
    assert abs(g["width"] - sk.width_in) <= EXACT
    assert abs(g["height"] - sk.height_in) <= EXACT


def test_size_exact_keep_proportions(sketches):
    g = convert(sketches["rectangle"].path, width_in=96.0, mode="width")
    assert abs(g["width"] - 96.0) <= EXACT
    g = convert(sketches["arch"].path, height_in=80.0, mode="height")
    assert abs(g["height"] - 80.0) <= EXACT


@pytest.mark.parametrize("case", ["rotated_rect", "hand_wobble", "door_plan",
                                  "tangent_circle_line", "small_circles", "ellipse"])
def test_size_exact_keeps_arcs_and_joins(tmp_path, case):
    """Exact sizing must not break arcs or joins: same entity counts and open
    ends as without it, and the deviation barely changes."""
    import engine.pipeline as pipeline
    import stress
    _, path, kw, _ = getattr(stress, case)(tmp_path)
    orig = pipeline.exact_size
    pipeline.exact_size = lambda ents, *a, **k: (1.0, 0.0, 1.0, 0.0)
    try:
        g0 = convert(path, **kw)
    finally:
        pipeline.exact_size = orig
    g = convert(path, **kw)
    if "width_in" in kw:
        assert abs(g["width"] - kw["width_in"]) <= EXACT
    if "height_in" in kw:
        assert abs(g["height"] - kw["height_in"]) <= EXACT
    assert counts(g) == counts(g0)
    assert g["report"]["openEnds"] == g0["report"]["openEnds"]
    assert g["report"]["maxDeviation"] <= g0["report"]["maxDeviation"] + 0.1 * g["report"]["tolerance"]


# ---------- overlay mapping (used by the web preview) ----------

def _ink_fraction(g, image_path):
    """Map entity samples through report.pixelTransform.svgMatrix and measure how
    many land on ink (within one stroke width) in the original image."""
    import cv2
    import numpy as np
    from engine.geom import sample
    from engine.edit import _geo
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    ink = (gray < 128).astype(np.uint8)
    dist = cv2.distanceTransform(1 - ink, cv2.DIST_L2, 3)
    a, _, _, d, e, f = g["report"]["pixelTransform"]["svgMatrix"]
    w = g["report"]["strokeWidthPx"]
    assert (g["report"]["imageWidth"], g["report"]["imageHeight"]) == (gray.shape[1], gray.shape[0])
    P = np.vstack([sample(_geo(x)) for x in g["entities"]])
    # SVG coordinates: pixel i spans [i, i+1]; its centre is i + 0.5
    cx = np.clip(np.floor(a * P[:, 0] + e).astype(int), 0, gray.shape[1] - 1)
    cy = np.clip(np.floor(d * P[:, 1] + f).astype(int), 0, gray.shape[0] - 1)
    return float((dist[cy, cx] <= max(1.0, w / 2)).mean())


@pytest.mark.parametrize("name", ["margins", "arch", "circle", "freeform"])
def test_svg_matrix_puts_geometry_on_ink(results, sketches, name):
    assert _ink_fraction(results[name], sketches[name].path) > 0.99


def test_svg_matrix_after_deleting(results, sketches):
    from engine.edit import keep_entities
    g = results["margins"]
    g2 = keep_entities(g, [e["id"] for e in g["entities"]][1:])
    assert _ink_fraction(g2, sketches["margins"].path) > 0.99


def test_exif_rotated_jpg_is_read_as_displayed(tmp_path, sketches):
    """Browsers show JPGs with their EXIF rotation applied; the engine must read
    them the same way or the overlay would not line up."""
    from PIL import Image
    src = Image.open(sketches["arch"].path).convert("L")
    rotated = src.rotate(90, expand=True)          # what the camera stored
    exif = Image.Exif()
    exif[0x0112] = 6                               # "rotate 90 clockwise to display"
    p = tmp_path / "rot.jpg"
    rotated.save(p, quality=95, exif=exif)
    g = convert(p, width_in=64.0, height_in=80.0)
    assert (g["report"]["imageWidth"], g["report"]["imageHeight"]) == src.size
    import numpy as np
    from engine.preprocess import load_gray
    diff = np.abs(load_gray(p).astype(int) - np.asarray(src, dtype=int))
    assert diff.mean() < 3                         # same picture, same way up
    assert counts(g) == counts(convert(sketches["arch"].path, width_in=64.0, height_in=80.0))
