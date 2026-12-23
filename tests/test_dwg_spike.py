"""Build step 1 - DWG spike.

Writes one LINE, ARC, CIRCLE and SPLINE to DWG (AC1018) with the .NET dwg-export
tool, reads the file back through ACadSharp, and checks that the geometry,
entity counts, extents and units survive the round trip.

Extents are computed here in Python from the read-back geometry (the spline is
evaluated with ezdxf), not taken from the DWG header, so the check is independent
of the values the writer stored.
"""

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest
from ezdxf.math import BSpline
from scipy.interpolate import PPoly

ROOT = Path(__file__).resolve().parents[1]
TOOL_DIR = ROOT / "dwg-export"
TOOL_DLL = TOOL_DIR / "bin" / "Release" / "net10.0" / "dwg-export.dll"
SAMPLE = TOOL_DIR / "samples" / "spike.json"
EPS = 1e-6


@pytest.fixture(scope="session")
def tool():
    subprocess.run(
        ["dotnet", "build", "-c", "Release", "--nologo", "-v", "q"],
        cwd=TOOL_DIR, check=True, capture_output=True,
    )
    assert TOOL_DLL.exists()
    return TOOL_DLL


def run(tool, *args):
    return subprocess.run(["dotnet", str(tool), *args], capture_output=True, text=True)


def entity_extents(e):
    """Return (xmin, ymin, xmax, ymax) of one geometry-JSON entity."""
    t = e["type"]
    if t == "line":
        xs = [e["start"][0], e["end"][0]]
        ys = [e["start"][1], e["end"][1]]
        return min(xs), min(ys), max(xs), max(ys)
    if t == "circle":
        (cx, cy), r = e["center"], e["radius"]
        return cx - r, cy - r, cx + r, cy + r
    if t == "arc":
        (cx, cy), r = e["center"], e["radius"]
        a0 = e["startAngle"] % 360
        sweep = (e["endAngle"] - e["startAngle"]) % 360
        angles = [a0, a0 + sweep] + [q for q in (0, 90, 180, 270, 360, 450, 540, 630)
                                     if a0 < q < a0 + sweep]
        xs = [cx + r * math.cos(math.radians(a)) for a in angles]
        ys = [cy + r * math.sin(math.radians(a)) for a in angles]
        return min(xs), min(ys), max(xs), max(ys)
    if t == "spline":
        # exact: evaluate (with ezdxf) at the ends and at every zero of dx/du, dy/du
        c = np.asarray(e["controlPoints"], float)
        knots = np.asarray(e["knots"], float)
        k = e["degree"]
        us = [knots[k], knots[-k - 1]]
        for dim in range(2):
            r = PPoly.from_spline((knots, c[:, dim], k)).derivative().roots(extrapolate=False)
            us.extend(r[(r >= knots[k]) & (r <= knots[-k - 1])])
        spline = BSpline(e["controlPoints"], order=k + 1, knots=e["knots"])
        pts = [spline.point(u) for u in us]
        return (min(p.x for p in pts), min(p.y for p in pts),
                max(p.x for p in pts), max(p.y for p in pts))
    raise ValueError(t)


def extents(entities):
    boxes = [entity_extents(e) for e in entities]
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def counts(entities):
    out = {}
    for e in entities:
        out[e["type"]] = out.get(e["type"], 0) + 1
    return out


def close(a, b, tol=EPS):
    return all(abs(x - y) <= tol for x, y in zip(a, b, strict=True))


def test_dwg_round_trip(tool, tmp_path):
    src = json.loads(SAMPLE.read_text())
    dwg = tmp_path / "spike.dwg"

    w = run(tool, "write", str(SAMPLE), str(dwg))
    assert w.returncode == 0, w.stderr
    assert dwg.read_bytes()[:6] == b"AC1018"  # AutoCAD 2004 file signature

    r = run(tool, "read", str(dwg))
    assert r.returncode == 0, r.stderr
    back = json.loads(r.stdout)

    # Header
    assert back["version"] == "AC1018"
    assert back["insunits"] == 1  # inches
    assert back["lunits"] == 4    # architectural

    # Counts: exactly one of each type, matching the input
    assert counts(src["entities"]) == {"line": 1, "arc": 1, "circle": 1, "spline": 1}
    assert back["counts"] == counts(src["entities"])

    # Entity-by-entity geometry (order is preserved by the writer)
    for a, b in zip(src["entities"], back["entities"], strict=True):
        assert a["type"] == b["type"]
        assert a["layer"] == b["layer"]
        if a["type"] == "line":
            assert close(a["start"], b["start"]) and close(a["end"], b["end"])
        elif a["type"] in ("arc", "circle"):
            assert close(a["center"], b["center"])
            assert abs(a["radius"] - b["radius"]) <= EPS
            if a["type"] == "arc":
                assert abs(a["startAngle"] - b["startAngle"]) <= 1e-9
                assert abs(a["endAngle"] - b["endAngle"]) <= 1e-9
        elif a["type"] == "spline":
            assert a["degree"] == b["degree"]
            assert close(a["knots"], b["knots"])
            for p, q in zip(a["controlPoints"], b["controlPoints"], strict=True):
                assert close(p, q)

    # Extents computed from geometry: input == read-back == declared width/height
    ext_in = extents(src["entities"])
    ext_back = extents(back["entities"])
    assert close(ext_in, ext_back, 1e-6)
    assert close(ext_back, (0.0, 0.0, src["width"], src["height"]), 1e-3)
    assert close(back["extMin"], [0.0, 0.0]) and close(back["extMax"], [src["width"], src["height"]])


def test_bad_input_fails_cleanly(tool, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({
        "units": "in", "width": 1, "height": 1, "report": {},
        "entities": [{"id": "s", "type": "spline", "layer": "0", "degree": 3,
                      "controlPoints": [[0, 0], [1, 1]], "knots": [0, 1]}],
    }))
    out = tmp_path / "bad.dwg"
    r = run(tool, "write", str(bad), str(out))
    assert r.returncode != 0
    assert "knots" in r.stderr
    assert not out.exists()
    assert not (tmp_path / "bad.dwg.tmp").exists()
