"""Synthetic test sketches with known geometry.

Each generator draws dark anti-aliased strokes on a white canvas and returns a
Sketch with the PNG path, the real-world size the test should request, and the
expected shape of the result. Pixel geometry is chosen so the requested size has
the same aspect ratio as the drawn centerlines.

Run directly to write all sketches to output/synthetic/ for inspection:
    .venv/bin/python -m tests.synth
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

STROKE = 5          # stroke width in pixels
INK = (30, 30, 30)  # dark grey, like a scanned/exported drawing


@dataclass
class Sketch:
    name: str
    path: Path
    width_in: float
    height_in: float
    px_per_in: float  # drawn centerline pixels per requested inch


def _canvas(w, h):
    return np.full((h, w, 3), 255, np.uint8)


def _save(img, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{name}.png"
    cv2.imwrite(str(p), img)
    return p


def _line(img, a, b):
    cv2.line(img, a, b, INK, STROKE, cv2.LINE_AA)


def rectangle(out_dir: Path) -> Sketch:
    # Centerline box 800 x 500 px -> 48" x 30" (16.667 px/in)
    img = _canvas(1000, 700)
    cv2.rectangle(img, (100, 100), (900, 600), INK, STROKE, cv2.LINE_AA)
    return Sketch("rectangle", _save(img, out_dir, "rectangle"), 48.0, 30.0, 800 / 48)


def circle(out_dir: Path) -> Sketch:
    # Diameter 500 px -> 24"
    img = _canvas(800, 800)
    cv2.circle(img, (400, 400), 250, INK, STROKE, cv2.LINE_AA)
    return Sketch("circle", _save(img, out_dir, "circle"), 24.0, 24.0, 500 / 24)


def arch(out_dir: Path) -> Sketch:
    # Two verticals x=300,700 from y=750 up to y=450, semicircle r=200 on top.
    # Centerline box 400 x 500 px -> 32" x 40"
    img = _canvas(1000, 900)
    _line(img, (300, 750), (300, 450))
    _line(img, (700, 750), (700, 450))
    cv2.ellipse(img, (500, 450), (200, 200), 0, 180, 360, INK, STROKE, cv2.LINE_AA)
    return Sketch("arch", _save(img, out_dir, "arch"), 32.0, 40.0, 400 / 32)


def floor_plan(out_dir: Path) -> Sketch:
    # Outer walls 1000 x 700 px; one full-height interior wall at x=650 and one
    # half-width wall at y=450 between the left outer wall and the interior wall.
    # Every wall is a straight line: expected 6 lines (4 outer + 2 interior).
    # 1000 x 700 px -> 40' x 28' = 480" x 336"
    img = _canvas(1200, 900)
    cv2.rectangle(img, (100, 100), (1100, 800), INK, STROKE, cv2.LINE_AA)
    _line(img, (650, 100), (650, 800))
    _line(img, (100, 450), (650, 450))
    return Sketch("floor_plan", _save(img, out_dir, "floor_plan"), 480.0, 336.0, 1000 / 480)


def freeform(out_dir: Path) -> Sketch:
    # A smooth open wave: x from 100 to 1100, y = 400 + 180 sin(...) + drift.
    img = _canvas(1200, 800)
    xs = np.linspace(100, 1100, 2000)
    t = (xs - 100) / 1000
    ys = 400 + 180 * np.sin(2.3 * np.pi * t) * (1 - 0.35 * t) + 60 * t * t
    pts = np.stack([xs, ys], 1)
    cv2.polylines(img, [np.round(pts * 16).astype(np.int32)], False, INK, STROKE,
                  cv2.LINE_AA, shift=4)
    w = xs.max() - xs.min()
    h = ys.max() - ys.min()
    width_in = 60.0
    return Sketch("freeform", _save(img, out_dir, "freeform"), width_in, width_in * h / w,
                  w / width_in)


def margins(out_dir: Path) -> Sketch:
    # A small 300 x 200 px rectangle off-centre in a large blank 2400 x 1800 canvas.
    img = _canvas(2400, 1800)
    cv2.rectangle(img, (1500, 300), (1800, 500), INK, STROKE, cv2.LINE_AA)
    return Sketch("margins", _save(img, out_dir, "margins"), 36.0, 24.0, 300 / 36)


def blank(out_dir: Path) -> Path:
    return _save(_canvas(800, 600), out_dir, "blank")


def photo_like(out_dir: Path) -> Path:
    # Smooth gradients plus noise: what a phone photo of a scene looks like to the
    # thresholder (large mid-tone areas, no clean strokes).
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:600, 0:800]
    base = 128 + 60 * np.sin(xx / 70.0) * np.cos(yy / 50.0)
    img = np.clip(base + rng.normal(0, 25, base.shape), 0, 255).astype(np.uint8)
    return _save(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), out_dir, "photo_like")


ALL = [rectangle, circle, arch, floor_plan, freeform, margins]


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "output" / "synthetic"
    for gen in ALL:
        print(gen(out).path)
    print(blank(out))
    print(photo_like(out))
