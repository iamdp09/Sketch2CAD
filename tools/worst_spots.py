"""Find the worst spots of one benchmark image and save zoomed crops.

    .venv/bin/python tools/worst_spots.py samples/image.png --width 42 --height 38 [--tag baseline]

Badness heat map (original image pixels):
  missed ink     skeleton pixels farther than max(tol, stroke width) from the geometry
  over tol       skeleton pixels farther than tol (but not missed)
  false strokes  geometry more than 1 px off the ink
  open ends      engine-reported open ends
Writes output/bench/worst/<tag>_<k>.png (original | overlay, 4x) and a montage.
In the overlay crop: red dots = missed ink, yellow = geometry off the ink,
orange dots = ink over tolerance, red rings = open ends.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from benchmark import measure, to_px  # noqa: E402
from engine import convert  # noqa: E402
from engine.overlay import render  # noqa: E402
from engine.preprocess import load_gray  # noqa: E402

OUT = ROOT / "output" / "bench" / "worst"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--width", type=float)
    ap.add_argument("--height", type=float)
    ap.add_argument("--style")
    ap.add_argument("--tag", default="spot")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--win", type=int, default=90, help="crop half-size in pixels")
    a = ap.parse_args()

    kw = dict(width_in=a.width, height_in=a.height,
              mode="stretch" if a.width and a.height else "width" if a.width else "height")
    if a.style:
        kw["style"] = a.style
    g = convert(a.image, **kw)
    m = measure(a.image, g)["_detail"]
    gray = load_gray(a.image)
    h, w = gray.shape

    heat = np.zeros((h, w), np.float32)
    sk, d = m["sk"].astype(int), m["d_skel"]
    missed = d > m["miss_thr"]
    over = (d > m["tol_px"]) & ~missed
    np.add.at(heat, (sk[missed, 1], sk[missed, 0]), 3.0)
    np.add.at(heat, (sk[over, 1], sk[over, 0]), 1.0)
    s = np.round(m["samples"]).astype(int)
    s[:, 0] = s[:, 0].clip(0, w - 1)
    s[:, 1] = s[:, 1].clip(0, h - 1)
    off = m["d_geo"] > 1.0
    np.add.at(heat, (s[off, 1], s[off, 0]), 1.5)
    ends = to_px(g, np.array(g["report"]["openEndPoints"]).reshape(-1, 2)).round().astype(int)
    for x, y in ends:
        if 0 <= x < w and 0 <= y < h:
            heat[y, x] += 12.0
    heat = cv2.GaussianBlur(heat, (0, 0), 12)

    OUT.mkdir(parents=True, exist_ok=True)
    ov_path = OUT / f"{a.tag}_overlay.png"
    render(a.image, g, ov_path)
    ov = cv2.imread(str(ov_path))
    for x, y in sk[missed]:
        cv2.circle(ov, (int(x), int(y)), 1, (0, 0, 255), -1)
    for x, y in sk[over]:
        cv2.circle(ov, (int(x), int(y)), 1, (0, 140, 255), -1)
    for x, y in s[off]:
        ov[y, x] = (0, 230, 255)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    spots = []
    H = heat.copy()
    for _ in range(a.n):
        y, x = np.unravel_index(np.argmax(H), H.shape)
        if H[y, x] <= 0:
            break
        spots.append((int(x), int(y), float(H[y, x])))
        cv2.circle(H, (int(x), int(y)), 2 * a.win, 0, -1)

    tiles = []
    r = a.win
    for k, (x, y, val) in enumerate(spots, 1):
        x0, y0 = max(0, x - r), max(0, y - r)
        x1, y1 = min(w, x + r), min(h, y + r)
        left = cv2.resize(base[y0:y1, x0:x1], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        right = cv2.resize(ov[y0:y1, x0:x1], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        tile = np.hstack([left, np.full((left.shape[0], 8, 3), 255, np.uint8), right])
        label = f"#{k}  at x={x}, y={y} px  (badness {val:.2f})"
        cv2.rectangle(tile, (0, 0), (tile.shape[1], 30), (255, 255, 255), -1)
        cv2.putText(tile, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(OUT / f"{a.tag}_{k}.png"), tile)
        tiles.append(tile)
        print(f"#{k} x={x} y={y} badness={val:.2f}  -> {OUT / f'{a.tag}_{k}.png'}")
    if tiles:
        wmax = max(t.shape[1] for t in tiles)
        tiles = [np.hstack([t, np.full((t.shape[0], wmax - t.shape[1], 3), 255, np.uint8)]) for t in tiles]
        cv2.imwrite(str(OUT / f"{a.tag}_montage.png"), np.vstack(tiles))
    # also a small map of where the spots are
    mp = ov.copy()
    for k, (x, y, _) in enumerate(spots, 1):
        cv2.rectangle(mp, (x - r, y - r), (x + r, y + r), (0, 0, 255), 3)
        cv2.putText(mp, str(k), (x - r + 4, y - r + 28), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imwrite(str(OUT / f"{a.tag}_map.png"), mp)


if __name__ == "__main__":
    main()
