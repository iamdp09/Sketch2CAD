"""Overlay PNG: fitted geometry drawn over the original sketch.

Colours: lines blue, arcs green, circles magenta, splines orange; open ends red.
"""

import cv2
import numpy as np

from .geom import TWO_PI
from .preprocess import load_gray

COLORS = {  # BGR
    "line": (220, 110, 20),
    "arc": (40, 170, 40),
    "circle": (200, 40, 200),
    "spline": (0, 140, 255),
}


def _sample(e):
    t = e["type"]
    if t == "line":
        return np.array([e["start"], e["end"]], float)
    if t == "circle":
        a = np.linspace(0, TWO_PI, 721)
        return np.array(e["center"]) + e["radius"] * np.column_stack([np.cos(a), np.sin(a)])
    if t == "arc":
        a0 = np.radians(e["startAngle"])
        sweep = np.radians((e["endAngle"] - e["startAngle"]) % 360)
        a = a0 + np.linspace(0, sweep, max(16, int(np.degrees(sweep) * 2)))
        return np.array(e["center"]) + e["radius"] * np.column_stack([np.cos(a), np.sin(a)])
    from scipy.interpolate import BSpline
    k, t_, c = e["degree"], np.array(e["knots"]), np.array(e["controlPoints"])
    u = np.linspace(t_[k], t_[-k - 1], max(400, 40 * len(c)))
    return BSpline(t_, c, k)(u)


def render(image_path, geom, out_path):
    gray = load_gray(image_path)
    h, w = gray.shape
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    img = cv2.addWeighted(base, 0.35, np.full_like(base, 255), 0.65, 0)

    tr = geom["report"]["pixelTransform"]

    def to_px(P):
        P = np.asarray(P, float)
        x = (P[:, 0] + tr["dx"]) / tr["sx"] + tr["x0"]
        y = tr["y1"] - (P[:, 1] + tr["dy"]) / tr["sy"]
        return np.column_stack([x, y])

    thick = max(2, round(min(h, w) / 400))
    shift = 4
    for e in geom["entities"]:
        pts = np.round(to_px(_sample(e)) * (1 << shift)).astype(np.int32)
        cv2.polylines(img, [pts], False, COLORS[e["type"]], thick, cv2.LINE_AA, shift)

    for p in to_px(np.array(geom["report"].get("openEndPoints", [])).reshape(-1, 2)):
        cv2.circle(img, tuple(np.round(p).astype(int)), thick * 3, (0, 0, 230), thick, cv2.LINE_AA)

    # legend in a white box
    r = geom["report"]
    counts = r["counts"]
    scale = max(0.5, min(h, w) / 1400)
    rows = [(f"{k}: {counts.get(k, 0)}", c) for k, c in COLORS.items()]
    rows += [(f"open end: {r['openEnds']}", (0, 0, 230)),
             (f"size: {r['sizeText']}", None),
             (f"max dev: {r['maxDeviation']:.4f} in (tol {r['tolerance']:.4f})", None)]
    th = cv2.getTextSize("Ag", cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][1]
    lh = th + 10
    box_w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] for t, _ in rows) + 64
    cv2.rectangle(img, (4, 4), (4 + box_w, 12 + lh * len(rows)), (255, 255, 255), -1)
    cv2.rectangle(img, (4, 4), (4 + box_w, 12 + lh * len(rows)), (180, 180, 180), 1)
    for i, (txt, col) in enumerate(rows):
        y = 8 + lh * (i + 1) - 4
        if col is not None:
            if txt.startswith("open"):
                cv2.circle(img, (26, y - th // 2), thick * 3, col, thick, cv2.LINE_AA)
            else:
                cv2.line(img, (12, y - th // 2), (40, y - th // 2), col, thick + 1, cv2.LINE_AA)
        cv2.putText(img, txt, (48 if col is not None else 12, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (40, 40, 40), 1, cv2.LINE_AA)

    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("could not encode overlay PNG")
    buf.tofile(str(out_path))
    return out_path
