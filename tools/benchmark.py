"""Engine benchmark: every image in samples/ plus the synthetic and stress sketches.

    .venv/bin/python tools/benchmark.py                    # run, compare with baseline
    .venv/bin/python tools/benchmark.py --save baseline    # store scores as bench/baseline.json
    .venv/bin/python tools/benchmark.py --save fix1 --compare baseline
    .venv/bin/python tools/benchmark.py --only horse --overlays

Scores per image
  dev/tol   engine report: max deviation divided by tolerance (<= 1 is within tolerance)
  open      open ends (engine report)
  ents      entity count
  missed%   % of ink centerline pixels farther than max(tolerance, stroke width) from
            any entity: strokes the drawing does not represent
  false%    % of the drawn geometry's length that lies off the ink (1 px slack):
            strokes the drawing invents
  size err  largest |final - requested| of width and height, inches

missed% and false% are measured against the image itself (its own threshold and
skeleton, computed here), not against engine internals, so engine changes cannot
move the yardstick.

Sizes for samples/ come from bench/sizes.json ({"image.png": [42, 38]}); images
not listed there are sized by width only at 120".
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import stress  # noqa: E402
import synth  # noqa: E402
from engine import EngineError, convert  # noqa: E402
from engine.overlay import _sample, render  # noqa: E402
from engine.preprocess import binarize, load_gray, stroke_width  # noqa: E402
from skimage.morphology import skeletonize  # noqa: E402

BENCH = ROOT / "bench"
OUT = ROOT / "output" / "bench"

# what counts as "clearly worse" than the reference run, per image
WORSE = {
    "devRatio": lambda a, b: b > a + max(0.25, 0.10 * a),
    "openEnds": lambda a, b: b > a + max(2, 0.10 * a),
    "entities": lambda a, b: b > a + max(3, 0.10 * a),
    "missedPct": lambda a, b: b > a + 0.5,
    "falsePct": lambda a, b: b > a + 0.5,
    "sizeErr": lambda a, b: b > max(a, 0.001) * 1.5 and b > 0.002,
}


def cases(extra_kw=None):
    extra_kw = extra_kw or {}
    syn = OUT / "inputs" / "synthetic"
    for gen in synth.ALL:
        sk = gen(syn)
        yield f"synthetic/{sk.name}", sk.path, dict(width_in=sk.width_in, height_in=sk.height_in,
                                                     mode="stretch", **extra_kw)
    for gen in stress.ALL:
        name, path, kw, _ = gen(OUT / "inputs" / "stress")
        yield f"stress/{name}", path, {**kw, **extra_kw}
    sizes = json.loads((BENCH / "sizes.json").read_text()) if (BENCH / "sizes.json").exists() else {}
    for p in sorted((ROOT / "samples").glob("*")):
        if p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        if p.name in sizes:
            w, h = sizes[p.name]
            kw = dict(width_in=w, height_in=h, mode="stretch")
        else:
            kw = dict(width_in=120.0, mode="width")
        yield f"samples/{p.stem}", p, {**kw, **extra_kw}


def to_px(geom, P):
    tr = geom["report"]["pixelTransform"]
    P = np.asarray(P, float)
    return np.column_stack([(P[:, 0] + tr["dx"]) / tr["sx"] + tr["x0"],
                            tr["y1"] - (P[:, 1] + tr["dy"]) / tr["sy"]])


def densify(poly, step=0.5):
    out = [poly[:1]]
    for a, b in zip(poly[:-1], poly[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + np.linspace(0, 1, n + 1)[1:, None] * (b - a))
    return np.vstack(out)


def reference(path):
    """Ink mask, raw skeleton and stroke width of the image (the yardstick)."""
    mask = binarize(load_gray(path))
    skel = skeletonize(mask)
    return mask, skel, stroke_width(mask, skel)


def measure(path, geom, ref=None):
    """Independent missed/false scores plus per-pixel details for the worst-spot tool."""
    mask, skel, w = ref or reference(path)
    tr = geom["report"]["pixelTransform"]
    tol_px = geom["report"]["tolerance"] / max(tr["sx"], tr["sy"])
    samples = np.vstack([densify(to_px(geom, _sample(e))) for e in geom["entities"]])

    # missed: skeleton pixels far from every entity
    sk = np.column_stack(np.nonzero(skel)[::-1]).astype(float)        # x, y
    d_skel, _ = cKDTree(samples).query(sk)
    miss_thr = max(tol_px, w)
    missed = d_skel > miss_thr

    # false: geometry samples off the ink (distance to nearest ink pixel > 1 px)
    dist_to_ink = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    xi = np.clip(np.round(samples[:, 0]).astype(int), 0, mask.shape[1] - 1)
    yi = np.clip(np.round(samples[:, 1]).astype(int), 0, mask.shape[0] - 1)
    d_geo = dist_to_ink[yi, xi]
    off = d_geo > 1.0
    return {
        "missedPct": float(100 * missed.mean()) if len(sk) else 0.0,
        "falsePct": float(100 * off.mean()) if len(samples) else 0.0,
        "_detail": dict(sk=sk, d_skel=d_skel, miss_thr=miss_thr, samples=samples,
                        d_geo=d_geo, tol_px=tol_px, w=w),
    }


def score(name, path, kw, overlays=False):
    t = time.perf_counter()
    try:
        g = convert(path, **kw)
    except EngineError as e:
        return {"name": name, "error": str(e)}
    secs = time.perf_counter() - t
    r = g["report"]
    m = measure(path, g)
    errs = []
    if kw.get("width_in") and kw.get("mode") in ("stretch", "width"):
        errs.append(abs(g["width"] - kw["width_in"]))
    if kw.get("height_in") and kw.get("mode") in ("stretch", "height"):
        errs.append(abs(g["height"] - kw["height_in"]))
    if overlays:
        d = OUT / "overlays"
        d.mkdir(parents=True, exist_ok=True)
        stem = name.replace("/", "_")
        render(path, g, d / f"{stem}.png")
        (d / f"{stem}.json").write_text(json.dumps(g))
    return {"name": name, "devRatio": r["deviationRatio"], "openEnds": r["openEnds"],
            "entities": len(g["entities"]), "missedPct": m["missedPct"],
            "falsePct": m["falsePct"], "sizeErr": max(errs) if errs else 0.0,
            "counts": r["counts"], "seconds": round(secs, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", help="save scores as bench/<name>.json")
    ap.add_argument("--compare", default="baseline", help="compare with bench/<name>.json")
    ap.add_argument("--only", help="only images whose name contains this")
    ap.add_argument("--overlays", action="store_true", help="write overlays to output/bench/overlays")
    ap.add_argument("--style", help="pass style=... to the engine")
    a = ap.parse_args()

    extra = {"style": a.style} if a.style else {}
    rows = [score(n, p, kw, a.overlays) for n, p, kw in cases(extra)
            if not a.only or a.only in n]
    ref_path = BENCH / f"{a.compare}.json"
    ref = {r["name"]: r for r in json.loads(ref_path.read_text())} if ref_path.exists() else {}

    worse_any = False
    print(f"{'image':30} {'dev/tol':>8} {'open':>5} {'ents':>5} {'missed%':>8} {'false%':>7} "
          f"{'sizeErr':>8} {'secs':>5}   vs {a.compare if ref else '(no reference)'}")
    for r in rows:
        if "error" in r:
            print(f"{r['name']:30} ERROR {r['error']}")
            worse_any = worse_any or ("error" not in ref.get(r["name"], {"error": 1}))
            continue
        b = ref.get(r["name"])
        flags = []
        cells = []
        for key, fmt in (("devRatio", "8.2f"), ("openEnds", "5d"), ("entities", "5d"),
                         ("missedPct", "8.2f"), ("falsePct", "7.2f"), ("sizeErr", "8.4f")):
            cells.append(format(r[key], fmt))
            if b and "error" not in b and WORSE[key](b[key], r[key]):
                flags.append(f"{key} {b[key]:.3g}->{r[key]:.3g}")
        worse_any = worse_any or bool(flags)
        delta = ""
        if b and "error" not in b:
            delta = (f"(was {b['devRatio']:.2f} / {b['openEnds']} / {b['entities']} / "
                     f"{b['missedPct']:.2f} / {b['falsePct']:.2f})")
        print(f"{r['name']:30} {' '.join(cells)} {r['seconds']:5.1f}   {delta}")
        if flags:
            print(f"{'':30}   CLEARLY WORSE: {', '.join(flags)}")
    if ref:
        print("\nverdict:", "SOME IMAGE IS CLEARLY WORSE" if worse_any else "no image clearly worse")
    if a.save:
        BENCH.mkdir(exist_ok=True)
        (BENCH / f"{a.save}.json").write_text(json.dumps(rows, indent=1))
        print(f"saved bench/{a.save}.json")


if __name__ == "__main__":
    main()
