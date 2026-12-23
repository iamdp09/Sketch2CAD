"""The conversion pipeline, in the order given in SPEC.md."""

import math

import cv2
import numpy as np

from . import cleanup, preprocess, regularize as reg, validate
from .errors import EngineError
from .fit import Ent, fit_segment
from .graph import build_paths, skeletonize
from .split import split_at_corners, trim_near_nodes
from .units import format_length

MODES = ("stretch", "width", "height")
RATIO_WARN = 0.02


def _centerlines(image_path):
    """Steps 1-3. Returns (paths, nodes, stroke width px, image shape)."""
    gray = preprocess.load_gray(image_path)
    mask = preprocess.binarize(gray)
    skel = skeletonize(mask)
    width_px = preprocess.stroke_width(mask, skel)
    mask = preprocess.fill_small_holes(mask, width_px)
    skel = skeletonize(mask)
    paths, nodes = build_paths(skel, width_px)
    if not paths:
        raise EngineError(preprocess.BLANK_MSG)
    return paths, nodes, width_px, mask


def _bbox(paths):
    allp = np.vstack([p.pts for p in paths])
    return allp[:, 0].min(), allp[:, 1].min(), allp[:, 0].max(), allp[:, 1].max()


def analyze(image_path):
    """Quick look at an upload: centerline size in pixels and the sketch ratio."""
    paths, _, width_px, mask = _centerlines(image_path)
    shape = mask.shape
    x0, y0, x1, y1 = _bbox(paths)
    w, h = x1 - x0, y1 - y0
    return {"widthPx": float(w), "heightPx": float(h),
            "sketchRatio": float(w / h) if h > 0 else None,
            "strokeWidthPx": width_px, "imageWidth": shape[1], "imageHeight": shape[0]}


def _check_length(name, v):
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise EngineError(f"{name} must be a number of inches.")
    if not math.isfinite(v) or v <= 0:
        raise EngineError(f"{name} must be greater than zero.")
    return v


def convert(image_path, width_in=None, height_in=None, mode="stretch",
            tolerance=None, regularize=True):
    """Convert a sketch image to geometry JSON (dict). Raises EngineError on bad input."""
    width_in = _check_length("Width", width_in)
    height_in = _check_length("Height", height_in)
    if mode not in MODES:
        raise EngineError(f"Sizing mode must be one of {', '.join(MODES)}.")
    if mode == "stretch" and (width_in is None or height_in is None):
        raise EngineError("Stretch mode needs both a width and a height.")
    if mode == "width" and width_in is None:
        raise EngineError("Enter a width to keep proportions by width.")
    if mode == "height" and height_in is None:
        raise EngineError("Enter a height to keep proportions by height.")
    if tolerance is not None:
        tolerance = _check_length("Tolerance", tolerance)

    # 1-3: preprocess, skeleton, graph
    paths, nodes, width_px, mask = _centerlines(image_path)

    # 4: split at corners (pixel space), then drop distorted pixels near nodes
    paths = split_at_corners(paths, nodes, width_px)
    trim_near_nodes(paths, nodes, width_px)

    # 5: pixels -> inches, scale from the centerline bounding box, Y up, origin lower-left
    x0, y0, x1, y1 = _bbox(paths)
    bw, bh = x1 - x0, y1 - y0
    sketch_ratio = bw / bh if bh > 0 else math.inf
    if mode in ("stretch", "width") and bw < 1:
        raise EngineError("The sketch has no horizontal extent, so it cannot be sized by width.")
    if mode in ("stretch", "height") and bh < 1:
        raise EngineError("The sketch has no vertical extent, so it cannot be sized by height.")
    if mode == "stretch":
        sx, sy = width_in / bw, height_in / bh
    elif mode == "width":
        sx = sy = width_in / bw
    else:
        sx = sy = height_in / bh

    warnings = []
    if width_in is not None and height_in is not None and math.isfinite(sketch_ratio):
        entered = width_in / height_in
        diff = abs(entered / sketch_ratio - 1)
        if diff > RATIO_WARN:
            warnings.append(
                f"The entered width/height ratio ({entered:.3f}) differs from the sketch "
                f"ratio ({sketch_ratio:.3f}) by {diff * 100:.1f}%.")

    # Fit once with the scale from the centerline bounding box. Sharp corners are
    # cut short by skeletonizing, so the fitted shapes (corners recovered by
    # intersection) can extend past that box; refine the scale once from the fitted
    # extents so the drawing matches the entered size.
    fit = _fit_all(paths, nodes, width_px, mask, x0, y1, sx, sy, tolerance, regularize)
    gx0, gy0, gx1, gy1 = validate.overall_extents(fit["ents"]) if fit["ents"] else (0, 0, bw * sx, bh * sy)
    gw, gh = (gx1 - gx0) / sx, (gy1 - gy0) / sy        # fitted extents in pixels
    if gw > 0 and gh > 0:
        if mode == "stretch":
            nsx, nsy = width_in / gw, height_in / gh
        elif mode == "width":
            nsx = nsy = width_in / gw
        else:
            nsx = nsy = height_in / gh
        if abs(nsx / sx - 1) > 1e-4 or abs(nsy / sy - 1) > 1e-4:
            sx, sy = nsx, nsy
            fit = _fit_all(paths, nodes, width_px, mask, x0, y1, sx, sy, tolerance, regularize)
    ents, tol, node_radius, key_pos, to_in = (fit[k] for k in ("ents", "tol", "node_radius", "key_pos", "to_in"))

    if not ents:
        raise EngineError(preprocess.BLANK_MSG)

    # 9: validate. Re-anchor the final geometry at (0,0) (fitting can move the
    # extremes by up to the tolerance) and measure.
    ex0, ey0, ex1, ey1 = validate.overall_extents(ents)
    validate.translate(ents, -ex0, -ey0)
    shift = np.array([ex0, ey0])
    all_pts = to_in(np.vstack([p.pts for p in paths])) - shift
    node_pts = np.array([key_pos[f"n{i}"] - shift for i, n in nodes.items()
                         if n.kind in ("junction", "corner")]).reshape(-1, 2)
    dev, dev_c2g, dev_g2c = validate.max_deviation(ents, all_pts, node_pts, node_radius, tol)

    open_pts = validate.open_ends(ents)
    report = {
        "width": float(ex1 - ex0),
        "height": float(ey1 - ey0),
        "tolerance": float(tol),
        "maxDeviation": dev,
        "deviationRatio": dev / tol,
        "maxDeviationCenterlineToGeometry": dev_c2g,
        "maxDeviationGeometryToCenterline": dev_g2c,
        "maxDeviationIncludingJunctions": validate.max_deviation_all(ents, all_pts),
        "openEnds": len(open_pts),
        "openEndPoints": open_pts,
        "counts": validate.counts(ents),
        "warnings": warnings,
        "mode": mode,
        "regularize": bool(regularize),
        "sketchRatio": float(sketch_ratio) if math.isfinite(sketch_ratio) else None,
        "strokeWidthPx": float(width_px),
        # inches -> image pixels: px = (x + dx) / sx + x0, py = y1 - (y + dy) / sy
        "pixelTransform": {"x0": float(x0), "y1": float(y1), "sx": float(sx), "sy": float(sy),
                           "dx": float(ex0), "dy": float(ey0)},
        "sizeText": f"{format_length(ex1 - ex0)} x {format_length(ey1 - ey0)}",
    }
    return {
        "units": "in",
        "width": report["width"],
        "height": report["height"],
        "entities": [validate.entity_json(e, i + 1) for i, e in enumerate(ents)],
        "report": report,
    }


def _fit_all(paths, nodes, width_px, mask, x0, y1, sx, sy, tolerance, regularize):
    """Steps 5-8 for a given scale (inches per pixel in x and y)."""
    def to_in(P):
        return np.column_stack([(P[:, 0] - x0) * sx, (y1 - P[:, 1]) * sy])

    px_in = max(sx, sy)
    tol = tolerance if tolerance is not None else max(1 / 16, 1.5 * px_in)
    node_radius = (width_px + 1.0) * px_in
    key_pos = {f"n{i}": to_in(n.pos[None, :])[0] for i, n in nodes.items()}

    # 6: fit
    ents = []
    for pi, p in enumerate(paths):
        P = to_in(p.pts if p.closed else p.meta["trimmed"])
        pieces = fit_segment(P, p.closed, tol)
        if not pieces:
            continue
        keys = []
        for k in range(len(pieces) + 1):
            if not p.closed and k == 0:
                keys.append(f"n{p.start}")
            elif not p.closed and k == len(pieces):
                keys.append(f"n{p.end}")
            elif p.closed and (k == 0 or k == len(pieces)):
                keys.append(f"loop{pi}")
            else:
                keys.append(f"j{pi}_{k}")
        for k, (geo, pts) in enumerate(pieces):
            ends = [None, None] if type(geo).__name__ == "Circle" else [keys[k], keys[k + 1]]
            ents.append(Ent(geo, pts, ends))

    # 7: clean up
    ink_mask = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    def ink(P):
        px = np.clip(np.round(P[:, 0] / sx + x0).astype(int), 0, ink_mask.shape[1] - 1)
        py = np.clip(np.round(y1 - P[:, 1] / sy).astype(int), 0, ink_mask.shape[0] - 1)
        return ink_mask[py, px]

    ents = cleanup.merge_collinear(ents, tol)
    ents = cleanup.close_arcs(ents, tol, ink)
    ents = cleanup.tangent_arcs(ents, tol)
    ents = cleanup.join(ents, key_pos, tol, node_radius)
    ents = cleanup.remove_duplicates(ents, tol)

    # 8: regularize, then recompute the joins on the snapped shapes
    if regularize:
        reg.snap_lines(ents)
        reg.merge_radii(ents, tol)
        ents = cleanup.tangent_arcs(ents, tol)
        ents = cleanup.join(ents, key_pos, tol, node_radius)

    return {"ents": ents, "tol": tol, "node_radius": node_radius, "key_pos": key_pos, "to_in": to_in}
