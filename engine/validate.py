"""Pipeline step 9: measure the result and build the geometry JSON."""

import numpy as np

from .fit import Arc, Circle, Line, Spline
from scipy.spatial import cKDTree

from .geom import arc_angles_deg, distances, endpoints, extents, nearest_point, sample

LAYER = "SKETCH"
CONNECT_EPS = 1e-6  # inches; joined ends are computed to coincide exactly


def overall_extents(ents):
    boxes = np.array([extents(e.geo) for e in ents])
    return boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()


def translate(ents, dx, dy):
    v = np.array([dx, dy])
    for e in ents:
        g = e.geo
        e.pts = e.pts + v
        if isinstance(g, Line):
            g.p0, g.p1 = g.p0 + v, g.p1 + v
        elif isinstance(g, Arc):
            g.c, g.p0, g.p1 = g.c + v, g.p0 + v, g.p1 + v
        elif isinstance(g, Circle):
            g.c = g.c + v
        elif isinstance(g, Spline):
            g.ctrl = g.ctrl + v


def open_ends(ents):
    """Entity ends that touch no other entity (end or body)."""
    if not ents:
        return []
    boxes = np.array([extents(e.geo) for e in ents]) + np.array([-1, -1, 1, 1]) * 1e-4
    out = []
    for e in ents:
        ep = endpoints(e.geo)
        if ep is None or np.linalg.norm(ep[0] - ep[1]) <= CONNECT_EPS:   # circle / closed loop
            continue
        for q in ep:
            q = np.asarray(q, float)
            # only entities whose bounding box contains the point can touch it
            near = np.nonzero((boxes[:, 0] <= q[0]) & (q[0] <= boxes[:, 2]) &
                              (boxes[:, 1] <= q[1]) & (q[1] <= boxes[:, 3]))[0]
            if not any(ents[j] is not e and
                       np.linalg.norm(nearest_point(ents[j].geo, q) - q) <= CONNECT_EPS
                       for j in near):
                out.append([float(q[0]), float(q[1])])
    return out


def _to_nearest_entity(ents, P):
    d = np.full(len(P), np.inf)
    for e in ents:
        d = np.minimum(d, distances(e.geo, P))
    return d


def _densify(poly, step):
    out = [poly[:1]]
    for a, b in zip(poly[:-1], poly[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        t = np.linspace(0, 1, n + 1)[1:, None]
        out.append(a + t * (b - a))
    return np.vstack(out)


def max_deviation(ents, all_pts, node_pts, node_r, tol):
    """Two-sided deviation between the fitted geometry and the centerlines.

    centerline -> geometry: every fitted centerline point (pixels right next to
    junctions and corners are excluded, as they were for fitting) to the nearest entity.
    geometry -> centerline: points along every entity to the nearest centerline
    point, again excluding the zones around junctions and corners.
    """
    fitted = np.vstack([e.pts for e in ents if len(e.pts)])
    d1 = float(_to_nearest_entity(ents, fitted).max())
    tree = cKDTree(all_pts)
    samples = np.vstack([_densify(sample(e.geo), tol / 4) for e in ents])
    if len(node_pts):
        dn, _ = cKDTree(node_pts).query(samples)
        samples = samples[dn > node_r]
    d2 = float(tree.query(samples)[0].max()) if len(samples) else 0.0
    return max(d1, d2), d1, d2


def max_deviation_all(ents, centerline_pts):
    """Every centerline point, including the junction zones, to the nearest entity."""
    if not len(centerline_pts) or not ents:
        return 0.0
    return float(_to_nearest_entity(ents, centerline_pts).max())


def counts(ents):
    out = {}
    for e in ents:
        out[e.kind] = out.get(e.kind, 0) + 1
    return dict(sorted(out.items()))


def _xy(p):
    return [float(p[0]), float(p[1])]


def entity_json(e, i):
    g = e.geo
    base = {"id": f"e{i}", "type": e.kind, "layer": LAYER}
    if isinstance(g, Line):
        base.update(start=_xy(g.p0), end=_xy(g.p1))
    elif isinstance(g, Arc):
        sa, ea = arc_angles_deg(g)
        base.update(center=_xy(g.c), radius=float(g.r), startAngle=sa, endAngle=ea)
    elif isinstance(g, Circle):
        base.update(center=_xy(g.c), radius=float(g.r))
    elif isinstance(g, Spline):
        base.update(degree=int(g.degree), controlPoints=[_xy(p) for p in g.ctrl],
                    knots=[float(k) for k in g.knots])
    return base


def svg_matrix(tr):
    """SVG matrix(a b c d e f) that maps drawing inches to image coordinates whose
    origin is the top-left corner of the image (pixel i covers i..i+1), Y down.
    tr is the report's pixelTransform, which maps to pixel centres."""
    return [1 / tr["sx"], 0.0, 0.0, -1 / tr["sy"],
            tr["dx"] / tr["sx"] + tr["x0"] + 0.5,
            tr["y1"] - tr["dy"] / tr["sy"] + 0.5]
