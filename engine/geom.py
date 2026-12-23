"""Geometry helpers: intersections, distances, sampling, extents (inches)."""

import numpy as np
from scipy.interpolate import BSpline, PPoly
from scipy.spatial import cKDTree

from .fit import Arc, Circle, Line, Spline

TWO_PI = 2 * np.pi


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-15 else v


def endpoints(geo):
    if isinstance(geo, (Line, Arc)):
        return geo.p0, geo.p1
    if isinstance(geo, Spline):
        return geo.ctrl[0], geo.ctrl[-1]
    return None


def primitive(geo):
    """Infinite carrier of a shape: ('line', point, dir) or ('circle', center, r)."""
    if isinstance(geo, Line):
        return ("line", geo.p0, unit(geo.p1 - geo.p0))
    if isinstance(geo, (Arc, Circle)):
        return ("circle", geo.c, geo.r)
    return None


def intersections(a, b):
    if a is None or b is None:
        return []
    if a[0] == "circle" and b[0] == "line":
        a, b = b, a
    if a[0] == "line" and b[0] == "line":
        p, d = a[1], a[2]
        q, e = b[1], b[2]
        den = d[0] * e[1] - d[1] * e[0]
        if abs(den) < 1e-9:
            return []
        t = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / den
        return [p + t * d]
    if a[0] == "line" and b[0] == "circle":
        p, d = a[1], a[2]
        c, r = b[1], b[2]
        f = p - c
        bb = f @ d
        disc = bb * bb - (f @ f - r * r)
        if disc < 0:
            return []
        s = np.sqrt(disc)
        return [p + (-bb - s) * d, p + (-bb + s) * d]
    c1, r1 = a[1], a[2]
    c2, r2 = b[1], b[2]
    dvec = c2 - c1
    d = np.linalg.norm(dvec)
    if d < 1e-12 or d > r1 + r2 or d < abs(r1 - r2):
        return []
    x = (d * d + r1 * r1 - r2 * r2) / (2 * d)
    h = np.sqrt(max(r1 * r1 - x * x, 0.0))
    m = c1 + x * dvec / d
    perp = np.array([-dvec[1], dvec[0]]) / d
    return [m + h * perp, m - h * perp]


def spline_eval(geo, n=None):
    k = geo.degree
    t = geo.knots
    if n is None:
        n = max(400, 60 * len(geo.ctrl))
    u = np.linspace(t[k], t[-k - 1], n)
    return BSpline(t, geo.ctrl, k)(u)


def arc_angles_deg(geo):
    """Start/end angles in degrees, counter-clockwise, as DXF expects."""
    a0, a1 = geo.angles()
    if not geo.ccw:
        a0, a1 = a1, a0
    return float(np.degrees(a0) % 360), float(np.degrees(a1) % 360)


def sample(geo, step=None):
    """Polyline approximation for drawing and extents."""
    if isinstance(geo, Line):
        return np.array([geo.p0, geo.p1])
    if isinstance(geo, Circle):
        t = np.linspace(0, TWO_PI, 361)
        return geo.c + geo.r * np.column_stack([np.cos(t), np.sin(t)])
    if isinstance(geo, Arc):
        a0, _ = geo.angles()
        sw = geo.sweep()
        n = max(8, int(np.degrees(sw)) + 1)
        t = a0 + (1 if geo.ccw else -1) * np.linspace(0, sw, n)
        return geo.c + geo.r * np.column_stack([np.cos(t), np.sin(t)])
    return spline_eval(geo)


def extents(geo):
    if isinstance(geo, Line):
        P = np.array([geo.p0, geo.p1])
    elif isinstance(geo, Circle):
        return (geo.c[0] - geo.r, geo.c[1] - geo.r, geo.c[0] + geo.r, geo.c[1] + geo.r)
    elif isinstance(geo, Arc):
        pts = [geo.p0, geo.p1]
        a0, _ = geo.angles()
        sw = geo.sweep()
        for q in range(8):
            ang = q * np.pi / 2
            rel = ((ang - a0) if geo.ccw else (a0 - ang)) % TWO_PI
            if rel <= sw:
                pts.append(geo.c + geo.r * np.array([np.cos(ang), np.sin(ang)]))
        P = np.array(pts)
    else:
        P = spline_extreme_points(geo.ctrl, geo.knots, geo.degree)
    return (P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max())


def spline_extreme_points(ctrl, knots, degree):
    """Exact candidates for spline extents: ends plus every zero of dx/du and dy/du."""
    ctrl = np.asarray(ctrl, float)
    t = np.asarray(knots, float)
    k = int(degree)
    spl = BSpline(t, ctrl, k)
    u0, u1 = t[k], t[-k - 1]
    us = [u0, u1]
    for dim in range(2):
        pp = PPoly.from_spline((t, ctrl[:, dim], k)).derivative()
        r = pp.roots(extrapolate=False)
        us.extend(r[(r >= u0) & (r <= u1)])
    return spl(np.array(us))


def distances(geo, P):
    """Distance from each point in P to the shape."""
    if len(P) == 0:
        return np.zeros(0)
    if isinstance(geo, Line):
        a, b = geo.p0, geo.p1
        ab = b - a
        L2 = ab @ ab
        t = np.zeros(len(P)) if L2 < 1e-24 else np.clip((P - a) @ ab / L2, 0, 1)
        return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)
    if isinstance(geo, Circle):
        return np.abs(np.linalg.norm(P - geo.c, axis=1) - geo.r)
    if isinstance(geo, Arc):
        a0, _ = geo.angles()
        sw = geo.sweep()
        ang = np.arctan2(P[:, 1] - geo.c[1], P[:, 0] - geo.c[0])
        rel = ((ang - a0) if geo.ccw else (a0 - ang)) % TWO_PI
        on = np.abs(np.linalg.norm(P - geo.c, axis=1) - geo.r)
        ends = np.minimum(np.linalg.norm(P - geo.p0, axis=1), np.linalg.norm(P - geo.p1, axis=1))
        return np.where(rel <= sw, on, ends)
    # spline: nearest point on a dense polyline
    S = spline_eval(geo, n=max(2000, 200 * len(geo.ctrl)))
    tree = cKDTree(S)
    _, idx = tree.query(P)
    best = np.full(len(P), np.inf)
    for off in (-1, 0):
        i0 = np.clip(idx + off, 0, len(S) - 2)
        a, b = S[i0], S[i0 + 1]
        ab = b - a
        L2 = np.maximum((ab * ab).sum(1), 1e-24)
        t = np.clip(((P - a) * ab).sum(1) / L2, 0, 1)
        best = np.minimum(best, np.linalg.norm(P - (a + t[:, None] * ab), axis=1))
    return best


def nearest_point(geo, q):
    """Exact nearest point on a finite shape (line segment, arc, circle, spline)."""
    q = np.asarray(q, float)
    if isinstance(geo, Line):
        ab = geo.p1 - geo.p0
        L2 = ab @ ab
        t = 0.0 if L2 < 1e-24 else float(np.clip((q - geo.p0) @ ab / L2, 0, 1))
        return geo.p0 + t * ab
    if isinstance(geo, Circle):
        return geo.c + geo.r * unit(q - geo.c)
    if isinstance(geo, Arc):
        a0, _ = geo.angles()
        ang = np.arctan2(q[1] - geo.c[1], q[0] - geo.c[0])
        rel = ((ang - a0) if geo.ccw else (a0 - ang)) % TWO_PI
        if rel <= geo.sweep():
            return geo.c + geo.r * unit(q - geo.c)
        return geo.p0 if np.linalg.norm(q - geo.p0) <= np.linalg.norm(q - geo.p1) else geo.p1
    from scipy.optimize import minimize_scalar
    k, t = geo.degree, geo.knots
    spl = BSpline(t, geo.ctrl, k)
    u = np.linspace(t[k], t[-k - 1], max(2000, 200 * len(geo.ctrl)))
    S = spl(u)
    i = int(np.argmin(np.linalg.norm(S - q, axis=1)))
    lo, hi = u[max(i - 1, 0)], u[min(i + 1, len(u) - 1)]
    res = minimize_scalar(lambda v: float(np.sum((spl(v) - q) ** 2)), bounds=(lo, hi),
                          method="bounded", options={"xatol": 1e-13})
    return spl(res.x)


def end_direction(geo, i):
    """Unit tangent at end i, pointing from that end into the shape."""
    if isinstance(geo, Line):
        return unit(geo.p1 - geo.p0) if i == 0 else unit(geo.p0 - geo.p1)
    if isinstance(geo, Arc):
        p = geo.p0 if i == 0 else geo.p1
        rad = p - geo.c
        travel = unit(np.array([-rad[1], rad[0]]))      # counter-clockwise tangent
        if not geo.ccw:
            travel = -travel
        return travel if i == 0 else -travel
    if isinstance(geo, Spline):
        c = geo.ctrl
        return unit(c[1] - c[0]) if i == 0 else unit(c[-2] - c[-1])
    return np.zeros(2)
