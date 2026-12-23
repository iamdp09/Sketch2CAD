"""Pipeline step 8 (optional): snap near-horizontal/vertical lines, merge similar radii.

This changes the carrier shapes only; the caller re-runs the cleanup join so the
corners are recomputed by intersection afterwards.
"""

import numpy as np

from .fit import Arc, Circle, Line
from .geom import distances


def _ok(e, g, tol):
    return not len(e.pts) or float(distances(g, e.pts).max()) <= tol

SNAP_DEG = 1.0


def snap_lines(ents, tol):
    for e in ents:
        g = e.geo
        if not isinstance(g, Line):
            continue
        d = g.p1 - g.p0
        ang = np.degrees(np.arctan2(d[1], d[0])) % 180.0
        m = e.pts.mean(axis=0)
        new = None
        if min(ang, 180.0 - ang) <= SNAP_DEG:
            new = Line(np.array([g.p0[0], m[1]]), np.array([g.p1[0], m[1]]))
        elif abs(ang - 90.0) <= SNAP_DEG:
            new = Line(np.array([m[0], g.p0[1]]), np.array([m[0], g.p1[1]]))
        if new is not None and _ok(e, new, tol):   # never snap a line off its stroke
            e.geo = new
    return ents


def merge_radii(ents, tol):
    round_ents = sorted((e for e in ents if isinstance(e.geo, (Arc, Circle))), key=lambda e: e.geo.r)
    groups, cur = [], []
    for e in round_ents:
        if cur and e.geo.r - cur[0].geo.r > tol:
            groups.append(cur)
            cur = []
        cur.append(e)
    if cur:
        groups.append(cur)
    for grp in groups:
        if len(grp) < 2:
            continue
        r = float(np.mean([e.geo.r for e in grp]))
        for e in grp:
            g = e.geo
            if isinstance(g, Circle):
                new = Circle(g.c, r)
            else:
                u0 = (g.p0 - g.c) / np.linalg.norm(g.p0 - g.c)
                u1 = (g.p1 - g.c) / np.linalg.norm(g.p1 - g.c)
                new = Arc(g.c, r, g.c + r * u0, g.c + r * u1, g.ccw)
            if _ok(e, new, tol):                      # only where it still fits
                e.geo = new
    return ents
