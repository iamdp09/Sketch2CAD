"""Exact final size: scale the finished drawing by the small remaining correction
so its width and height match the request (to 1e-6 inch when possible), without
breaking arcs or joins.

Lines and splines are transformed exactly (splines through their control points).
An arc is rebuilt through its transformed start, middle and end points, so its
ends stay exactly where the neighbouring ends go. A circle keeps its shape with
radius r * sqrt(kx * ky). An end that touched the inside of an arc or circle (a T
join) is moved onto that shape's scaled version afterwards; ends on lines and
splines stay on them because those map exactly.
"""

import numpy as np
from scipy.spatial import cKDTree

from .cleanup import _apply, _circle3
from .fit import Arc, Circle, Line, Spline
from .geom import endpoints, nearest_point
from .validate import CONNECT_EPS, overall_extents


def _scale_geo(g, f):
    if isinstance(g, Line):
        return Line(f(g.p0), f(g.p1))
    if isinstance(g, Spline):
        return Spline(g.degree, f(g.ctrl), g.knots)
    if isinstance(g, Circle):
        return g          # handled by the caller (needs kx, ky)
    if isinstance(g, Arc):
        a, m, b = f(g.p0), f(g.mid()), f(g.p1)
        c3 = _circle3(a, m, b)
        if c3 is None:
            return Line(a, b)
        cross = (m - a)[0] * (b - m)[1] - (m - a)[1] * (b - m)[0]
        return Arc(c3[0], c3[1], a, b, cross > 0)
    return g


def _line_circle(line, circ, q, fallback):
    """Point where the line (extended) meets the circle of circ, nearest q."""
    d = line.p1 - line.p0
    d = d / np.linalg.norm(d)
    f = q - circ.c
    b = f @ d
    disc = b * b - (f @ f - circ.r ** 2)
    if disc < 0:
        return fallback
    ts = np.array([-b - np.sqrt(disc), -b + np.sqrt(disc)])
    t = ts[np.argmin(np.abs(ts))]
    if abs(t) > 1e-3:
        return fallback
    return q + t * d


def _contacts(ents):
    """Groups of coincident ends, each with the entity whose inside they touch."""
    ends = [(e, i, np.asarray(q, float)) for e in ents if endpoints(e.geo) is not None
            for i, q in enumerate(endpoints(e.geo))]
    if not ends:
        return []
    tree = cKDTree(np.array([q for _, _, q in ends]))
    seen, groups = set(), []
    for k, (e, i, q) in enumerate(ends):
        if k in seen:
            continue
        members = tree.query_ball_point(q, CONNECT_EPS)
        seen.update(members)
        group = [(ends[j][0], ends[j][1]) for j in members]
        inside = [t for t in ents if all(t is not g for g, _ in group)
                  and np.linalg.norm(nearest_point(t.geo, q) - q) <= CONNECT_EPS]
        # lines and splines map exactly under the scale, so an end lying on one
        # stays on it; only an end that touches an arc or circle alone needs moving
        if inside and not any(isinstance(t.geo, (Line, Spline)) for t in inside):
            groups.append((group, inside[0]))
    return groups


def exact_size(ents, mode, width, height, iters=8):
    """Scale ents in place. Returns (ax, bx, ay, by): final = a * before + b per axis."""
    ax, bx, ay, by = 1.0, 0.0, 1.0, 0.0
    for _ in range(iters):
        x0, y0, x1, y1 = overall_extents(ents)
        gw, gh = x1 - x0, y1 - y0
        if mode == "stretch":
            kx, ky = width / gw, height / gh
        elif mode == "width":
            kx = ky = width / gw
        else:
            kx = ky = height / gh
        if abs(kx - 1) < 1e-10 and abs(ky - 1) < 1e-10:
            break
        contacts = _contacts(ents)
        f = lambda P: np.column_stack([x0 + kx * (np.atleast_2d(P)[:, 0] - x0),
                                       y0 + ky * (np.atleast_2d(P)[:, 1] - y0)]).reshape(np.shape(P))
        for e in ents:
            if isinstance(e.geo, Circle):
                e.geo = Circle(f(e.geo.c), e.geo.r * float(np.sqrt(kx * ky)))
            else:
                e.geo = _scale_geo(e.geo, f)
            e.pts = f(e.pts) if len(e.pts) else e.pts
        for group, target in contacts:
            q = endpoints(group[0][0].geo)[group[0][1]]
            qn = nearest_point(target.geo, q)
            # a line end slides along its own line onto the circle, so whatever
            # touches the line elsewhere stays on it
            line = next((e for e, _ in group if isinstance(e.geo, Line)), None)
            if line is not None:
                qn = _line_circle(line.geo, target.geo, q, qn)
            for e, i in group:
                g = _apply(e.geo, qn if i == 0 else None, qn if i == 1 else None)
                if g is not None:
                    e.geo = g
        ax, bx = kx * ax, kx * bx + x0 * (1 - kx)
        ay, by = ky * ay, ky * by + y0 * (1 - ky)
    return ax, bx, ay, by
