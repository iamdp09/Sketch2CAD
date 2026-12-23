"""Pipeline step 7: join endpoints, merge collinear walls across junctions, remove
duplicates, and recompute corners by intersecting neighbouring shapes.

Every entity end carries an attachment key: a graph node ("n12"), a smooth join
between two pieces of one segment ("j3_1"), the seam of a closed loop ("loop4"),
or None for nothing. Ends that share a key are joined at one computed point.
"""

import numpy as np

from .fit import Arc, Ent, Line, Spline, fit_line
from .geom import endpoints, intersections, primitive, unit

MERGE_ANGLE_DEG = 5.0


def _key_index(ents):
    idx = {}
    for e in ents:
        for i, k in enumerate(e.ends):
            if k is not None:
                idx.setdefault(k, []).append((e, i))
    return idx


def _oriented_pts(e, end_at_key, toward_key):
    """Points of e ordered so the end at the key comes last (toward_key) or first."""
    pts = e.pts if end_at_key == 1 else e.pts[::-1]
    return pts if toward_key else pts[::-1]


def merge_collinear(ents, tol):
    """Merge pairs of lines that continue straight through a shared key (T and X junctions)."""
    changed = True
    while changed:
        changed = False
        for key, ends in _key_index(ents).items():
            lines = [(e, i) for e, i in ends if isinstance(e.geo, Line)]
            for a in range(len(lines)):
                for b in range(a + 1, len(lines)):
                    (A, ia), (B, ib) = lines[a], lines[b]
                    if A is B:
                        continue
                    da = unit(A.geo.p1 - A.geo.p0)
                    db = unit(B.geo.p1 - B.geo.p0)
                    if np.degrees(np.arccos(min(1.0, abs(float(da @ db))))) > MERGE_ANGLE_DEG:
                        continue
                    # the two lines must leave the key in opposite directions
                    out_a = -da if ia == 1 else da
                    out_b = -db if ib == 1 else db
                    if out_a @ out_b > 0:
                        continue
                    P = np.vstack([_oriented_pts(A, ia, True), _oriented_pts(B, ib, False)])
                    line, dev = fit_line(P)
                    if dev > tol:
                        continue
                    merged = Ent(line, P, [A.ends[1 - ia], B.ends[1 - ib]],
                                 A.through | B.through | {key})
                    ents.remove(A)
                    ents.remove(B)
                    ents.append(merged)
                    changed = True
                    break
                if changed:
                    break
            if changed:
                break
    return ents


def _nearest(cands, ref, dmax):
    best, bd = None, dmax
    for c in cands:
        d = np.linalg.norm(c - ref)
        if d <= bd:
            best, bd = c, d
    return best


def _pair_point(A, ia, B, ib, ref, dmax):
    """Shared point for end ia of A and end ib of B."""
    pa, pb = primitive(A.geo), primitive(B.geo)
    qa, qb = endpoints(A.geo)[ia], endpoints(B.geo)[ib]
    if ref is None:
        ref = (qa + qb) / 2
    q = _nearest(intersections(pa, pb), ref, dmax)
    if q is not None:
        return q
    # no usable intersection (tangent, parallel or a spline): fall back
    for (P, Pend), (O, Oend) in (((pa, qa), (pb, qb)), ((pb, qb), (pa, qa))):
        if P is not None and P[0] == "line":
            p, d = P[1], P[2]
            if O is not None and O[0] == "circle":
                c, r = O[1], O[2]
                foot = p + ((c - p) @ d) * d
                q = c + r * unit(foot - c)
            else:
                q = p + ((Oend - p) @ d) * d
            if np.linalg.norm(q - ref) <= dmax:
                return q
    return (qa + qb) / 2


def _ls_point(ends, ref):
    """Least-squares meeting point of several lines; mean of endpoints otherwise."""
    M = np.zeros((2, 2))
    v = np.zeros(2)
    nlines = 0
    for e, i in ends:
        if isinstance(e.geo, Line):
            d = unit(e.geo.p1 - e.geo.p0)
            proj = np.eye(2) - np.outer(d, d)
            M += proj
            v += proj @ e.geo.p0
            nlines += 1
    if nlines >= 2 and abs(np.linalg.det(M)) > 1e-9:
        return np.linalg.solve(M, v)
    return np.mean([endpoints(e.geo)[i] for e, i in ends], axis=0)


def join(ents, key_pos, tol, node_radius):
    """Compute the meeting point for every attached end and move the ends there."""
    new_ends = {id(e): [None, None] for e in ents}
    through = {}
    for e in ents:
        for k in e.through:
            through.setdefault(k, []).append(e)
    node_dmax = 2 * node_radius + 3 * tol

    for key, ends in _key_index(ents).items():
        pos = key_pos.get(key)
        if key in through:
            for e, i in ends:
                best = None
                for t in through[key]:
                    cands = intersections(primitive(e.geo), primitive(t.geo))
                    ref = pos if pos is not None else endpoints(e.geo)[i]
                    q = _nearest(cands, ref, node_dmax)
                    if q is None:
                        tp = primitive(t.geo)
                        qe = endpoints(e.geo)[i]
                        q = tp[1] + ((qe - tp[1]) @ tp[2]) * tp[2]
                    if best is None or np.linalg.norm(q - ref) < np.linalg.norm(best - ref):
                        best = q
                new_ends[id(e)][i] = best
            continue
        if len(ends) == 1:
            continue
        if len(ends) == 2:
            (A, ia), (B, ib) = ends
            if A is B:                       # seam of a closed single-entity loop
                q = np.mean(endpoints(A.geo), axis=0)
            else:
                qa, qb = endpoints(A.geo)[ia], endpoints(B.geo)[ib]
                dmax = node_dmax if pos is not None else 3 * tol + np.linalg.norm(qa - qb)
                q = _pair_point(A, ia, B, ib, pos, dmax)
            new_ends[id(A)][ia] = q
            new_ends[id(B)][ib] = q
            continue
        q = _ls_point(ends, pos)
        for e, i in ends:
            new_ends[id(e)][i] = q

    out = []
    for e in ents:
        g = _apply(e.geo, *new_ends[id(e)])
        if g is not None:
            e.geo = g
            out.append(e)
    return out


def _circle3(a, m, b):
    ax, ay = a
    bx, by = m
    cx, cy = b
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-12:
        return None
    ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay)
          + (cx * cx + cy * cy) * (ay - by)) / d
    uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx)
          + (cx * cx + cy * cy) * (bx - ax)) / d
    c = np.array([ux, uy])
    return c, float(np.linalg.norm(a - c))


def _apply(geo, q0, q1):
    if isinstance(geo, Line):
        p0 = geo.p0 if q0 is None else np.asarray(q0, float)
        p1 = geo.p1 if q1 is None else np.asarray(q1, float)
        if np.linalg.norm(p1 - p0) < 1e-9:
            return None
        return Line(p0, p1)
    if isinstance(geo, Arc):
        proj = lambda p: geo.c + geo.r * unit(p - geo.c)
        p0 = proj(geo.p0) if q0 is None else np.asarray(q0, float)
        p1 = proj(geo.p1) if q1 is None else np.asarray(q1, float)
        on = lambda p: abs(np.linalg.norm(p - geo.c) - geo.r) <= 1e-7 * (1 + geo.r)
        if on(p0) and on(p1):
            return Arc(geo.c, geo.r, p0, p1, geo.ccw)
        m = geo.mid()
        c3 = _circle3(p0, m, p1)
        if c3 is None or not (0.8 < c3[1] / geo.r < 1.25):
            # the ends moved too far for a sane refit: keep the circle, project the
            # ends onto it (this may leave a small gap, reported as open ends)
            return Arc(geo.c, geo.r, proj(p0), proj(p1), geo.ccw)
        cross = (m - p0)[0] * (p1 - m)[1] - (m - p0)[1] * (p1 - m)[0]
        return Arc(c3[0], c3[1], p0, p1, cross > 0)
    if isinstance(geo, Spline):
        ctrl = geo.ctrl.copy()
        if q0 is not None:
            ctrl[0] = q0
        if q1 is not None:
            ctrl[-1] = q1
        return Spline(geo.degree, ctrl, geo.knots)
    return geo


def remove_duplicates(ents, tol):
    eps = tol * 0.1
    out = []
    for e in ents:
        dup = False
        for o in out:
            if type(o.geo) is not type(e.geo) or isinstance(e.geo, Spline):
                continue
            if isinstance(e.geo, Line):
                a = (np.linalg.norm(e.geo.p0 - o.geo.p0) < eps and np.linalg.norm(e.geo.p1 - o.geo.p1) < eps)
                b = (np.linalg.norm(e.geo.p0 - o.geo.p1) < eps and np.linalg.norm(e.geo.p1 - o.geo.p0) < eps)
                dup = a or b
            else:
                same_c = np.linalg.norm(e.geo.c - o.geo.c) < eps and abs(e.geo.r - o.geo.r) < eps
                if isinstance(e.geo, Arc):
                    s1 = {tuple(np.round(e.geo.p0 / eps)), tuple(np.round(e.geo.p1 / eps))}
                    s2 = {tuple(np.round(o.geo.p0 / eps)), tuple(np.round(o.geo.p1 / eps))}
                    dup = same_c and s1 == s2
                else:
                    dup = same_c
            if dup:
                break
        if not dup:
            out.append(e)
    return out


# ---------- tangent arcs at smooth joins ----------

def _is_smooth(key):
    return key is not None and (key.startswith("j") or key.startswith("loop"))


def _tangent_circle(pts, lines):
    """Best circle through pts that is tangent to 1 or 2 lines (p, d unit).

    Returns (center, radius, max deviation) or None."""
    from scipy.optimize import least_squares

    from .fit import fit_circle

    m = pts.mean(axis=0)
    normals = []
    for p, d in lines:
        n = np.array([-d[1], d[0]])
        if (m - p) @ n < 0:
            n = -n
        normals.append(n)

    def dev(c, r):
        return float(np.abs(np.linalg.norm(pts - c, axis=1) - r).max())

    fc = fit_circle(pts)
    if fc is None:
        return None
    c0, r0, _ = fc
    if len(lines) == 1:
        (p, d), n = lines[0], normals[0]
        sol = least_squares(lambda v: np.linalg.norm(pts - (p + v[0] * d + v[1] * n), axis=1) - v[1],
                            [(c0 - p) @ d, r0], method="lm").x
        c, r = p + sol[0] * d + sol[1] * n, abs(sol[1])
        return c, r, dev(c, r)
    (p1, d1), (p2, d2) = lines[:2]
    n1, n2 = normals[:2]
    if abs(d1[0] * d2[1] - d1[1] * d2[0]) < 1e-6:           # parallel: centre on the midline
        g = (p2 - p1) @ n1
        if g <= 0:
            return None
        r = g / 2
        base = p1 + r * n1
        sol = least_squares(lambda v: np.linalg.norm(pts - (base + v[0] * d1), axis=1) - r,
                            [(c0 - base) @ d1], method="lm").x
        c = base + sol[0] * d1
        return c, r, dev(c, r)
    X = intersections(("line", p1, d1), ("line", p2, d2))[0]
    b = n1 + n2
    if np.linalg.norm(b) < 1e-9:
        return None
    b = unit(b)
    k = b @ n1
    sol = least_squares(lambda v: np.linalg.norm(pts - (X + v[0] * b), axis=1) - v[0] * k,
                        [max((c0 - X) @ b, 1e-6)], method="lm").x
    c, r = X + sol[0] * b, abs(sol[0] * k)
    return c, r, dev(c, r)


def tangent_arcs(ents, tol):
    """Make arcs tangent to the lines they meet at smooth joins, if that still fits."""
    idx = _key_index(ents)
    for e in ents:
        if not isinstance(e.geo, Arc):
            continue
        lines, which = [], []
        for i, k in enumerate(e.ends):
            if not _is_smooth(k):
                continue
            for o, _ in idx.get(k, []):
                if o is not e and isinstance(o.geo, Line):
                    lines.append((o.geo.p0, unit(o.geo.p1 - o.geo.p0)))
                    which.append(i)
        if not lines or len(lines) > 2:
            continue
        res = _tangent_circle(e.pts, lines)
        if res is None or res[2] > tol:
            continue
        c, r, _ = res
        g = e.geo
        new = [c + r * unit(g.p0 - c), c + r * unit(g.p1 - c)]
        for (p, d), i in zip(lines, which):
            foot = p + ((c - p) @ d) * d
            new[i] = c + r * unit(foot - c)
        e.geo = Arc(c, r, new[0], new[1], g.ccw)
    return ents


# ---------- arcs that are really circles ----------

def close_arcs(ents, tol, ink):
    """Turn an arc into a full circle when it covers most of the circle and the
    missing part is drawn too (e.g. a circle touching a line: the shared stretch of
    ink was assigned to the line, leaving the circle as an open arc)."""
    from .fit import Circle, fit_circle

    for e in ents:
        g = e.geo
        if not isinstance(g, Arc) or g.sweep() < np.radians(270):
            continue
        fc = fit_circle(e.pts)
        if fc is None or fc[2] > tol:
            continue
        c, r, _ = fc
        a0, _ = g.angles()
        sw = g.sweep()
        gap = 2 * np.pi - sw
        t = a0 + (1 if g.ccw else -1) * (sw + np.linspace(0, gap, max(16, int(np.degrees(gap) * 2))))
        P = c + r * np.column_stack([np.cos(t), np.sin(t)])
        if ink(P).mean() >= 0.95:
            e.geo = Circle(c, r)
            e.ends = [None, None]
    return ents
