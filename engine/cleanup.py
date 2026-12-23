"""Pipeline step 7: join endpoints, merge collinear walls across junctions, remove
duplicates, and recompute corners by intersecting neighbouring shapes.

Every entity end carries an attachment key: a graph node ("n12"), a smooth join
between two pieces of one segment ("j3_1"), the seam of a closed loop ("loop4"),
or None for nothing. Ends that share a key are joined at one computed point.
"""

import numpy as np

from .fit import Arc, Ent, Line, Spline, fit_line
from .geom import (distances, end_direction, endpoints, intersections, nearest_point,
                   primitive, unit)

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


def _project(prim, q):
    """Nearest point to q on an infinite carrier (line or circle)."""
    if prim is None:
        return None
    if prim[0] == "line":
        p, d = prim[1], prim[2]
        return p + ((q - p) @ d) * d
    c, r = prim[1], prim[2]
    return c + r * unit(q - c)


_INK = {"check": None}    # set by join(): q -> True if q lies on the drawn ink


def _on_ink_shape(g, tol):
    """Every point of a (moved) shape must lie on the ink, so an end extended
    along a tight arc cannot curl off the drawing."""
    check = _INK["check"]
    if check is None or g is None:
        return True
    from .geom import sample
    P = sample(g)
    out = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / tol)))
        out.append(a + np.linspace(0, 1, n + 1)[1:, None] * (b - a))
    return check(np.vstack(out))


def _within(e, g, tol, others=()):
    """True if g (the moved shape of e) still fits e's centerline points within tol
    and has not swung round. Points that a neighbouring shape at the same join
    already covers within tol are not held against g (at a smooth join the
    split between two pieces' points is arbitrary)."""
    if g is None:
        return False
    if len(e.pts):
        d = distances(g, e.pts)
        bad = d > tol
        if bad.any():
            if not others:
                return False
            near = np.zeros(int(bad.sum()), bool)
            for o in others:
                if o is not None:
                    near |= distances(o, e.pts[bad]) <= tol
            if not near.all():
                return False
    if isinstance(g, Arc) and isinstance(e.geo, Arc):
        if abs(g.sweep() - e.geo.sweep()) * e.geo.r > 4 * tol + 0.5 * np.linalg.norm(
                e.geo.p1 - e.geo.p0):
            return False
    if g is not e.geo and not _on_ink_shape(g, tol):
        return False
    return True


def _refit(e, q0, q1):
    """Refit e to its own points with its ends pinned at q0 / q1 (None = free)."""
    from scipy.interpolate import BSpline as _BS
    from scipy.optimize import least_squares

    g, P = e.geo, e.pts
    if len(P) < 3 or (q0 is None and q1 is None):
        return _apply(g, q0, q1)
    if isinstance(g, Line):
        if q0 is not None and q1 is not None:
            return _apply(g, q0, q1)
        Q = np.asarray(q0 if q0 is not None else q1, float)
        _, _, vt = np.linalg.svd(P - Q, full_matrices=False)
        d = vt[0]
        if d @ (g.p1 - g.p0) < 0:
            d = -d
        if q0 is not None:
            return Line(Q, Q + ((g.p1 - Q) @ d) * d)
        return Line(Q + ((g.p0 - Q) @ d) * d, Q)
    if isinstance(g, Arc):
        m = g.mid()
        if q0 is not None and q1 is not None:
            a, b = np.asarray(q0, float), np.asarray(q1, float)
            mid = (a + b) / 2
            n = unit(np.array([-(b - a)[1], (b - a)[0]]))
            res = lambda v: np.linalg.norm(P - (mid + v[0] * n), axis=1) - np.linalg.norm(a - (mid + v[0] * n))
            t = least_squares(res, [(g.c - mid) @ n], method="lm").x[0]
            c = mid + t * n
        else:
            Q = np.asarray(q0 if q0 is not None else q1, float)
            res = lambda v: np.linalg.norm(P - v, axis=1) - np.linalg.norm(Q - v)
            c = least_squares(res, g.c, method="lm").x
        r = float(np.linalg.norm((q0 if q0 is not None else q1) - c))
        proj = lambda p: c + r * unit(p - c)
        p0 = np.asarray(q0, float) if q0 is not None else proj(g.p0)
        p1 = np.asarray(q1, float) if q1 is not None else proj(g.p1)
        mm = proj(m)
        cross = (mm - p0)[0] * (p1 - mm)[1] - (mm - p0)[1] * (p1 - mm)[0]
        return Arc(c, r, p0, p1, cross > 0)
    if isinstance(g, Spline):
        k, t = g.degree, g.knots
        dd = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        if dd[-1] <= 0:
            return _apply(g, q0, q1)
        u = t[k] + (t[-k - 1] - t[k]) * dd / dd[-1]
        B = _BS.design_matrix(u, t, k).toarray()
        c = g.ctrl.copy()
        fixed = np.zeros(len(c), bool)
        if q0 is not None:
            c[0], fixed[0] = q0, True
        if q1 is not None:
            c[-1], fixed[-1] = q1, True
        rhs = P - B[:, fixed] @ c[fixed]
        sol, *_ = np.linalg.lstsq(B[:, ~fixed], rhs, rcond=None)
        c[~fixed] = sol
        return Spline(k, c, t)
    return _apply(g, q0, q1)


def _moved(e, i, q, others=(), tol=None):
    """Shape of e with end i at q: a rigid move if that still fits, else a refit."""
    q0, q1 = (q, None) if i == 0 else (None, q)
    g = _apply(e.geo, q0, q1)
    if tol is None or _within(e, g, tol, others):
        return g
    return _refit(e, q0, q1)


CONTINUE_DEG = 35.0   # two ends this close to opposite continue one stroke through a junction


def _pair(A, ia, B, ib, pos, dmax, tol, others=(), on_ink=None):
    """Meeting point for two ends, or None if no candidate keeps both within tol."""
    qa, qb = endpoints(A.geo)[ia], endpoints(B.geo)[ib]
    ref = pos if pos is not None else (qa + qb) / 2
    pa, pb = primitive(A.geo), primitive(B.geo)
    cands = sorted(intersections(pa, pb), key=lambda c: np.linalg.norm(c - ref))
    cands += [_pair_point(A, ia, B, ib, pos, dmax), _project(pb, qa), _project(pa, qb),
              (qa + qb) / 2]
    if pos is not None and on_ink is not None:
        cands.append(np.asarray(pos, float))        # the skeleton's own junction point
    for q in cands:
        if q is None or np.linalg.norm(q - qa) > dmax or np.linalg.norm(q - qb) > dmax:
            continue
        if on_ink is not None and not on_ink(q):    # e.g. a sharp corner on a rounded one
            continue
        ga = _moved(A, ia, q, [B.geo, *others], tol)
        gb = _moved(B, ib, q, [A.geo, *others], tol)
        if _within(A, ga, tol, [gb, *others]) and _within(B, gb, tol, [ga, *others]):
            return q
    return None


def _finalize(ents, new_ends, partners, tol):
    """Apply end moves: rigid if it fits, else refit with the ends pinned, else the
    best single move, else leave the shape alone."""
    final = {}
    for e in ents:
        q0, q1 = new_ends[id(e)]
        if q0 is None and q1 is None:
            final[id(e)] = e.geo
            continue
        others = [o.geo for o in partners.get(id(e), [])]
        for g in (_apply(e.geo, q0, q1), _refit(e, q0, q1),
                  _moved(e, 0, q0, others, tol) if q0 is not None else None,
                  _moved(e, 1, q1, others, tol) if q1 is not None else None):
            if g is not None and _within(e, g, tol, others):
                break
        else:
            g = e.geo
        final[id(e)] = g
    for e in ents:
        e.geo = final[id(e)]


def join(ents, key_pos, tol, node_radius, on_ink=None):
    """Join entity ends that share a key, in two phases.

    1. Pairs: two ends at a key, and at a 3+ way junction each pair of ends that
       continues one stroke through it (most nearly opposite tangents), meet at
       one point: the carriers' intersection, a tangent/projection fallback, an
       end projected onto the other shape, or the midpoint.
    2. Snaps: every other end at a junction (the branch of a T or Y, or an end
       whose pairing failed) is moved onto the final shape of the stroke it meets.

    A move is used only if every entity it touches still fits its own centerline
    within tol (rigidly moved, or refitted with its ends pinned). Ends that cannot
    be joined that way stay where they are and are reported as open ends.
    """
    _INK["check"] = on_ink
    try:
        return _join(ents, key_pos, tol, node_radius, on_ink)
    finally:
        _INK["check"] = None


def _join(ents, key_pos, tol, node_radius, on_ink):
    through = {}
    for e in ents:
        for k in e.through:
            through.setdefault(k, []).append(e)
    node_dmax = 2 * node_radius + 3 * tol
    new_ends = {id(e): [None, None] for e in ents}
    partners = {id(e): [] for e in ents}
    snaps = []                      # (entity, end index, candidate targets, ref point)

    for key, ends in _key_index(ents).items():
        pos = key_pos.get(key)
        group = [e for e, _ in ends] + through.get(key, [])
        for e, _ in ends:
            partners[id(e)] += [o for o in group if o is not e]
        if key in through:
            for e, i in ends:
                snaps.append((e, i, through[key], pos))
            continue
        if len(ends) == 1:
            continue
        if len(ends) == 2 and ends[0][0] is ends[1][0]:      # seam of a closed loop
            A = ends[0][0]
            q = np.mean(endpoints(A.geo), axis=0)
            g = _apply(A.geo, q, q)
            if _within(A, g, tol) or _within(A, _refit(A, q, q), tol):
                new_ends[id(A)] = [q, q]
            continue
        # pick continuation pairs, best first
        left = list(ends)
        while len(left) >= 2:
            best = None
            for a in range(len(left)):
                for b in range(a + 1, len(left)):
                    (A, ia), (B, ib) = left[a], left[b]
                    if A is B:
                        continue
                    da, db = end_direction(A.geo, ia), end_direction(B.geo, ib)
                    ang = np.degrees(np.arccos(np.clip(-(da @ db), -1, 1)))
                    if best is None or ang < best[0]:
                        best = (ang, a, b)
            if best is None or (len(ends) > 2 and best[0] > CONTINUE_DEG):
                break
            _, a, b = best
            (A, ia), (B, ib) = left[a], left[b]
            dmax = node_dmax if pos is not None else 3 * tol + np.linalg.norm(
                endpoints(A.geo)[ia] - endpoints(B.geo)[ib])
            others = [o.geo for o, _ in ends if o is not A and o is not B]
            q = _pair(A, ia, B, ib, pos, dmax, tol, others, on_ink)
            if q is None:
                break
            new_ends[id(A)][ia] = q
            new_ends[id(B)][ib] = q
            left = [x for k, x in enumerate(left) if k not in (a, b)]
        paired = [e for e, _ in ends if not any(e is x for x, _ in left)]
        for e, i in left:
            targets = [o for o in paired if o is not e] or [o for o, _ in ends if o is not e]
            if targets:
                snaps.append((e, i, targets, pos))

    _finalize(ents, new_ends, partners, tol)

    # phase 2: snap the remaining ends onto the final shapes they meet
    snap_ends = {id(e): [None, None] for e in ents}
    for e, i, targets, pos in snaps:
        qe = endpoints(e.geo)[i]
        ref = pos if pos is not None else qe
        cands = []
        for t in targets:
            cands += [(c, t) for c in sorted(intersections(primitive(e.geo), primitive(t.geo)),
                                             key=lambda c: np.linalg.norm(c - ref))]
            cands.append((nearest_point(t.geo, qe), t))
            if pos is not None:
                cands.append((nearest_point(t.geo, pos), t))
        for q, t in cands:
            if np.linalg.norm(q - qe) > node_dmax or np.linalg.norm(q - ref) > node_dmax:
                continue
            if on_ink is not None and not on_ink(q):
                continue
            if np.linalg.norm(nearest_point(t.geo, q) - q) > 1e-9:   # must lie on t
                continue
            others = [o.geo for o in targets]
            if _within(e, _moved(e, i, q, others, tol), tol, others):
                snap_ends[id(e)][i] = q
                break
    _finalize(ents, snap_ends, partners, tol)
    ents = [e for e in ents if e.geo is not None]
    _repair(ents, through, key_pos, node_dmax, tol, on_ink)
    return ents


def _touches(e, i, others):
    q = endpoints(e.geo)[i]
    return any(np.linalg.norm(nearest_point(o.geo, q) - q) <= 1e-9 for o in others)


def _repair(ents, through, key_pos, dmax, tol, on_ink=None, passes=2):
    """Phase 3: one entity at a time, move each end that is still open onto the
    final shape of an entity it meets at its key, keeping its other end pinned
    where it is. The target does not move, so the connection is exact."""
    for _ in range(passes):
        changed = False
        idx = _key_index(ents)
        for e in ents:
            ep = endpoints(e.geo)
            if ep is None:
                continue
            for i in (0, 1):
                key = e.ends[i]
                if key is None:
                    continue
                group = [o for o, _ in idx.get(key, []) if o is not e] + \
                    [o for o in through.get(key, []) if o is not e]
                if not group or _touches(e, i, group):
                    continue
                qe = endpoints(e.geo)[i]
                other = endpoints(e.geo)[1 - i]
                pos = key_pos.get(key)
                cands = []
                for o in group:
                    cands.append((np.linalg.norm(nearest_point(o.geo, qe) - qe), nearest_point(o.geo, qe), o))
                    oe = endpoints(o.geo)
                    if oe is not None:
                        for q in oe:
                            cands.append((np.linalg.norm(q - qe), q, o))
                    if pos is not None:
                        q = nearest_point(o.geo, pos)
                        cands.append((np.linalg.norm(q - qe), q, o))
                for d, q, o in sorted(cands, key=lambda c: c[0]):
                    if d > dmax:
                        break
                    if on_ink is not None and not on_ink(q):
                        continue
                    q0, q1 = (q, other) if i == 0 else (other, q)
                    others = [x.geo for x in group]
                    for g in (_apply(e.geo, q0, q1), _refit(e, q0, q1)):
                        if g is not None and _within(e, g, tol, others):
                            e.geo = g
                            changed = True
                            break
                    else:
                        continue
                    break
        if not changed:
            break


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
        lines, which, line_ends = [], [], []
        for i, k in enumerate(e.ends):
            if not _is_smooth(k):
                continue
            for o, oi in idx.get(k, []):
                if o is not e and isinstance(o.geo, Line):
                    lines.append((o.geo.p0, unit(o.geo.p1 - o.geo.p0)))
                    which.append(i)
                    line_ends.append((o, oi))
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
        cand = Arc(c, r, new[0], new[1], g.ccw)
        # moving the ends to the tangent points changes the arc's span: keep the
        # tangent version only if the arc still fits its own points (ink that the
        # neighbouring lines cover does not count against it)
        neighbours = [o.geo for k in e.ends if k is not None for o, _ in idx.get(k, []) if o is not e]
        for (o, oi), i in zip(line_ends, which):      # each line as the join will leave it
            neighbours.append(_apply(o.geo, new[i] if oi == 0 else None, new[i] if oi == 1 else None))
        if _within(e, cand, tol, neighbours):
            e.geo = cand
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


def undo_uncovered(ents, before, tol):
    """Safety net for a whole cleanup round: an entity whose own centerline points
    are no longer covered within tol (by itself or by the entities it meets) goes
    back to its shape from before the round, if that shape covers them."""
    idx = _key_index(ents)

    def worst(e, g):
        if not len(e.pts):
            return 0.0
        d = distances(g, e.pts)
        for k in e.ends:
            for o, _ in idx.get(k, []) if k is not None else []:
                if o is not e:
                    d = np.minimum(d, distances(o.geo, e.pts))
        return float(d.max())

    for e in ents:
        old = before.get(id(e))
        if old is None or old is e.geo:
            continue
        if worst(e, e.geo) > tol and worst(e, old) < worst(e, e.geo):
            e.geo = old
