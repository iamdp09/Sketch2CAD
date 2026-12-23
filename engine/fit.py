"""Pipeline step 6: fit each segment with the simplest shape within tolerance.

Order: line, arc or circle, 2-3 tangent pieces (lines/arcs), spline.
All coordinates here are inches.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import splev, splprep
from scipy.optimize import least_squares

MAX_PIECES = 3


@dataclass(eq=False)
class Line:
    p0: np.ndarray
    p1: np.ndarray


@dataclass(eq=False)
class Arc:
    c: np.ndarray
    r: float
    p0: np.ndarray     # start point in path order
    p1: np.ndarray     # end point in path order
    ccw: bool          # True if the path runs counter-clockwise from p0 to p1

    def angles(self):
        a0 = np.arctan2(*(self.p0 - self.c)[::-1])
        a1 = np.arctan2(*(self.p1 - self.c)[::-1])
        return a0, a1

    def sweep(self):
        a0, a1 = self.angles()
        return (a1 - a0) % (2 * np.pi) if self.ccw else (a0 - a1) % (2 * np.pi)

    def mid(self):
        a0, _ = self.angles()
        a = a0 + (self.sweep() / 2 if self.ccw else -self.sweep() / 2)
        return self.c + self.r * np.array([np.cos(a), np.sin(a)])


@dataclass(eq=False)
class Circle:
    c: np.ndarray
    r: float


@dataclass(eq=False)
class Spline:
    degree: int
    ctrl: np.ndarray   # (M, 2)
    knots: np.ndarray


@dataclass(eq=False)
class Ent:
    geo: object
    pts: np.ndarray                     # the centerline points this entity was fitted to
    ends: list = field(default_factory=lambda: [None, None])   # attachment keys
    through: set = field(default_factory=set)

    @property
    def kind(self):
        return type(self.geo).__name__.lower()


# ---------- primitive fits ----------

def fit_line(P):
    m = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - m, full_matrices=False)
    d = vt[0]
    n = np.array([-d[1], d[0]])
    dev = float(np.abs((P - m) @ n).max())
    p0 = m + ((P[0] - m) @ d) * d
    p1 = m + ((P[-1] - m) @ d) * d
    return Line(p0, p1), dev


def fit_circle(P):
    x, y = P[:, 0], P[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = -(x * x + y * y)
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = -sol[0] / 2, -sol[1] / 2
    r2 = cx * cx + cy * cy - sol[2]
    if not np.isfinite(r2) or r2 <= 0:
        return None

    def res(v):
        return np.hypot(x - v[0], y - v[1]) - v[2]

    v = least_squares(res, [cx, cy, np.sqrt(r2)], method="lm").x
    c, r = np.array(v[:2]), abs(float(v[2]))
    dev = float(np.abs(np.hypot(x - c[0], y - c[1]) - r).max())
    return c, r, dev


def fit_arc(P, tol, strict=True):
    """Fit an arc that the points sweep monotonically. Returns (Arc, dev) or None.

    strict=False skips the "too flat / too large" checks; used while growing a
    piece, where a short start of a real arc looks almost straight."""
    if len(P) < 5:
        return None
    fc = fit_circle(P)
    if fc is None:
        return None
    c, r, dev = fc
    extent = np.ptp(P, axis=0).max()
    if r > (50 if strict else 1e4) * max(extent, 1e-9):
        return None
    a = np.unwrap(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]))
    total = a[-1] - a[0]
    sgn = 1.0 if total >= 0 else -1.0
    prog = sgn * (a - a[0])
    backstep = float((np.maximum.accumulate(prog) - prog).max())
    if backstep > max(tol / r, 0.02):
        return None
    if abs(total) > 2 * np.pi * 0.995:
        return None
    # an arc this flat is a line
    sag = r * (1 - np.cos(abs(total) / 2))
    if strict and sag < tol / 2:
        return None
    u = lambda t: np.array([np.cos(t), np.sin(t)])
    return Arc(c, r, c + r * u(a[0]), c + r * u(a[-1]), sgn > 0), dev


def fit_spline(P, tol):
    # drop repeated points, splprep needs distinct consecutive points
    keep = np.concatenate([[True], np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-12])
    P = P[keep]
    if len(P) < 4:
        line, dev = fit_line(P)
        return line, dev
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    u = d / d[-1]
    target = 0.9 * tol

    def attempt(s):
        try:
            tck, _ = splprep([P[:, 0], P[:, 1]], u=u, k=3, s=s, quiet=2)
        except Exception:
            return None, np.inf
        x, y = splev(u, tck)
        dev = float(np.hypot(x - P[:, 0], y - P[:, 1]).max())
        return tck, dev

    s_hi = len(P) * tol * tol
    best = None
    tck, dev = attempt(s_hi)
    if dev <= target:
        best = (tck, dev)
    else:
        lo, hi = np.log(s_hi * 1e-6), np.log(s_hi)
        for _ in range(18):
            mid = (lo + hi) / 2
            tck, dev = attempt(np.exp(mid))
            if dev <= target:
                best, lo = (tck, dev), mid
            else:
                hi = mid
        if best is None:
            best = attempt(0.0)
    tck, dev = best
    t, c, k = tck
    n = len(t) - k - 1
    ctrl = np.column_stack([np.asarray(c[0])[:n], np.asarray(c[1])[:n]])
    return Spline(k, ctrl, np.asarray(t, float)), dev


# ---------- greedy decomposition into tangent pieces ----------

def _reach(P, s, tol, kind, start=None):
    """Largest e such that P[s:e+1] fits `kind` within tol; returns (e, geo)."""
    n = len(P)

    def ok(e):
        seg = P[s:e + 1]
        if kind == "line":
            g, dev = fit_line(seg)
            return g if dev <= tol else None
        res = fit_arc(seg, tol, strict=False)
        return res[0] if res and res[1] <= tol else None

    first = s + (1 if kind == "line" else 4)
    if first > n - 1:
        return s, None
    g = None
    if start is not None and first < start <= n - 1:
        g = ok(start)
        if g is not None:
            first = start
    if g is None:
        g = ok(first)
    if g is None:
        return s, None
    good, good_g, step = first, g, 4
    bad = None
    while True:
        e = min(n - 1, good + step)
        if e == good:
            break
        g = ok(e)
        if g is None:
            bad = e
            break
        good, good_g = e, g
        step *= 2
    if bad is not None:
        while bad - good > 1:
            mid = (good + bad) // 2
            g = ok(mid)
            if g is None:
                bad = mid
            else:
                good, good_g = mid, g
    return good, good_g


def greedy_pieces(P, tol, limit=MAX_PIECES + 1):
    """Split P into consecutive line/arc pieces. Returns list of (geo, i0, i1)."""
    pieces = []
    s = 0
    n = len(P)
    while s < n - 1 and len(pieces) < limit:
        e_line, g_line = _reach(P, s, tol, "line")
        e_arc, g_arc = _reach(P, s, tol, "arc", start=e_line)
        if g_arc is not None and e_arc > e_line + max(3, 0.1 * (e_line - s)) \
                and fit_arc(P[s:e_arc + 1], tol) is not None:
            pieces.append((g_arc, s, e_arc))
            s = e_arc
        else:
            if g_line is None:
                g_line = Line(P[s].copy(), P[s + 1].copy())
                e_line = s + 1
            pieces.append((g_line, s, e_line))
            s = e_line
    if s < n - 1:
        return None
    return pieces


def fit_segment(P, closed, tol):
    """Return a list of (geo, pts) for one segment, simplest shape first."""
    if len(P) < 2:
        return []
    if closed:
        fc = fit_circle(P) if len(P) >= 8 else None
        if fc and fc[2] <= tol:
            return [(Circle(fc[0], fc[1]), P)]
    else:
        line, dev = fit_line(P)
        if dev <= tol or len(P) < 5:
            return [(line, P)]
        arc = fit_arc(P, tol)
        if arc and arc[1] <= tol:
            return [(arc[0], P)]

    pieces = greedy_pieces(P, tol)
    if closed and pieces and len(pieces) > 1:
        # restart the loop at a real transition so the seam does not cut a piece in two
        k = pieces[0][2]
        Q = np.vstack([P[k:-1], P[:k + 1]])
        p2 = greedy_pieces(Q, tol)
        if p2 is not None and len(p2) <= len(pieces):
            P, pieces = Q, p2
    if pieces is not None and 2 <= len(pieces) <= MAX_PIECES:
        return [(g, P[i0:i1 + 1]) for g, i0, i1 in pieces]

    spline, _ = fit_spline(P, tol)
    return [(spline, P)]
