"""Pipeline step 4: split paths at sharp corners (junctions already split them).

A corner is a point where the direction turns by more than CORNER_DEG over a short
distance L on each side, and where doubling L does not add much more turn (on a
smooth arc the turn grows with L; at a corner it stays the same).
"""

import numpy as np

from .graph import Node, Path

CORNER_DEG = 30.0


def _turn(pts, s, i, L):
    j0 = np.searchsorted(s, s[i] - L, side="right") - 1
    j1 = np.searchsorted(s, s[i] + L, side="left")
    j0 = max(j0, 0)
    j1 = min(j1, len(pts) - 1)
    v1 = pts[i] - pts[j0]
    v2 = pts[j1] - pts[i]
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    c = np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)
    return float(np.degrees(np.arccos(c)))


def find_corners(pts: np.ndarray, closed: bool, L: float) -> list[int]:
    n = len(pts)
    if closed:
        base = pts[:-1]                       # last point repeats the first
        m = len(base)
        if m < 8:
            return []
        ext = np.vstack([base, base, base])
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ext, axis=0), axis=1))])
        total = s[2 * m] - s[m]
        if total < 6 * L:
            return []
        idx = range(m, 2 * m)
        arr, offset = ext, m
    else:
        if n < 8:
            return []
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        total = s[-1]
        idx = [i for i in range(n) if s[i] >= L and total - s[i] >= L]
        arr, offset = pts, 0

    cands = []
    for i in idx:
        t1 = _turn(arr, s, i, L)
        if t1 < CORNER_DEG:
            continue
        L2 = 2 * L if closed else min(2 * L, s[i], total - s[i])
        if L2 < 1.4 * L:
            continue
        t2 = _turn(arr, s, i, L2)
        if t2 <= t1 * (1 + L2 / L) / 2:
            cands.append((t1, i))

    chosen = []
    for t, i in sorted(cands, reverse=True):
        if all(abs(s[i] - s[j]) >= 2 * L for j in chosen) and \
                (not closed or all(total - abs(s[i] - s[j]) >= 2 * L for j in chosen)):
            chosen.append(i)
    return sorted((i - offset) % (len(pts) - 1 if closed else n) for i in chosen)


def split_at_corners(paths, nodes, width_px):
    """Return new paths split at corners; corner nodes are added to `nodes`."""
    L = max(5.0, 2.0 * width_px)
    out = []
    next_id = max(nodes, default=-1) + 1
    for p in paths:
        corners = find_corners(p.pts, p.closed, L)
        if not corners:
            out.append(p)
            continue
        ids = []
        for i in corners:
            nodes[next_id] = Node(p.pts[i].copy(), "corner")
            ids.append(next_id)
            next_id += 1
        if p.closed:
            base = p.pts[:-1]
            for k, (i, nid) in enumerate(zip(corners, ids)):
                j = corners[(k + 1) % len(corners)]
                nj = ids[(k + 1) % len(ids)]
                if j > i:
                    seg = base[i:j + 1]
                else:                         # wraps past the start (or a single corner)
                    seg = np.vstack([base[i:], base[:j + 1]])
                out.append(Path(seg, nid, nj))
        else:
            bounds = [0] + corners + [len(p.pts) - 1]
            ends = [p.start] + ids + [p.end]
            for k in range(len(bounds) - 1):
                out.append(Path(p.pts[bounds[k]:bounds[k + 1] + 1], ends[k], ends[k + 1]))
    return out


def trim_near_nodes(paths, nodes, width_px):
    """Drop points right next to junctions and corners: the skeleton is distorted there."""
    r = width_px + 1.0
    for p in paths:
        if p.closed:
            continue
        pts = p.pts
        lo, hi = 0, len(pts)
        if p.start is not None and nodes[p.start].kind in ("junction", "corner"):
            d = np.linalg.norm(pts - nodes[p.start].pos, axis=1)
            while lo < hi - 1 and d[lo] < r:
                lo += 1
        if p.end is not None and nodes[p.end].kind in ("junction", "corner"):
            d = np.linalg.norm(pts - nodes[p.end].pos, axis=1)
            while hi - 1 > lo and d[hi - 1] < r:
                hi -= 1
        if hi - lo < 3:                       # very short path: keep its middle
            mid = len(pts) // 2
            lo, hi = max(0, mid - 1), min(len(pts), mid + 2)
        p.meta["trimmed"] = pts[lo:hi]
    return paths
