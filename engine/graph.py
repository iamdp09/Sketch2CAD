"""Pipeline steps 2-3: skeletonize to 1px centerlines, build a graph of paths and
junctions, prune short spurs, keep closed loops.

Output: a list of Path objects (pixel coordinates, x right / y down) and a dict of
nodes. A path runs between two nodes (end points or junctions), or is a closed
loop with no node.
"""

from dataclasses import dataclass, field

import numpy as np
import sknw
from skimage.morphology import skeletonize as _skeletonize


@dataclass(eq=False)
class Node:
    pos: np.ndarray            # (x, y) pixels
    kind: str = "end"          # end | junction | corner


@dataclass(eq=False)
class Path:
    pts: np.ndarray            # (N, 2) x, y pixels, ordered
    start: int | None          # node id, None for closed loops
    end: int | None
    closed: bool = False
    meta: dict = field(default_factory=dict)


def skeletonize(mask: np.ndarray) -> np.ndarray:
    return _skeletonize(mask)


def _length(pts):
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) > 1 else 0.0


def build_paths(skel: np.ndarray, width_px: float):
    g = sknw.build_sknw(skel.astype(np.uint16), multi=True, iso=False, ring=True, full=True)
    nodes = {i: Node(np.array(d["o"][::-1], float)) for i, d in g.nodes(data=True)}
    edges = []
    for a, b, d in g.edges(data=True):
        pts = d["pts"][:, ::-1].astype(float)     # (row, col) -> (x, y)
        if np.linalg.norm(pts[0] - nodes[a].pos) > np.linalg.norm(pts[0] - nodes[b].pos):
            pts = pts[::-1]
        edges.append([a, b, pts])

    spur_len = 1.5 * width_px + 2.0
    contract_len = max(width_px, 3.0)
    edges = _prune(nodes, edges, spur_len, contract_len)
    paths = _merge_chains(nodes, edges)

    for nid in list(nodes):
        deg = _degrees(edges).get(nid, 0)
        if deg == 0:
            del nodes[nid]
        else:
            nodes[nid].kind = "end" if deg == 1 else "junction"
    return paths, nodes


def _degrees(edges):
    deg = {}
    for a, b, _ in edges:
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    return deg


def _prune(nodes, edges, spur_len, contract_len):
    for _ in range(50):
        changed = False
        deg = _degrees(edges)

        # 1. short spurs: leaf edges hanging off a junction
        by_junction = {}
        for i, (a, b, pts) in enumerate(edges):
            L = _length(pts)
            if a == b:
                if L < 2 * contract_len:      # tiny loop from a pinhole
                    by_junction.setdefault(("loop", i), []).append((i, L))
                continue
            leaf_a, leaf_b = deg[a] == 1, deg[b] == 1
            if leaf_a and leaf_b:
                if L < spur_len:              # isolated tiny stroke
                    by_junction.setdefault(("iso", i), []).append((i, L))
            elif (leaf_a and deg[b] >= 3) or (leaf_b and deg[a] >= 3):
                if L < spur_len:
                    j = b if leaf_a else a
                    by_junction.setdefault(j, []).append((i, L))
        remove = set()
        for j, cands in by_junction.items():
            if isinstance(j, tuple):
                remove.update(i for i, _ in cands)
                continue
            if len(cands) >= deg[j]:          # never strip a junction bare: keep the longest
                cands = sorted(cands, key=lambda c: c[1])[:-1]
            remove.update(i for i, _ in cands)
        if remove:
            edges = [e for i, e in enumerate(edges) if i not in remove]
            changed = True
            deg = _degrees(edges)

        # 2. contract very short junction-to-junction edges (thick crossings make two
        #    junction nodes a few pixels apart)
        for i, (a, b, pts) in enumerate(edges):
            if a != b and deg.get(a, 0) >= 3 and deg.get(b, 0) >= 3 and _length(pts) < contract_len:
                nodes[a].pos = (nodes[a].pos + nodes[b].pos) / 2
                del edges[i]
                for e in edges:
                    if e[0] == b:
                        e[0] = a
                    if e[1] == b:
                        e[1] = a
                changed = True
                break
        if not changed:
            break
    return edges


def _merge_chains(nodes, edges):
    """Join edges through degree-2 nodes into paths."""
    deg = _degrees(edges)
    adj = {}
    for i, (a, b, _) in enumerate(edges):
        adj.setdefault(a, []).append(i)
        adj.setdefault(b, []).append(i)

    used = [False] * len(edges)
    paths = []

    def oriented(i, frm):
        a, b, pts = edges[i]
        if a == frm and b == frm:   # self loop: keep stored order
            return pts, b
        return (pts, b) if a == frm else (pts[::-1], a)

    def walk(start_node, first_edge):
        pts, cur = oriented(first_edge, start_node)
        used[first_edge] = True
        chunks = [pts]
        prev = first_edge
        while deg[cur] == 2 and cur != start_node:
            nxt = [i for i in adj[cur] if i != prev and not used[i]]
            if not nxt:
                break
            pts, nxt_node = oriented(nxt[0], cur)
            used[nxt[0]] = True
            chunks.append(pts[1:])
            prev, cur = nxt[0], nxt_node
        return np.vstack(chunks), cur

    for n in adj:
        if deg[n] == 2:
            continue
        for i in adj[n]:
            if not used[i]:
                pts, end = walk(n, i)
                paths.append(Path(pts, n, end))

    # remaining edges form pure cycles through degree-2 nodes
    for i, (a, b, _) in enumerate(edges):
        if not used[i]:
            pts, _ = walk(a, i)
            if np.linalg.norm(pts[0] - pts[-1]) > 1e-9:
                pts = np.vstack([pts, pts[:1]])
            paths.append(Path(pts, None, None, closed=True))
    return paths
