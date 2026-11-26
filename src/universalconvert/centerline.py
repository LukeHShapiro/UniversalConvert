"""Centre-line tracing: a drawn stroke becomes one line, not a double outline.

The mask is skeletonised, the one-pixel skeleton is turned into a graph (the
redundant diagonal link of every staircase corner is dropped so path pixels
have exactly two neighbours), junction pixels that touch are merged into one
node at their centroid, and the branches between nodes are walked, pruned of
short spurs and simplified.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize

from .model import Subpath


def trace_centerlines(
    ink: np.ndarray,
    px_per_mm: float,
    *,
    min_length_mm: float = 1.0,
    simplify_mm: float = 0.03,
) -> list[Subpath]:
    """Centre-lines of the True pixels of a boolean (height, width) mask, as
    polyline Subpaths in millimetres (x_mm = (column + 0.5) / px_per_mm,
    y_mm = (row + 0.5) / px_per_mm).

    Skeletonise the mask (scikit-image), then walk the skeleton as a graph:
    pixels with exactly two neighbours form paths; endpoints and junctions
    terminate them. A cycle with no junction becomes one closed Subpath.
    Branches that end in a free endpoint and are shorter than ``min_length_mm``
    are pruned (they are skeleton spurs, not strokes), but an isolated stroke
    is kept however short if it is at least ``min_length_mm`` long overall.
    Each path is simplified to within ``simplify_mm``.

    Paths meeting at a junction share that junction's coordinate exactly, so
    the drawing stays connected. An empty or all-False mask returns [].
    """
    ink = np.asarray(ink)
    if ink.ndim != 2:
        raise ValueError(f"ink must be 2-D, got shape {ink.shape}")
    ppm = float(px_per_mm)
    if not ppm > 0:
        raise ValueError("px_per_mm must be positive")
    ink = ink.astype(bool)
    if not ink.any():
        return []
    sk = skeletonize(ink)
    if not sk.any():
        return []

    edges = _build_edges(sk)
    min_px = float(min_length_mm) * ppm
    edges = _prune(edges, min_px)

    out: list[Subpath] = []
    for e in edges:
        pts = np.asarray(e["pts"], dtype=np.float64)  # (row, col) px
        xy = np.column_stack([(pts[:, 1] + 0.5) / ppm, (pts[:, 0] + 0.5) / ppm])
        closed = e["closed"]
        tol = float(simplify_mm)
        if closed:
            ring = np.vstack([xy, xy[:1]])
            simp = approximate_polygon(ring, tol)[:-1] if tol > 0 else xy
            if len(simp) >= 3:
                out.append(Subpath(simp, closed=True))
                continue
            xy = np.vstack([xy, xy[:1]])  # degenerate loop: keep as open line
            simp = xy
        else:
            simp = approximate_polygon(xy, tol) if tol > 0 else xy
        if len(simp) >= 2:
            out.append(Subpath(simp, closed=False))
    return out


# ---------------------------------------------------------------- graph build


def _build_edges(sk: np.ndarray) -> list[dict]:
    """Branches of the skeleton graph as dicts with keys na, nb (node ids, or
    -1 for a junction-free cycle), pts ((row, col) floats, node coordinates at
    the ends), closed."""
    h, w = sk.shape
    pad = np.zeros((h + 2, w + 2), dtype=bool)
    pad[1:-1, 1:-1] = sk
    rs, cs = np.nonzero(pad)
    n = len(rs)
    idmap = np.full(pad.shape, -1, dtype=np.int64)
    idmap[rs, cs] = np.arange(n)

    ea, eb = [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r2, c2 = rs + dr, cs + dc
        other = idmap[r2, c2]
        ok = other >= 0
        if dr == 1 and dc == 1:
            # drop the diagonal when a 4-neighbour already links the two
            ok &= ~(pad[rs, cs + 1] | pad[rs + 1, cs])
        elif dr == 1 and dc == -1:
            ok &= ~(pad[rs, cs - 1] | pad[rs + 1, cs])
        ea.append(np.arange(n)[ok])
        eb.append(other[ok])
    ea = np.concatenate(ea)
    eb = np.concatenate(eb)
    adj: list[list[int]] = [[] for _ in range(n)]
    for a, b in zip(ea.tolist(), eb.tolist()):
        adj[a].append(b)
        adj[b].append(a)
    deg = np.array([len(a) for a in adj], dtype=np.int64)

    # nodes: junction clusters (centroids), then free ends
    junction = deg >= 3
    node_of = np.full(n, -1, dtype=np.int64)
    node_rc: list[tuple[float, float]] = []
    if junction.any():
        jm = np.zeros(pad.shape, dtype=bool)
        jm[rs[junction], cs[junction]] = True
        lab, nl = ndimage.label(jm, structure=np.ones((3, 3), dtype=bool))
        for k in range(1, nl + 1):
            rr, cc = np.nonzero(lab == k)
            node_rc.append((float(rr.mean()) - 1.0, float(cc.mean()) - 1.0))
        node_of[junction] = lab[rs[junction], cs[junction]] - 1
    for i in np.flatnonzero(deg == 1).tolist():
        node_of[i] = len(node_rc)
        node_rc.append((float(rs[i]) - 1.0, float(cs[i]) - 1.0))

    def rc(i: int) -> tuple[float, float]:
        return (float(rs[i]) - 1.0, float(cs[i]) - 1.0)

    visited = np.zeros(n, dtype=bool)
    used: set[tuple[int, int]] = set()
    edges: list[dict] = []
    node_pixels = np.flatnonzero(node_of >= 0).tolist()
    for p in node_pixels:
        na = int(node_of[p])
        for q in adj[p]:
            if (p, q) in used:
                continue
            if node_of[q] == na and deg[q] >= 3 and deg[p] >= 3:
                continue  # inside one junction cluster
            pts = [node_rc[na]]
            prev, cur = p, q
            while node_of[cur] < 0:
                visited[cur] = True
                pts.append(rc(cur))
                nxt = adj[cur][0] if adj[cur][0] != prev else adj[cur][1]
                prev, cur = cur, nxt
            nb = int(node_of[cur])
            pts.append(node_rc[nb])
            used.add((p, q))
            used.add((cur, prev))
            edges.append({"na": na, "nb": nb, "pts": pts, "closed": False})

    # pure cycles
    for s in np.flatnonzero((deg == 2) & ~visited).tolist():
        if visited[s]:
            continue
        pts = [rc(s)]
        visited[s] = True
        prev, cur = s, adj[s][0]
        while cur != s:
            visited[cur] = True
            pts.append(rc(cur))
            nxt = adj[cur][0] if adj[cur][0] != prev else adj[cur][1]
            prev, cur = cur, nxt
        edges.append({"na": -1, "nb": -1, "pts": pts, "closed": True})
    for e in edges:
        if e["na"] >= 0 and e["na"] == e["nb"]:
            e["closed"] = True
            e["pts"] = e["pts"][:-1]
    return edges


def _length(pts) -> float:
    a = np.asarray(pts, dtype=np.float64)
    if len(a) < 2:
        return 0.0
    d = np.diff(a, axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def _prune(edges: list[dict], min_px: float) -> list[dict]:
    """Remove short spurs (junction-to-free-end branches), merging the two
    remaining branches wherever a junction is left with only two, then drop
    isolated strokes and loops shorter than the minimum."""
    alive = [True] * len(edges)
    length = [_length(e["pts"]) for e in edges]
    node_edges: dict[int, set[int]] = {}
    for i, e in enumerate(edges):
        if e["na"] >= 0:
            node_edges.setdefault(e["na"], set()).add(i)
            node_edges.setdefault(e["nb"], set()).add(i)

    def ndeg(node: int) -> int:
        d = 0
        for i in node_edges.get(node, ()):
            d += 2 if edges[i]["na"] == edges[i]["nb"] else 1
        return d

    def merge_if_degree_two(node: int) -> None:
        es = node_edges.get(node, set())
        if len(es) != 2 or ndeg(node) != 2:
            return
        i, j = sorted(es)
        ei, ej = edges[i], edges[j]
        pi = ei["pts"] if ei["nb"] == node else ei["pts"][::-1]
        oi = ei["na"] if ei["nb"] == node else ei["nb"]
        pj = ej["pts"] if ej["na"] == node else ej["pts"][::-1]
        oj = ej["nb"] if ej["na"] == node else ej["na"]
        new = {"na": oi, "nb": oj, "pts": list(pi) + list(pj[1:]), "closed": False}
        alive[i] = alive[j] = False
        for e_idx in (i, j):
            for nd in (edges[e_idx]["na"], edges[e_idx]["nb"]):
                node_edges[nd].discard(e_idx)
        edges.append(new)
        alive.append(True)
        length.append(_length(new["pts"]))
        k = len(edges) - 1
        node_edges.setdefault(oi, set()).add(k)
        node_edges.setdefault(oj, set()).add(k)
        if oi == oj:
            new["closed"] = True
            new["pts"] = new["pts"][:-1]

    while True:
        spurs = []
        for i, e in enumerate(edges):
            if not alive[i] or e["na"] < 0 or e["na"] == e["nb"]:
                continue
            if length[i] >= min_px:
                continue
            da, db = ndeg(e["na"]), ndeg(e["nb"])
            if (da == 1 and db >= 3) or (db == 1 and da >= 3):
                spurs.append((length[i], i))
        if not spurs:
            break
        # Group the short spurs by the junction they hang off. The square end
        # of a thick stroke makes a junction with two short corner forks and
        # the real branch: both forks must go, or the surviving fork would be
        # merged into the branch as a hook towards one corner.
        by_junction: dict[int, list[tuple[float, int]]] = {}
        for ln, i in spurs:
            e = edges[i]
            j = e["na"] if ndeg(e["na"]) >= 3 else e["nb"]
            by_junction.setdefault(j, []).append((ln, i))
        removed = False
        for junction, group in by_junction.items():
            group.sort()
            group = [(ln, i) for ln, i in group if alive[i]]
            if not group:
                continue
            spur_ids = {i for _, i in group}
            others = sum(
                (2 if edges[k]["na"] == edges[k]["nb"] else 1)
                for k in node_edges.get(junction, ())
                if k not in spur_ids
            )
            if others == 0:
                group = group[:-1]  # a star of short spurs: keep the longest
            for _, i in group:
                e = edges[i]
                alive[i] = False
                node_edges[e["na"]].discard(i)
                node_edges[e["nb"]].discard(i)
                removed = True
            merge_if_degree_two(junction)
        if not removed:
            break

    result = []
    for i, e in enumerate(edges):
        if not alive[i]:
            continue
        if e["na"] < 0 or e["na"] == e["nb"]:
            if length[i] >= min_px or e["na"] >= 0:
                result.append(e)
            continue
        if ndeg(e["na"]) == 1 and ndeg(e["nb"]) == 1 and length[i] < min_px:
            continue
        result.append(e)
    return result
