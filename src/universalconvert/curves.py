"""Reducing and smoothing traced geometry.

Ramer-Douglas-Peucker simplification and Schneider cubic Bezier fitting. Both
are iterative (explicit stacks), so neither has a recursion limit.
"""

from __future__ import annotations

import numpy as np

from .model import Subpath

_EPS = 1e-12


# ---------------------------------------------------------------------------
# Ramer-Douglas-Peucker
# ---------------------------------------------------------------------------


def _seg_distances(seg: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from each row of ``seg`` to the segment a-b."""
    d = b - a
    l2 = float(d @ d)
    rel = seg - a
    if l2 <= 0.0:
        return np.hypot(rel[:, 0], rel[:, 1])
    t = np.clip((rel @ d) / l2, 0.0, 1.0)
    proj = rel - t[:, None] * d
    return np.hypot(proj[:, 0], proj[:, 1])


def _rdp_mark(pts: np.ndarray, tol: float, lo: int, hi: int, keep: np.ndarray) -> None:
    stack = [(lo, hi)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        dist = _seg_distances(pts[a + 1 : b], pts[a], pts[b])
        i = int(np.argmax(dist))
        if dist[i] > tol:
            m = a + 1 + i
            keep[m] = True
            stack.append((a, m))
            stack.append((m, b))


def simplify(points: np.ndarray, tolerance: float, closed: bool) -> np.ndarray:
    """Ramer-Douglas-Peucker: fewest of the given vertices such that no
    dropped vertex is further than ``tolerance`` from the result.

    ``points`` is (n, 2); for ``closed`` input the first vertex is not
    repeated. A closed result keeps at least 3 vertices, an open one at least
    2. ``tolerance <= 0`` returns the input unchanged. Must be iterative (no
    recursion limit) and fast for 100,000 vertices.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if tolerance <= 0 or n <= (3 if closed else 2):
        return pts
    keep = np.zeros(n, dtype=bool)
    if not closed:
        keep[0] = keep[-1] = True
        _rdp_mark(pts, tolerance, 0, n - 1, keep)
        return pts[keep]

    ext = np.vstack([pts, pts[:1]])
    rel = pts - pts[0]
    far = int(np.argmax(np.hypot(rel[:, 0], rel[:, 1])))
    keep[0] = True
    if far > 0:
        keep[far] = True
        _rdp_mark(ext, tolerance, 0, far, keep)
        _rdp_mark(ext, tolerance, far, n, keep)
    # A closed polygon needs three vertices; add the vertex that deviates most
    # from the current chain until it has them.
    while int(keep.sum()) < 3:
        idx = np.flatnonzero(keep)
        gaps = np.diff(np.append(idx, idx[0] + n))
        g = int(np.argmax(gaps))
        a = int(idx[g])
        b = a + int(gaps[g])
        cand = np.arange(a + 1, b) % n
        if len(cand) == 0:
            break
        dist = _seg_distances(pts[cand], pts[a % n], pts[b % n])
        keep[cand[int(np.argmax(dist))]] = True
    return pts[keep]


def polygon_area(points: np.ndarray) -> float:
    """Unsigned shoelace area of a closed polygon given as (n, 2) vertices."""
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return float(abs(0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))))


# ---------------------------------------------------------------------------
# Schneider cubic Bezier fitting
# ---------------------------------------------------------------------------


def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.hypot(v[0], v[1]))
    if n > _EPS:
        return v / n
    n = float(np.hypot(fallback[0], fallback[1]))
    return fallback / n if n > _EPS else np.array([1.0, 0.0])


def _bezier_points(ctrl: np.ndarray, u: np.ndarray) -> np.ndarray:
    mt = 1.0 - u
    b0 = (mt**3)[:, None]
    b1 = (3 * mt**2 * u)[:, None]
    b2 = (3 * mt * u**2)[:, None]
    b3 = (u**3)[:, None]
    return b0 * ctrl[0] + b1 * ctrl[1] + b2 * ctrl[2] + b3 * ctrl[3]


def _chord_params(pts: np.ndarray) -> np.ndarray:
    d = np.hypot(*np.diff(pts, axis=0).T)
    u = np.concatenate([[0.0], np.cumsum(d)])
    return u / u[-1] if u[-1] > 0 else np.linspace(0.0, 1.0, len(pts))


def _generate(pts: np.ndarray, u: np.ndarray, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    p0, p3 = pts[0], pts[-1]
    seg_len = float(np.hypot(*(p3 - p0)))
    mt = 1.0 - u
    b1 = 3 * mt**2 * u
    b2 = 3 * mt * u**2
    b0 = mt**3
    b3 = u**3
    a1 = b1[:, None] * t1
    a2 = b2[:, None] * t2
    c00 = float(np.sum(a1 * a1))
    c01 = float(np.sum(a1 * a2))
    c11 = float(np.sum(a2 * a2))
    tmp = pts - (b0 + b1)[:, None] * p0 - (b2 + b3)[:, None] * p3
    x0 = float(np.sum(a1 * tmp))
    x1 = float(np.sum(a2 * tmp))
    det = c00 * c11 - c01 * c01
    alpha_l = alpha_r = 0.0
    if abs(det) > _EPS:
        alpha_l = (x0 * c11 - x1 * c01) / det
        alpha_r = (c00 * x1 - c01 * x0) / det
    eps = 1e-6 * seg_len
    if alpha_l < eps or alpha_r < eps:
        alpha_l = alpha_r = seg_len / 3.0
    return np.array([p0, p0 + t1 * alpha_l, p3 + t2 * alpha_r, p3])


def _between_error(pts: np.ndarray, ctrl: np.ndarray, u: np.ndarray) -> tuple[float, int]:
    """Worst distance of curve samples taken between data parameters to the
    polyline edge they belong to. Catches loops and overshoots that a check at
    the vertices alone cannot see. The index is a vertex to split at."""
    a = pts[:-1]
    d = pts[1:] - a
    l2 = np.maximum(np.sum(d * d, axis=1), _EPS)
    worst = np.zeros(len(a))
    for f in (0.25, 0.5, 0.75):
        q = _bezier_points(ctrl, u[:-1] + f * (u[1:] - u[:-1]))
        rel = q - a
        t = np.clip(np.sum(rel * d, axis=1) / l2, 0.0, 1.0)
        off = rel - t[:, None] * d
        worst = np.maximum(worst, np.hypot(off[:, 0], off[:, 1]))
    i = int(np.argmax(worst))
    return float(worst[i]), min(max(i + 1, 1), len(pts) - 2)


def _max_error(pts: np.ndarray, ctrl: np.ndarray, u: np.ndarray, tol: float = np.inf) -> tuple[float, int]:
    n = len(pts)
    if n <= 2:
        return _between_error(pts, ctrl, u)[0], 1
    d = pts - _bezier_points(ctrl, u)
    sq = d[:, 0] ** 2 + d[:, 1] ** 2
    i = int(np.argmax(sq[1:-1])) + 1
    e1 = float(np.sqrt(sq[i]))
    if e1 > tol:  # already failing; the costlier check cannot change the verdict
        return e1, i
    e2, i2 = _between_error(pts, ctrl, u)
    return (e1, i) if e1 >= e2 else (e2, i2)


def _reparameterize(pts: np.ndarray, ctrl: np.ndarray, u: np.ndarray) -> np.ndarray:
    p0, p1, p2, p3 = ctrl
    d1 = np.array([3 * (p1 - p0), 3 * (p2 - p1), 3 * (p3 - p2)])
    d2 = np.array([6 * (p2 - 2 * p1 + p0), 6 * (p3 - 2 * p2 + p1)])
    mt = 1.0 - u
    q = _bezier_points(ctrl, u)
    q1 = (mt**2)[:, None] * d1[0] + (2 * mt * u)[:, None] * d1[1] + (u**2)[:, None] * d1[2]
    q2 = mt[:, None] * d2[0] + u[:, None] * d2[1]
    diff = q - pts
    num = np.sum(diff * q1, axis=1)
    den = np.sum(q1 * q1, axis=1) + np.sum(diff * q2, axis=1)
    safe = np.abs(den) > _EPS
    new = u.copy()
    new[safe] = u[safe] - num[safe] / den[safe]
    new = np.clip(new, 0.0, 1.0)
    new[0], new[-1] = 0.0, 1.0
    return np.maximum.accumulate(new)  # keep the parameters monotone


def _fit_run(pts: np.ndarray, t1: np.ndarray, t2: np.ndarray, tol: float) -> list[np.ndarray]:
    """Fit a chain of cubics to ``pts`` with unit end tangents ``t1`` (pointing
    forward at the start) and ``t2`` (pointing backward at the end)."""
    out: list[np.ndarray] = []
    stack = [(pts, t1, t2)]
    while stack:
        p, a, b = stack.pop()
        n = len(p)
        if n == 2:
            d = float(np.hypot(*(p[1] - p[0]))) / 3.0
            ctrl = np.array([p[0], p[0] + a * d, p[1] + b * d, p[1]])
            if _between_error(p, ctrl, np.array([0.0, 1.0]))[0] > tol:
                ctrl = np.array([p[0], p[0] + (p[1] - p[0]) / 3, p[1] + (p[0] - p[1]) / 3, p[1]])
            out.append(ctrl)
            continue
        u = _chord_params(p)
        ctrl = _generate(p, u, a, b)
        err, idx = _max_error(p, ctrl, u, tol)
        if err > tol and err < 4.0 * tol + 1e-9:
            for _ in range(6):
                u = _reparameterize(p, ctrl, u)
                ctrl = _generate(p, u, a, b)
                err, idx = _max_error(p, ctrl, u, tol)
                if err <= tol:
                    break
        if err <= tol:
            out.append(ctrl)
            continue
        centre = _unit(p[idx - 1] - p[idx + 1], p[-1] - p[0])
        stack.append((p[idx:], -centre, b))
        stack.append((p[: idx + 1], a, centre))
    return out


def _straight_chain(pts: np.ndarray, closed: bool) -> Subpath:
    """Straight segments expressed as cubics (for degenerate input)."""
    if len(pts) == 1:
        return Subpath(np.repeat(pts, 4, axis=0), closed=closed, curved=True)
    chain = np.vstack([pts, pts[:1]]) if closed else pts
    pieces = [chain[0]]
    for a, b in zip(chain[:-1], chain[1:]):
        pieces.extend([a + (b - a) / 3.0, a + 2.0 * (b - a) / 3.0, b])
    return Subpath(np.array(pieces), closed=closed, curved=True)


def fit_bezier(points: np.ndarray, tolerance: float, closed: bool, corner_angle_deg: float = 60.0) -> Subpath:
    """Fit a chain of cubic Beziers through a polyline (Schneider's
    algorithm), returning ``Subpath(curved=True)``.

    Every input vertex lies within ``tolerance`` of the fitted curve. Vertices
    where the polyline turns by more than ``corner_angle_deg`` are kept as
    sharp corners (the chain is split there). For closed input the chain's
    last anchor equals its first. Degenerate input (fewer than 3 distinct
    points) returns straight segments expressed as cubics.
    """
    pts = np.asarray(points, dtype=np.float64)
    # Drop repeated vertices (including a repeated closing vertex).
    if len(pts) > 1:
        keep = np.ones(len(pts), dtype=bool)
        keep[1:] = np.any(np.abs(np.diff(pts, axis=0)) > _EPS, axis=1)
        pts = pts[keep]
        if closed and len(pts) > 1 and np.all(np.abs(pts[0] - pts[-1]) <= _EPS):
            pts = pts[:-1]
    n = len(pts)
    if n < 3:
        return _straight_chain(pts, closed)
    tol = max(float(tolerance), 1e-9)

    # Corner detection: turning angle between incoming and outgoing edges.
    if closed:
        v_in = pts - np.roll(pts, 1, axis=0)
        v_out = np.roll(pts, -1, axis=0) - pts
    else:
        v_in = pts[1:-1] - pts[:-2]
        v_out = pts[2:] - pts[1:-1]
    cosang = np.sum(v_in * v_out, axis=1) / np.maximum(
        np.hypot(v_in[:, 0], v_in[:, 1]) * np.hypot(v_out[:, 0], v_out[:, 1]), _EPS
    )
    turn = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    corners = np.flatnonzero(turn > corner_angle_deg)
    if not closed:
        corners = corners + 1

    runs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if closed:
        if len(corners) == 0:
            ext = np.vstack([pts, pts[:1]])
            t1 = _unit(pts[1] - pts[-1], pts[1] - pts[0])
            t2 = _unit(pts[-1] - pts[1], pts[-1] - pts[0])
            runs.append((ext, t1, t2))
        else:
            first = int(corners[0])
            pts = np.roll(pts, -first, axis=0)
            bounds = [int(c) - first for c in corners]
            bounds = sorted(bounds) + [n]
            ext = np.vstack([pts, pts[:1]])
            for a, b in zip(bounds[:-1], bounds[1:]):
                seg = ext[a : b + 1]
                runs.append((seg, _unit(seg[1] - seg[0], seg[-1] - seg[0]),
                             _unit(seg[-2] - seg[-1], seg[0] - seg[-1])))
    else:
        bounds = [0] + [int(c) for c in corners] + [n - 1]
        for a, b in zip(bounds[:-1], bounds[1:]):
            seg = pts[a : b + 1]
            runs.append((seg, _unit(seg[1] - seg[0], seg[-1] - seg[0]),
                         _unit(seg[-2] - seg[-1], seg[0] - seg[-1])))

    chain: list[np.ndarray] = []
    for seg, t1, t2 in runs:
        for bez in _fit_run(seg, t1, t2, tol):
            if not chain:
                chain.append(bez[0][None, :])
            chain.append(bez[1:])
    flat = np.vstack(chain)
    if closed:
        flat[-1] = flat[0]
    return Subpath(flat, closed=closed, curved=True)
