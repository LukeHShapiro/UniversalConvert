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


# ---------------------------------------------------------------------------
# Vectorised Bezier fitting
# ---------------------------------------------------------------------------
#
# fit_bezier works one span at a time in Python. The functions below do the
# same job with whole-array operations over every span of every contour at
# once:
#
#   1. All contours are concatenated. Corners split them into "runs"; every run
#      is copied into one flat vertex array (a corner vertex appears twice,
#      once as the end of a run and once as the start of the next).
#   2. A unit tangent is estimated once per vertex (three-point derivative on
#      the chord-length parabola, one-sided at run ends).
#   3. Spans (index ranges into the flat array) are fitted all together: one
#      cubic per span with those fixed end tangents, the two handle lengths by
#      least squares, a few Newton re-parameterisations, and the worst-case
#      deviation measured at every vertex and at three points along every edge.
#   4. Spans that fail are split at their worst vertex and the loop repeats on
#      the failing spans only. A single edge that cannot be fitted becomes a
#      straight cubic, so the loop always terminates.


#: Share of the tolerance a fitted span may use (see fit_beziers_fast).
_ACCEPT = 0.7
#: Vertices per initial span (see fit_beziers_fast).
_STRIDE = 16


class _Flat:
    """Flat vertex data shared by every span fit."""

    __slots__ = ("v", "tf", "tb", "cs")

    def __init__(self, v: np.ndarray, tf: np.ndarray, tb: np.ndarray) -> None:
        self.v = v
        self.tf = tf  # unit tangent leaving the vertex (valid unless it ends a run)
        self.tb = tb  # unit tangent pointing back from the vertex (valid unless it starts a run)
        d = np.empty(len(v))
        d[:-1] = np.hypot(*(v[1:] - v[:-1]).T)
        d[-1] = 0.0
        self.cs = np.concatenate([[0.0], np.cumsum(d[:-1])])  # arc length at each vertex


def _unit_rows(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = np.hypot(v[:, 0], v[:, 1])
    bad = n <= _EPS
    nf = np.hypot(fallback[:, 0], fallback[:, 1])
    out = np.where(bad[:, None], fallback, v)
    n = np.where(bad, nf, n)
    ok = n > _EPS
    out = out / np.where(ok, n, 1.0)[:, None]
    out[~ok] = (1.0, 0.0)
    return out


def _coeffs(ctrl: np.ndarray):
    """Power-basis coefficients (a, b, c, d) of x(u) and y(u) per cubic, each a
    pair of (S,) arrays: curve = a + u (b + u (c + u d))."""
    out = []
    for k in (0, 1):
        p0, p1, p2, p3 = ctrl[:, 0, k], ctrl[:, 1, k], ctrl[:, 2, k], ctrl[:, 3, k]
        out.append((p0, 3.0 * (p1 - p0), 3.0 * (p2 - 2.0 * p1 + p0), p3 - 3.0 * p2 + 3.0 * p1 - p0))
    return out


def _fit_spans(fl: _Flat, s: np.ndarray, e: np.ndarray, tol: float, rounds: int = 3):
    """Fit one cubic to each span ``fl.v[s[i] : e[i] + 1]``.

    Returns ``(ctrl, err, split)``: ctrl (S, 4, 2); err (S,) the worst deviation
    (at vertices and between them); split (S,) the absolute vertex index to
    split a failing span at (meaningful only where err > tol and the span has
    an interior vertex)."""
    n_sp = len(s)
    m = e - s + 1
    first = np.cumsum(m) - m
    total = int(m.sum())
    rep = np.repeat(np.arange(n_sp), m)
    pos = np.arange(total) - first[rep]
    last = (m - 1)[rep]
    idx = s[rep] + pos
    qx, qy = fl.v[idx, 0], fl.v[idx, 1]
    interior = (pos > 0) & (pos < last)
    has_next = pos < last

    arc = fl.cs[idx] - fl.cs[s][rep]
    span_len = (fl.cs[e] - fl.cs[s])[rep]
    ok_len = span_len > _EPS
    u = np.where(ok_len, arc / np.where(ok_len, span_len, 1.0), pos / np.maximum(last, 1))
    u[first] = 0.0
    u[first + m - 1] = 1.0

    p0, p3 = fl.v[s], fl.v[e]
    t1, t2 = fl.tf[s], fl.tb[e]
    chord = np.hypot(*(p3 - p0).T)
    dot12 = np.sum(t1 * t2, axis=1)
    p0x, p0y, p3x, p3y = p0[rep, 0], p0[rep, 1], p3[rep, 0], p3[rep, 1]
    t1x, t1y, t2x, t2y = t1[rep, 0], t1[rep, 1], t2[rep, 0], t2[rep, 1]
    ex = np.empty(total)
    ey = np.empty(total)
    ex[:-1] = qx[1:] - qx[:-1]
    ey[:-1] = qy[1:] - qy[:-1]
    ex[-1] = ey[-1] = 0.0
    edge_l2 = np.maximum(ex * ex + ey * ey, _EPS)

    def solve(u):
        mt = 1.0 - u
        b1 = 3 * mt * mt * u
        b2 = 3 * mt * u * u
        b03 = mt * mt * mt + b1
        b36 = u * u * u + b2
        tx = qx - b03 * p0x - b36 * p3x
        ty = qy - b03 * p0y - b36 * p3y
        c00 = np.add.reduceat(b1 * b1, first)
        c11 = np.add.reduceat(b2 * b2, first)
        c01 = np.add.reduceat(b1 * b2, first) * dot12
        x0 = np.add.reduceat(b1 * (t1x * tx + t1y * ty), first)
        x1 = np.add.reduceat(b2 * (t2x * tx + t2y * ty), first)
        det = c00 * c11 - c01 * c01
        good = np.abs(det) > _EPS
        sd = np.where(good, det, 1.0)
        al = np.where(good, (x0 * c11 - x1 * c01) / sd, 0.0)
        ar = np.where(good, (c00 * x1 - c01 * x0) / sd, 0.0)
        lim = 1e-6 * chord
        bad = (al < lim) | (ar < lim)
        al = np.where(bad, chord / 3.0, np.minimum(al, chord))
        ar = np.where(bad, chord / 3.0, np.minimum(ar, chord))
        return np.stack([p0, p0 + t1 * al[:, None], p3 + t2 * ar[:, None], p3], axis=1)

    def measure(co, u):
        (ax, bx, cx, dx), (ay, by, cy, dy) = [tuple(c[rep] for c in k) for k in co]
        d_x = qx - (ax + u * (bx + u * (cx + u * dx)))
        d_y = qy - (ay + u * (by + u * (cy + u * dy)))
        vd = np.where(interior, np.hypot(d_x, d_y), 0.0)
        un = np.empty_like(u)
        un[:-1] = u[1:]
        un[-1] = u[-1]
        du = un - u
        worst = np.zeros(total)
        for f in (0.25, 0.5, 0.75):
            w = u + f * du
            rx = ax + w * (bx + w * (cx + w * dx)) - qx
            ry = ay + w * (by + w * (cy + w * dy)) - qy
            t = np.clip((rx * ex + ry * ey) / edge_l2, 0.0, 1.0)
            worst = np.maximum(worst, np.hypot(rx - t * ex, ry - t * ey))
        ed = np.where(has_next, worst, 0.0)
        err = np.maximum(np.maximum.reduceat(vd, first), np.maximum.reduceat(ed, first))
        return err, vd, ed

    out_ctrl = np.empty((n_sp, 4, 2))
    out_err = np.empty(n_sp)
    done = np.zeros(n_sp, dtype=bool)
    for it in range(rounds + 1):
        ctrl = solve(u)
        co = _coeffs(ctrl)
        err, vd, ed = measure(co, u)
        live = ~done
        out_ctrl[live] = ctrl[live]
        out_err[live] = err[live]
        done |= err <= tol
        if it == rounds or done.all():
            break
        # Newton step on the parameters of spans that are close to passing.
        redo = (~done) & (m >= 3) & (err < 6.0 * tol)
        if not redo.any():
            break
        (ax, bx, cx, dx), (ay, by, cy, dy) = [tuple(c[rep] for c in k) for k in co]
        px = ax + u * (bx + u * (cx + u * dx)) - qx
        py = ay + u * (by + u * (cy + u * dy)) - qy
        v1x = bx + u * (2.0 * cx + 3.0 * u * dx)
        v1y = by + u * (2.0 * cy + 3.0 * u * dy)
        v2x = 2.0 * cx + 6.0 * u * dx
        v2y = 2.0 * cy + 6.0 * u * dy
        num = px * v1x + py * v1y
        den = v1x * v1x + v1y * v1y + px * v2x + py * v2y
        safe = np.abs(den) > _EPS
        new = np.where(safe, u - num / np.where(safe, den, 1.0), u)
        new = np.clip(new, 0.0, 1.0)
        new[first] = 0.0
        new[first + m - 1] = 1.0
        new = np.maximum.accumulate(new + rep) - rep  # monotone within each span
        u = np.where(redo[rep], new, u)

    # Where to split the spans that still fail: the worst vertex (a worst edge
    # counts against the vertex at its far end, kept strictly inside the span).
    score = vd.copy()
    score[1:] = np.maximum(score[1:], ed[:-1])
    at_last_edge = pos == last - 1
    score = np.where(at_last_edge, np.maximum(score, ed), score)
    score = np.where(interior, score, 0.0)
    top = np.maximum.reduceat(score, first)
    cand = np.where(score >= top[rep], pos, total + 1)
    split_pos = np.minimum.reduceat(cand, first)
    split_pos = np.clip(split_pos, 1, np.maximum(m - 2, 1))
    return out_ctrl, out_err, s + split_pos


def _straight_cubics(p0: np.ndarray, p3: np.ndarray) -> np.ndarray:
    d = p3 - p0
    return np.stack([p0, p0 + d / 3.0, p0 + 2.0 * d / 3.0, p3], axis=1)


def _short_handle_edges(fl: _Flat, s: np.ndarray, e: np.ndarray, tol: float) -> np.ndarray:
    """Cubics for single edges whose normal-length tangent handles strayed too
    far: keep the end tangents (so the chain stays smooth through the anchors)
    but shorten the handles, halving until the curve stays within ``tol`` of
    the edge. Edges that still fail get straight handles."""
    p0, p3 = fl.v[s], fl.v[e]
    t1, t2 = fl.tf[s], fl.tb[e]
    chord = p3 - p0
    clen = np.hypot(chord[:, 0], chord[:, 1])
    l2 = np.maximum(clen * clen, _EPS)
    out = _straight_cubics(p0, p3)
    todo = np.ones(len(s), dtype=bool)
    h = clen / 3.0
    for _ in range(10):
        c1 = p0 + t1 * h[:, None]
        c2 = p3 + t2 * h[:, None]
        worst = np.zeros(len(s))
        for u in (0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9):
            w = 1.0 - u
            q = (w**3) * p0 + (3 * w * w * u) * c1 + (3 * w * u * u) * c2 + (u**3) * p3
            rel = q - p0
            t = np.clip(np.sum(rel * chord, axis=1) / l2, 0.0, 1.0)
            off = rel - t[:, None] * chord
            worst = np.maximum(worst, np.hypot(off[:, 0], off[:, 1]))
        good = todo & (worst <= 0.25 * tol)
        out[good] = np.stack([p0, c1, c2, p3], axis=1)[good]
        todo &= ~good
        if not todo.any():
            break
        h = h * 0.5
    return out


def _fit_top_down(fl: _Flat, s: np.ndarray, e: np.ndarray, tol: float):
    res_s: list[np.ndarray] = []
    res_e: list[np.ndarray] = []
    res_c: list[np.ndarray] = []
    while len(s):
        ctrl, err, split = _fit_spans(fl, s, e, tol)
        ok = err <= tol
        single = (e - s) == 1
        fallback = ~ok & single
        if fallback.any():
            ctrl[fallback] = _short_handle_edges(fl, s[fallback], e[fallback], tol)
            ok = ok | fallback
        if ok.any():
            res_s.append(s[ok])
            res_e.append(e[ok])
            res_c.append(ctrl[ok])
        bad = ~ok
        sp = split[bad]
        s, e = np.concatenate([s[bad], sp]), np.concatenate([sp, e[bad]])
    return np.concatenate(res_s), np.concatenate(res_e), np.concatenate(res_c)


def _merge_spans(fl: _Flat, s: np.ndarray, e: np.ndarray, ctrl: np.ndarray, tol: float):
    """Merge neighbouring spans of one run wherever a single cubic still passes.
    Pairs are tried on alternating parities so they never overlap; a pair that
    failed is not tried again until one of its spans changes."""
    tried = np.zeros(len(s), dtype=bool)
    for _ in range(64):
        accepted = False
        for phase in (0, 1):
            n = len(s)
            j = np.arange(phase, n - 1, 2)
            j = j[(e[j] == s[j + 1]) & ~tried[j]]
            if len(j) == 0:
                continue
            mc, me, _split = _fit_spans(fl, s[j], e[j + 1], tol)
            ok = me <= tol
            tried[j[~ok]] = True
            if not ok.any():
                continue
            accepted = True
            jj = j[ok]
            e[jj] = e[jj + 1]
            ctrl[jj] = mc[ok]
            tried[jj] = False
            left = jj[jj > 0] - 1
            tried[left] = False
            keep = np.ones(n, dtype=bool)
            keep[jj + 1] = False
            s, e, ctrl, tried = s[keep], e[keep], ctrl[keep], tried[keep]
        if not accepted:
            break
    return s, e, ctrl


def fit_beziers_fast(
    polylines, tolerance: float, closed: bool, corner_angle_deg: float = 60.0
) -> list[Subpath]:
    """:func:`fit_bezier_fast` for many polylines at once (all open or all
    closed). The work is shared across contours, which is where the speed
    comes from; the result for each polyline is the same as fitting it alone."""
    arrs = [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in polylines]
    n_poly = len(arrs)
    out: list[Subpath | None] = [None] * n_poly
    if n_poly == 0:
        return []
    # Spans are accepted only inside _ACCEPT of the tolerance. The fit error is
    # one-sided on average (curves bulge between vertices), so using the whole
    # allowance shifts band areas measurably; this share keeps them close.
    tol = max(float(tolerance), 1e-9) * _ACCEPT

    lens = np.array([len(a) for a in arrs], dtype=np.int64)
    pts = np.concatenate(arrs, axis=0)
    cid = np.repeat(np.arange(n_poly), lens)
    start0 = np.cumsum(lens) - lens
    keep = np.ones(len(pts), dtype=bool)
    if len(pts) > 1:
        keep[1:] = np.any(np.abs(np.diff(pts, axis=0)) > _EPS, axis=1)
    keep[start0[lens > 0]] = True
    pts, cid = pts[keep], cid[keep]
    cnt = np.bincount(cid, minlength=n_poly)
    off = np.cumsum(cnt) - cnt
    if closed:
        has2 = cnt > 1
        li = (off + cnt - 1)[has2]
        same = np.all(np.abs(pts[li] - pts[off[has2]]) <= _EPS, axis=1)
        drop = li[same]
        if len(drop):
            keep = np.ones(len(pts), dtype=bool)
            keep[drop] = False
            pts, cid = pts[keep], cid[keep]
            cnt = np.bincount(cid, minlength=n_poly)
            off = np.cumsum(cnt) - cnt

    degenerate = cnt < 3
    for k in np.flatnonzero(degenerate):
        out[int(k)] = _straight_chain(pts[off[k] : off[k] + cnt[k]], closed)
    good_ids = np.flatnonzero(~degenerate)
    if len(good_ids) == 0:
        return out  # type: ignore[return-value]
    vmask = ~degenerate[cid]
    pts, cid = pts[vmask], cid[vmask]
    gmap = np.cumsum(~degenerate) - 1
    g = gmap[cid]  # contour index among the good ones
    n_g = len(good_ids)
    n_c = cnt[good_ids]
    o_c = np.cumsum(n_c) - n_c
    total_v = len(pts)
    ar = np.arange(total_v)
    is_first = np.zeros(total_v, dtype=bool)
    is_first[o_c] = True
    is_last = np.zeros(total_v, dtype=bool)
    is_last[o_c + n_c - 1] = True

    # -- corners ------------------------------------------------------------
    prev_i = np.where(is_first, o_c[g] + n_c[g] - 1, ar - 1) if closed else np.maximum(ar - 1, 0)
    next_i = np.where(is_last, o_c[g], ar + 1) if closed else np.minimum(ar + 1, total_v - 1)
    v_in = pts - pts[prev_i]
    v_out = pts[next_i] - pts
    cosang = np.sum(v_in * v_out, axis=1) / np.maximum(
        np.hypot(v_in[:, 0], v_in[:, 1]) * np.hypot(v_out[:, 0], v_out[:, 1]), _EPS
    )
    turn = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    corner = turn > corner_angle_deg
    if not closed:
        corner &= ~(is_first | is_last)
    n_cor = np.bincount(g[corner], minlength=n_g)
    run_start = corner.copy()
    if closed:
        run_start[o_c[n_cor == 0]] = True
    else:
        run_start[o_c] = True

    # -- runs -----------------------------------------------------------------
    rs = np.flatnonzero(run_start)
    rg = g[rs]
    n_run = len(rs)
    ls = rs - o_c[rg]
    first_run = np.searchsorted(rg, np.arange(n_g))
    nxt = np.empty(n_run, dtype=np.int64)
    nxt[:-1] = rs[1:]
    nxt[-1] = 0
    same_c = np.zeros(n_run, dtype=bool)
    same_c[:-1] = rg[1:] == rg[:-1]
    if closed:
        wrap_len = (n_c[rg] - ls) + ls[first_run[rg]] + 1
    else:
        wrap_len = n_c[rg] - ls
    rl = np.where(same_c, nxt - rs + 1, wrap_len)
    rfirst = np.cumsum(rl) - rl
    rlast = rfirst + rl - 1
    tot = int(rl.sum())
    rr = np.repeat(np.arange(n_run), rl)
    jj = np.arange(tot) - rfirst[rr]
    local = ls[rr] + jj
    if closed:
        local = local % n_c[rg][rr]
    v = pts[o_c[rg][rr] + local]

    # -- tangents ---------------------------------------------------------------
    t_ar = np.arange(tot)
    pi = np.maximum(t_ar - 1, 0)
    ni = np.minimum(t_ar + 1, tot - 1)
    smooth_closed = np.zeros(n_run, dtype=bool)
    if closed:
        smooth_closed = n_cor[rg] == 0
        sc = np.flatnonzero(smooth_closed)
        pi[rfirst[sc]] = rlast[sc] - 1
        ni[rlast[sc]] = rfirst[sc] + 1
    h1 = np.maximum(np.hypot(*(v - v[pi]).T), _EPS)
    h2 = np.maximum(np.hypot(*(v[ni] - v).T), _EPS)
    d1 = (v - v[pi]) / h1[:, None]
    d2 = (v[ni] - v) / h2[:, None]
    tt = _unit_rows((h2[:, None] * d1 + h1[:, None] * d2) / (h1 + h2)[:, None], d2)
    tf, tb = tt.copy(), -tt
    ns = np.flatnonzero(~smooth_closed)
    a, b = rfirst[ns], rlast[ns]
    tf[a] = _unit_rows(v[a + 1] - v[a], v[b] - v[a])
    tb[b] = _unit_rows(v[b - 1] - v[b], v[a] - v[b])
    fl = _Flat(v, tf, tb)

    # -- seeds: a run that returns to its start needs an interior anchor ----------
    loop = np.hypot(*(v[rlast] - v[rfirst]).T) <= _EPS
    seed = np.zeros(n_run, dtype=np.int64)
    if loop.any():
        dist = np.hypot(*(v - v[rfirst][rr]).T)
        mx = np.maximum.reduceat(dist, rfirst)
        cand = np.where(dist >= mx[rr], jj, tot + 1)
        seed = rfirst + np.minimum.reduceat(cand, rfirst)
    lp = np.flatnonzero(loop)
    nl = np.flatnonzero(~loop)
    s0 = np.concatenate([rfirst[nl], rfirst[lp], seed[lp]])
    e0 = np.concatenate([rlast[nl], seed[lp], rlast[lp]])
    # Long ranges start as several spans of about _STRIDE vertices: far fewer
    # splitting rounds than halving a whole contour from the top.
    n_each = np.maximum(1, np.rint((e0 - s0) / _STRIDE).astype(np.int64))
    owner = np.repeat(np.arange(len(s0)), n_each)
    k = np.arange(len(owner)) - (np.cumsum(n_each) - n_each)[owner]
    span = (e0 - s0)[owner]
    cuts = s0[owner][:, None] + np.rint(np.stack([k, k + 1], axis=1) * (span / n_each[owner])[:, None]).astype(np.int64)
    s0, e0 = cuts[:, 0], cuts[:, 1]

    s, e, ctrl = _fit_top_down(fl, s0, e0, tol)
    order = np.argsort(s, kind="stable")
    s, e, ctrl = s[order], e[order], ctrl[order]
    s, e, ctrl = _merge_spans(fl, s, e, ctrl, tol)

    # -- assemble -------------------------------------------------------------------
    sp_g = rg[np.searchsorted(rfirst, s, side="right") - 1]
    bounds = np.searchsorted(sp_g, np.arange(n_g + 1))
    for gi in range(n_g):
        lo, hi = int(bounds[gi]), int(bounds[gi + 1])
        c = ctrl[lo:hi]
        flat = np.empty((3 * (hi - lo) + 1, 2))
        flat[0] = c[0, 0]
        flat[1:] = c[:, 1:].reshape(-1, 2)
        if closed:
            flat[-1] = flat[0]
        out[int(good_ids[gi])] = Subpath(flat, closed=closed, curved=True)
    return out  # type: ignore[return-value]


def fit_bezier_fast(points: np.ndarray, tolerance: float, closed: bool, corner_angle_deg: float = 60.0) -> Subpath:
    """Fast vectorised counterpart of :func:`fit_bezier`, with the same
    guarantees: ``Subpath(curved=True)``; every input vertex within
    ``tolerance`` of the curve; between vertices the curve stays within
    ``tolerance`` of the input polyline (no loops or overshoots); vertices
    where the polyline turns by more than ``corner_angle_deg`` stay sharp
    corners; a closed chain ends on its first anchor; degenerate input gives
    straight segments as cubics.

    It is not the same curve as fit_bezier's: tangents come from the data at
    each anchor rather than from the fit, so the two agree on tolerance, not on
    node positions. For many contours use :func:`fit_beziers_fast`.
    """
    return fit_beziers_fast([points], tolerance, closed, corner_angle_deg)[0]
