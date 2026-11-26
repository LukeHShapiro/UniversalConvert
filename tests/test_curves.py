"""Tests for universalconvert.curves against analytic shapes and a
brute-force distance computation written here, independent of the code."""

from __future__ import annotations

import sys
import time

import numpy as np
import pytest

from universalconvert.curves import fit_bezier, polygon_area, simplify
from universalconvert.model import Subpath


def dist_to_polyline(points: np.ndarray, poly: np.ndarray, closed: bool) -> np.ndarray:
    """Distance of each point to a polyline, by brute force over all edges."""
    a = poly
    b = np.roll(poly, -1, axis=0) if closed else poly[1:]
    a = a if closed else poly[:-1]
    d = b - a
    l2 = np.maximum((d * d).sum(1), 1e-300)
    out = np.empty(len(points))
    for lo in range(0, len(points), 256):
        p = points[lo : lo + 256, None, :]
        t = np.clip(((p - a) * d).sum(2) / l2, 0, 1)
        proj = a + t[..., None] * d
        out[lo : lo + 256] = np.hypot(*(p - proj).transpose(2, 0, 1)).min(axis=1)
    return out


def circle(n: int, r: float = 10.0, cx: float = 0.0, cy: float = 0.0) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


# -- polygon_area ------------------------------------------------------------


def test_polygon_area_known_shapes():
    assert polygon_area(np.array([[0, 0], [2, 0], [2, 3], [0, 3]])) == pytest.approx(6.0)
    assert polygon_area(np.array([[0, 3], [2, 3], [2, 0], [0, 0]])) == pytest.approx(6.0)  # unsigned
    assert polygon_area(np.array([[0, 0], [4, 0], [0, 3]])) == pytest.approx(6.0)
    assert polygon_area(circle(2000, 5.0)) == pytest.approx(np.pi * 25, rel=1e-4)
    assert polygon_area(np.array([[0, 0], [1, 1]])) == 0.0
    assert polygon_area(np.array([[0, 0], [1, 1], [2, 2]])) == pytest.approx(0.0)


# -- simplify ----------------------------------------------------------------


def test_simplify_zero_tolerance_is_identity():
    pts = circle(50)
    assert np.array_equal(simplify(pts, 0.0, True), pts)
    assert np.array_equal(simplify(pts, -1.0, False), pts)


def test_simplify_removes_collinear_points_open():
    pts = np.column_stack([np.linspace(0, 10, 50), np.linspace(0, 5, 50)])
    out = simplify(pts, 1e-6, False)
    assert np.array_equal(out, pts[[0, -1]])


def test_simplify_keeps_corners_closed():
    # a square sampled densely along its edges
    t = np.linspace(0, 1, 25, endpoint=False)
    sq = np.vstack([
        np.column_stack([t * 10, np.zeros(25)]),
        np.column_stack([np.full(25, 10.0), t * 10]),
        np.column_stack([10 - t * 10, np.full(25, 10.0)]),
        np.column_stack([np.zeros(25), 10 - t * 10]),
    ])
    out = simplify(sq, 0.01, True)
    assert len(out) == 4
    assert {tuple(p) for p in out} == {(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)}


@pytest.mark.parametrize("closed", [True, False])
@pytest.mark.parametrize("tol", [0.05, 0.3, 1.0])
def test_simplify_respects_tolerance(closed, tol):
    rng = np.random.default_rng(7)
    t = np.linspace(0, 2 * np.pi, 600, endpoint=not closed)
    pts = np.column_stack([
        10 * np.cos(t) + 0.2 * rng.standard_normal(len(t)),
        6 * np.sin(2 * t) + 0.2 * rng.standard_normal(len(t)),
    ])
    out = simplify(pts, tol, closed)
    assert len(out) < len(pts)
    assert dist_to_polyline(pts, out, closed).max() <= tol + 1e-9
    # every kept vertex is an input vertex, in order
    idx = [int(np.flatnonzero((pts == p).all(1))[0]) for p in out]
    assert idx == sorted(idx)


def test_simplify_is_minimal_on_a_triangle_wave():
    # a zig-zag of amplitude 1: tolerance 0.5 must keep every peak, tolerance 2 none
    x = np.arange(21, dtype=float)
    y = np.where(np.arange(21) % 2 == 0, 0.0, 1.0)
    pts = np.column_stack([x, y])
    assert len(simplify(pts, 0.5, False)) == 21
    assert len(simplify(pts, 2.0, False)) == 2


def test_simplify_minimum_vertex_counts():
    tiny = np.array([[0, 0], [0.001, 0], [0.0, 0.001], [0.001, 0.001]], dtype=float)
    out = simplify(tiny, 10.0, True)
    assert len(out) >= 3
    out = simplify(tiny, 10.0, False)
    assert len(out) == 2
    two = np.array([[0.0, 0.0], [1.0, 1.0]])
    assert len(simplify(two, 5.0, False)) == 2


def test_simplify_100k_vertices_fast_and_not_recursive():
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(200)  # recursion would blow up long before 100k
    try:
        pts = circle(100_000, r=500.0)
        t0 = time.time()
        out = simplify(pts, 0.05, True)
        dt = time.time() - t0
    finally:
        sys.setrecursionlimit(old)
    assert dt < 3.0
    assert 50 < len(out) < 5000
    # sagitta bound for a circle: chord error <= tolerance means dropped points are near
    sub = pts[::50]
    assert dist_to_polyline(sub, out, True).max() <= 0.05 + 1e-9


def test_simplify_pathological_path_one_vertex_each_scale():
    # spiral forces deep splitting; just must finish with a valid in-tolerance result
    t = np.linspace(0, 40 * np.pi, 20_000)
    pts = np.column_stack([t * np.cos(t), t * np.sin(t)])
    out = simplify(pts, 0.5, False)
    assert dist_to_polyline(pts[::10], out, False).max() <= 0.5 + 1e-9


# -- fit_bezier --------------------------------------------------------------


def curve_error(pts: np.ndarray, sub: Subpath) -> float:
    flat = sub.flatten(0.0005)
    return float(dist_to_polyline(pts, flat, sub.closed).max())


def test_fit_bezier_circle_is_few_segments_and_on_tolerance():
    pts = circle(240, r=10.0)
    sub = fit_bezier(pts, 0.01, closed=True)
    assert sub.curved and sub.closed
    assert np.array_equal(sub.points[0], sub.points[-1])
    assert (len(sub.points) - 1) % 3 == 0
    assert sub.segment_count <= 16  # 240 vertices, a handful of cubics
    assert curve_error(pts, sub) <= 0.01 + 5e-4
    # the curve is the circle: every flattened sample lies near radius 10
    r = np.hypot(*sub.flatten(0.001).T)
    assert np.abs(r - 10.0).max() < 0.02
    assert abs(sub.signed_area(0.001)) == pytest.approx(np.pi * 100, rel=2e-3)


def test_fit_bezier_every_vertex_within_tolerance_on_noisy_curve():
    rng = np.random.default_rng(3)
    t = np.linspace(0, 4 * np.pi, 400)
    pts = np.column_stack([t * 2, 5 * np.sin(t) + 0.03 * rng.standard_normal(len(t))])
    for tol in (0.05, 0.2):
        sub = fit_bezier(pts, tol, closed=False)
        assert not sub.closed and sub.curved
        assert np.allclose(sub.points[0], pts[0]) and np.allclose(sub.points[-1], pts[-1])
        assert curve_error(pts, sub) <= tol + 5e-4
        assert sub.segment_count < len(pts) // 6


def test_fit_bezier_stays_near_the_polyline_between_vertices():
    # sparse vertices on a long straight run then a gentle bend: the curve must not
    # swing out between vertices
    pts = np.array([[0, 0], [30, 0], [60, 1], [90, 4], [120, 9]], dtype=float)
    sub = fit_bezier(pts, 0.05, closed=False)
    flat = sub.flatten(0.001)
    assert dist_to_polyline(flat, pts, False).max() <= 0.2


def test_fit_bezier_square_keeps_corners_sharp():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)
    sub = fit_bezier(sq, 0.01, closed=True)
    assert sub.segment_count == 4
    anchors = sub.points[::3]
    assert {tuple(a) for a in anchors} == {(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)}
    flat = sub.flatten(0.001)
    assert flat.min() >= -1e-9 and flat.max() <= 10 + 1e-9  # no bulge outside the square
    assert abs(sub.signed_area(0.001)) == pytest.approx(100.0, rel=1e-6)


def test_fit_bezier_dense_square_with_extra_points_on_edges():
    t = np.linspace(0, 1, 20, endpoint=False)
    sq = np.vstack([
        np.column_stack([t * 10, np.zeros(20)]),
        np.column_stack([np.full(20, 10.0), t * 10]),
        np.column_stack([10 - t * 10, np.full(20, 10.0)]),
        np.column_stack([np.zeros(20), 10 - t * 10]),
    ])
    sub = fit_bezier(sq, 0.01, closed=True)
    assert sub.segment_count == 4
    assert curve_error(sq, sub) <= 0.01 + 5e-4


def join_turns(sub: Subpath) -> list[float]:
    """Direction change in degrees at each interior anchor, from the handles."""
    a = sub.points
    out = []
    for i in range(3, len(a) - 1, 3):
        u, v = a[i] - a[i - 1], a[i + 1] - a[i]
        c = (u @ v) / (np.hypot(*u) * np.hypot(*v))
        out.append(float(np.degrees(np.arccos(np.clip(c, -1, 1)))))
    return out


def test_fit_bezier_corner_angle_threshold():
    # one 45 degree turn at (10, 0)
    pts = np.array([[0, 0], [5, 0], [10, 0], [15, 5], [20, 10], [25, 15]], dtype=float)
    sharp = fit_bezier(pts, 0.05, closed=False, corner_angle_deg=30.0)
    assert any(np.allclose(a, [10, 0]) for a in sharp.points[::3])
    assert max(join_turns(sharp)) == pytest.approx(45.0, abs=1.0)
    assert curve_error(pts, sharp) <= 0.05 + 5e-4
    # a 90 degree turn is a corner under the default 60 degrees
    ell = np.array([[0, 0], [5, 0], [10, 0], [10, 5], [10, 10]], dtype=float)
    sub = fit_bezier(ell, 0.05, closed=False)
    assert any(np.allclose(a, [10, 0]) for a in sub.points[::3])
    assert max(join_turns(sub)) == pytest.approx(90.0, abs=1.0)


def test_fit_bezier_smooth_curve_is_tangent_continuous():
    sub = fit_bezier(circle(400, r=10.0), 0.003, closed=True)
    assert sub.segment_count >= 4
    assert max(join_turns(sub)) < 3.0
    t = np.linspace(0, np.pi, 300)
    arc = np.column_stack([20 * np.cos(t), 20 * np.sin(t)])
    sub = fit_bezier(arc, 0.003, closed=False)
    assert sub.segment_count >= 2 and max(join_turns(sub)) < 3.0


def test_fit_bezier_closed_accepts_repeated_closing_vertex():
    pts = circle(100)
    a = fit_bezier(pts, 0.02, True)
    b = fit_bezier(np.vstack([pts, pts[:1]]), 0.02, True)
    assert a.points.shape == b.points.shape and np.allclose(a.points, b.points)


def test_fit_bezier_degenerate_inputs_are_straight_cubics():
    one = fit_bezier(np.array([[3.0, 4.0]]), 0.1, closed=False)
    assert one.curved and np.allclose(one.points, [[3, 4]] * 4)
    same = fit_bezier(np.array([[3.0, 4.0]] * 5), 0.1, closed=True)
    assert same.curved and np.allclose(same.points, [[3, 4]] * 4)
    two = fit_bezier(np.array([[0.0, 0.0], [9.0, 0.0]]), 0.1, closed=False)
    assert two.segment_count == 1
    assert np.allclose(two.points, [[0, 0], [3, 0], [6, 0], [9, 0]])
    dup = fit_bezier(np.array([[0.0, 0.0], [0.0, 0.0], [9.0, 0.0], [9.0, 0.0]]), 0.1, closed=False)
    assert dup.segment_count == 1
    closed2 = fit_bezier(np.array([[0.0, 0.0], [9.0, 0.0]]), 0.1, closed=True)
    assert closed2.closed and closed2.segment_count == 2
    assert np.array_equal(closed2.points[0], closed2.points[-1])


def test_fit_bezier_collinear_points():
    pts = np.column_stack([np.linspace(0, 10, 30), np.linspace(0, 10, 30)])
    sub = fit_bezier(pts, 0.01, closed=False)
    assert sub.segment_count == 1
    assert curve_error(pts, sub) < 1e-6


def test_fit_bezier_large_polyline_finishes():
    pts = circle(20_000, r=300.0)
    t0 = time.time()
    sub = fit_bezier(pts, 0.05, closed=True)
    assert time.time() - t0 < 10.0
    assert curve_error(pts[::40], sub) <= 0.05 + 5e-4
