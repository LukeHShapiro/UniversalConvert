"""Tests for universalconvert.curves against analytic shapes and a
brute-force distance computation written here, independent of the code."""

from __future__ import annotations

import sys
import time

import numpy as np
import pytest

from universalconvert.curves import fit_bezier, fit_bezier_fast, fit_beziers_fast, polygon_area, simplify
from universalconvert.model import Layer, Subpath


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


# -- fit_bezier_fast ---------------------------------------------------------


def between_error(pts: np.ndarray, sub: Subpath) -> float:
    """Worst distance of the fitted curve to the input polyline (the other
    direction from curve_error: catches loops and overshoots between vertices)."""
    flat = sub.flatten(0.0005)
    return float(dist_to_polyline(flat, pts, sub.closed).max())


def polyline_turns(pts: np.ndarray) -> np.ndarray:
    """Turning angle in degrees at each vertex of a closed polyline."""
    a = pts - np.roll(pts, 1, axis=0)
    b = np.roll(pts, -1, axis=0) - pts
    c = (a * b).sum(1) / np.maximum(np.hypot(*a.T) * np.hypot(*b.T), 1e-300)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def test_fast_circle_is_few_segments_and_on_tolerance():
    pts = circle(240, r=10.0)
    sub = fit_bezier_fast(pts, 0.01, closed=True)
    assert sub.curved and sub.closed
    assert np.array_equal(sub.points[0], sub.points[-1])
    assert (len(sub.points) - 1) % 3 == 0
    assert sub.segment_count <= 24  # 240 vertices, a couple of dozen cubics at most
    assert curve_error(pts, sub) <= 0.01 + 5e-4
    assert between_error(pts, sub) <= 0.01 + 5e-4
    r = np.hypot(*sub.flatten(0.001).T)
    assert np.abs(r - 10.0).max() < 0.02  # the curve is the circle, not just near its vertices
    assert abs(sub.signed_area(0.001)) == pytest.approx(np.pi * 100, rel=2e-3)


@pytest.mark.parametrize("tol", [0.05, 0.2])
def test_fast_every_vertex_within_tolerance_on_noisy_curve(tol):
    rng = np.random.default_rng(3)
    t = np.linspace(0, 4 * np.pi, 400)
    pts = np.column_stack([t * 2, 5 * np.sin(t) + 0.03 * rng.standard_normal(len(t))])
    sub = fit_bezier_fast(pts, tol, closed=False)
    assert not sub.closed and sub.curved
    assert np.allclose(sub.points[0], pts[0]) and np.allclose(sub.points[-1], pts[-1])
    assert curve_error(pts, sub) <= tol + 5e-4
    assert between_error(pts, sub) <= tol + 5e-4
    assert sub.segment_count < len(pts) // 4


def test_fast_stays_near_the_polyline_between_vertices():
    # sparse vertices on a long straight run then a gentle bend, and a sharp-ish
    # zig-zag: the curve must not swing out between vertices
    pts = np.array([[0, 0], [30, 0], [60, 1], [90, 4], [120, 9]], dtype=float)
    sub = fit_bezier_fast(pts, 0.05, closed=False)
    assert between_error(pts, sub) <= 0.05 + 5e-4
    zig = np.array([[0, 0], [10, 3], [20, -3], [30, 3], [40, -3], [50, 0]], dtype=float)
    sub = fit_bezier_fast(zig, 0.05, closed=False, corner_angle_deg=170.0)
    assert curve_error(zig, sub) <= 0.05 + 5e-4
    assert between_error(zig, sub) <= 0.05 + 5e-4


def test_fast_square_keeps_corners_sharp():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)
    sub = fit_bezier_fast(sq, 0.01, closed=True)
    assert sub.segment_count == 4
    anchors = sub.points[::3]
    assert {tuple(a) for a in anchors} == {(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)}
    flat = sub.flatten(0.001)
    assert flat.min() >= -1e-9 and flat.max() <= 10 + 1e-9  # no bulge outside the square
    assert abs(sub.signed_area(0.001)) == pytest.approx(100.0, rel=1e-6)


def test_fast_dense_square_with_extra_points_on_edges():
    t = np.linspace(0, 1, 20, endpoint=False)
    sq = np.vstack([
        np.column_stack([t * 10, np.zeros(20)]),
        np.column_stack([np.full(20, 10.0), t * 10]),
        np.column_stack([10 - t * 10, np.full(20, 10.0)]),
        np.column_stack([np.zeros(20), 10 - t * 10]),
    ])
    sub = fit_bezier_fast(sq, 0.01, closed=True)
    assert sub.segment_count == 4
    assert curve_error(sq, sub) <= 0.01 + 5e-4
    assert between_error(sq, sub) <= 0.01 + 5e-4


def test_fast_rounded_square_keeps_only_its_four_corners():
    # straight sides, quarter-circle corners of radius 2 (smooth), then a real
    # square whose corners must survive: here only turn angles above 60 degrees count
    t = np.linspace(0, np.pi / 2, 12)
    r = 2.0
    corners = [((8, 8), 0.0), ((2, 8), np.pi / 2), ((2, 2), np.pi), ((8, 2), 3 * np.pi / 2)]
    parts = []
    for (cx, cy), a0 in corners:
        parts.append(np.column_stack([cx + r * np.cos(a0 + t), cy + r * np.sin(a0 + t)]))
    pts = np.vstack(parts)
    sub = fit_bezier_fast(pts, 0.01, closed=True)
    assert curve_error(pts, sub) <= 0.01 + 5e-4
    assert between_error(pts, sub) <= 0.01 + 5e-4
    # the straight sides join the arcs smoothly: no anchor turns by more than 5 degrees
    assert max(join_turns(sub)) < 5.0


def test_fast_corner_angle_threshold():
    pts = np.array([[0, 0], [5, 0], [10, 0], [15, 5], [20, 10], [25, 15]], dtype=float)
    sharp = fit_bezier_fast(pts, 0.05, closed=False, corner_angle_deg=30.0)
    assert any(np.allclose(a, [10, 0]) for a in sharp.points[::3])
    assert max(join_turns(sharp)) == pytest.approx(45.0, abs=1.0)
    assert curve_error(pts, sharp) <= 0.05 + 5e-4
    smooth = fit_bezier_fast(pts, 0.05, closed=False, corner_angle_deg=60.0)
    assert max(join_turns(smooth)) < 5.0  # 45 degrees is below the default: not a corner
    ell = np.array([[0, 0], [5, 0], [10, 0], [10, 5], [10, 10]], dtype=float)
    sub = fit_bezier_fast(ell, 0.05, closed=False)
    assert any(np.allclose(a, [10, 0]) for a in sub.points[::3])
    assert max(join_turns(sub)) == pytest.approx(90.0, abs=1.0)


def test_fast_smooth_curve_is_tangent_continuous():
    sub = fit_bezier_fast(circle(400, r=10.0), 0.003, closed=True)
    assert sub.segment_count >= 4
    assert max(join_turns(sub)) < 3.0
    # including the seam where the closed chain starts and ends
    p = sub.points
    u, v = p[-1] - p[-2], p[1] - p[0]
    assert np.degrees(np.arccos((u @ v) / (np.hypot(*u) * np.hypot(*v)))) < 3.0
    t = np.linspace(0, np.pi, 300)
    arc = np.column_stack([20 * np.cos(t), 20 * np.sin(t)])
    sub = fit_bezier_fast(arc, 0.003, closed=False)
    assert sub.segment_count >= 2 and max(join_turns(sub)) < 3.0


def test_fast_closed_accepts_repeated_closing_vertex():
    pts = circle(100)
    a = fit_bezier_fast(pts, 0.02, True)
    b = fit_bezier_fast(np.vstack([pts, pts[:1]]), 0.02, True)
    assert a.points.shape == b.points.shape and np.allclose(a.points, b.points)


def test_fast_degenerate_inputs_are_straight_cubics():
    one = fit_bezier_fast(np.array([[3.0, 4.0]]), 0.1, closed=False)
    assert one.curved and np.allclose(one.points, [[3, 4]] * 4)
    same = fit_bezier_fast(np.array([[3.0, 4.0]] * 5), 0.1, closed=True)
    assert same.curved and np.allclose(same.points, [[3, 4]] * 4)
    two = fit_bezier_fast(np.array([[0.0, 0.0], [9.0, 0.0]]), 0.1, closed=False)
    assert two.segment_count == 1
    assert np.allclose(two.points, [[0, 0], [3, 0], [6, 0], [9, 0]])
    dup = fit_bezier_fast(np.array([[0.0, 0.0], [0.0, 0.0], [9.0, 0.0], [9.0, 0.0]]), 0.1, closed=False)
    assert dup.segment_count == 1
    closed2 = fit_bezier_fast(np.array([[0.0, 0.0], [9.0, 0.0]]), 0.1, closed=True)
    assert closed2.closed and closed2.segment_count == 2
    assert np.array_equal(closed2.points[0], closed2.points[-1])


def test_fast_collinear_points():
    pts = np.column_stack([np.linspace(0, 10, 30), np.linspace(0, 10, 30)])
    sub = fit_bezier_fast(pts, 0.01, closed=False)
    assert sub.segment_count == 1
    assert curve_error(pts, sub) < 1e-6


def test_fast_triangle_and_thin_shapes_do_not_break():
    tri = np.array([[0, 0], [10, 0], [5, 8]], dtype=float)
    sub = fit_bezier_fast(tri, 0.01, closed=True)
    assert sub.segment_count == 3 and curve_error(tri, sub) < 1e-6
    sliver = np.array([[0, 0], [20, 0.01], [40, 0], [20, -0.01]], dtype=float)
    sub = fit_bezier_fast(sliver, 0.005, closed=True)
    assert curve_error(sliver, sub) <= 0.005 + 5e-4
    assert between_error(sliver, sub) <= 0.005 + 5e-4
    # a figure of eight touching itself at one point, and a spiral
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    eight = np.column_stack([10 * np.sin(t), 5 * np.sin(2 * t)])
    sub = fit_bezier_fast(eight, 0.02, closed=True)
    assert curve_error(eight, sub) <= 0.02 + 5e-4
    assert between_error(eight, sub) <= 0.02 + 5e-4


def test_fast_large_polyline_finishes_and_is_not_recursive():
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(300)
    try:
        pts = circle(20_000, r=300.0)
        t0 = time.time()
        sub = fit_bezier_fast(pts, 0.05, closed=True)
        dt = time.time() - t0
    finally:
        sys.setrecursionlimit(old)
    assert dt < 5.0
    assert curve_error(pts[::40], sub) <= 0.05 + 5e-4


def test_fast_batch_equals_one_at_a_time():
    rng = np.random.default_rng(11)
    shapes = []
    for k in range(25):
        n = int(rng.integers(3, 60))
        ang = np.sort(rng.uniform(0, 2 * np.pi, n))
        rad = 5 + 2 * rng.random(n)
        shapes.append(np.column_stack([rad * np.cos(ang), rad * np.sin(ang)]) + rng.uniform(-50, 50, 2))
    shapes.append(np.array([[1.0, 1.0]]))  # degenerate ones mixed in
    shapes.append(np.array([[0.0, 0.0], [3.0, 0.0]]))
    for closed in (True, False):
        batch = fit_beziers_fast(shapes, 0.03, closed)
        assert len(batch) == len(shapes)
        for pts, b in zip(shapes, batch):
            a = fit_bezier_fast(pts, 0.03, closed)
            assert a.points.shape == b.points.shape and np.allclose(a.points, b.points, atol=1e-9)
    assert fit_beziers_fast([], 0.03, True) == []


def test_fast_random_closed_and_open_chains_respect_tolerance():
    rng = np.random.default_rng(5)
    for trial in range(12):
        n = int(rng.integers(5, 120))
        closed = bool(trial % 2)
        ang = np.sort(rng.uniform(0, 2 * np.pi, n))
        pts = np.column_stack([10 * np.cos(ang), 7 * np.sin(ang)]) + 0.15 * rng.standard_normal((n, 2))
        tol = 0.08
        sub = fit_bezier_fast(pts, tol, closed)
        assert curve_error(pts, sub) <= tol + 5e-4
        assert between_error(pts, sub) <= tol + 5e-4
        assert sub.closed == closed
        if closed:
            assert np.array_equal(sub.points[0], sub.points[-1])
        else:
            assert np.allclose(sub.points[0], pts[0]) and np.allclose(sub.points[-1], pts[-1])


# -- fit_bezier_fast on real photographs ---------------------------------------

_PHOTO_CACHE: dict = {}


def photo_contours(name: str, width_px: int, height_px: int, levels: int, simplify_mm: float = 0.03):
    """Closed polylines from tracing a real photograph, as tone.py produces them
    (10 px/mm). Returns (list of per-threshold lists of polylines, width_mm, height_mm)."""
    key = (name, width_px, height_px, levels, simplify_mm)
    if key in _PHOTO_CACHE:
        return _PHOTO_CACHE[key]
    from PIL import Image
    from skimage import data as skdata

    from universalconvert import tone
    from universalconvert.prep import Prepared
    from universalconvert.settings import BandSettings

    if name == "camera":
        img = Image.fromarray(skdata.camera())
    else:
        img = Image.fromarray(skdata.astronaut()).convert("L")
    img = img.resize((width_px, height_px), Image.LANCZOS)
    grey = np.asarray(img, dtype=np.float32) / 255.0
    prep = Prepared(grey=grey, width_mm=width_px / 10.0, height_mm=height_px / 10.0, px_per_mm=10.0)
    bs = BandSettings(levels=levels, simplify_mm=simplify_mm)
    cont = tone.threshold_contours(prep, tone.compute_thresholds(grey, bs), bs)
    out = ([[s.points for s in c] for c in cont], width_px / 10.0, height_px / 10.0)
    _PHOTO_CACHE[key] = out
    return out


@pytest.mark.parametrize("name,w,h", [("camera", 1000, 750), ("astronaut", 800, 800)])
def test_fast_real_photo_contours_respect_tolerance(name, w, h):
    by_thr, _, _ = photo_contours(name, w, h, 6)
    polys = [p for c in by_thr for p in c]
    assert len(polys) > 50
    tol = 0.02
    subs = fit_beziers_fast(polys, tol, True)
    assert all(s.curved and s.closed and np.array_equal(s.points[0], s.points[-1]) for s in subs)
    # check the largest contours exhaustively (brute-force distances)
    biggest = sorted(range(len(polys)), key=lambda i: -len(polys[i]))[:6]
    for i in biggest:
        assert curve_error(polys[i], subs[i]) <= tol + 5e-4
        assert between_error(polys[i], subs[i]) <= tol + 5e-4
    # and every contour at its vertices, with the independent flatten + brute-force path
    for i in range(0, len(polys), 7):
        assert curve_error(polys[i], subs[i]) <= tol + 5e-4
    # smooth through the anchors except at real corners: wherever the chain turns
    # by more than a few degrees, the input polyline turns by more than 60 there,
    # and every such polyline corner is an anchor
    smooth_joins = 0
    all_joins = 0
    for poly, sub in zip(polys, subs):
        turn = polyline_turns(poly)
        corner_pts = poly[turn > 60.0]
        anchors = sub.points[::3][:-1]
        a = sub.points
        for i in range(3, len(a) - 1, 3):
            u, v = a[i] - a[i - 1], a[i + 1] - a[i]
            nu, nv = np.hypot(*u), np.hypot(*v)
            if nu < 1e-9 or nv < 1e-9:
                continue
            all_joins += 1
            ang = np.degrees(np.arccos(np.clip(u @ v / (nu * nv), -1, 1)))
            if ang > 5.0:
                assert len(corner_pts) and np.hypot(*(corner_pts - a[i]).T).min() < 1e-9
            else:
                smooth_joins += 1
        for c in corner_pts:
            assert np.hypot(*(anchors - c).T).min() < 1e-9
    assert smooth_joins > 0.6 * all_joins


@pytest.mark.parametrize("name,w,h", [("camera", 1000, 750), ("astronaut", 800, 800)])
def test_fast_real_photo_bands_match_the_polyline_bands(name, w, h):
    """Rendering the fitted contours with rasterize.py gives the same bands as
    rendering the polylines they were fitted to."""
    from universalconvert import rasterize, tone

    by_thr, wmm, hmm = photo_contours(name, w, h, 6)
    poly_subs = [[Subpath(p, closed=True, curved=False) for p in c] for c in by_thr]
    fit_subs = []
    for c in by_thr:
        subs = fit_beziers_fast(c, 0.02, True)
        for s in subs:
            np.clip(s.points[:, 0], 0.0, wmm, out=s.points[:, 0])
            np.clip(s.points[:, 1], 0.0, hmm, out=s.points[:, 1])
        fit_subs.append(subs)
    bands_p = tone.band_regions(poly_subs, "separate")
    bands_f = tone.band_regions(fit_subs, "separate")
    assert len(bands_p) == len(bands_f)
    for k, (bp, bf) in enumerate(zip(bands_p, bands_f)):
        a = rasterize.fill_coverage(Layer("p", (0, 0, 0), "fill", bp), wmm, hmm, 20.0) > 0.5
        b = rasterize.fill_coverage(Layer("f", (0, 0, 0), "fill", bf), wmm, hmm, 20.0) > 0.5
        union = int((a | b).sum())
        if union == 0:
            continue
        assert (a & b).sum() / union >= 0.98, f"band {k}"


def test_fast_is_much_faster_and_not_much_bigger_on_a_traced_photograph():
    by_thr, _, _ = photo_contours("camera", 1000, 750, 8)
    polys = [p for c in by_thr for p in c]
    tol = 0.02
    t0 = time.perf_counter()
    old = [fit_bezier(p, tol, True) for p in polys]
    t_old = time.perf_counter() - t0
    t_fast = np.inf
    for _ in range(3):  # best of three: a noisy machine only ever makes a run slower
        t0 = time.perf_counter()
        new = fit_beziers_fast(polys, tol, True)
        t_fast = min(t_fast, time.perf_counter() - t0)
    assert t_old / t_fast >= 5.0, f"only {t_old / t_fast:.1f}x faster (measured ~20x)"
    nodes_old = sum(s.node_count for s in old)
    nodes_new = sum(s.node_count for s in new)
    assert nodes_new <= 1.5 * nodes_old
