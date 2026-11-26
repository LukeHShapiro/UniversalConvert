"""Tests for universalconvert.hatch against analytic shapes, a brute-force
distance computation and the independent renderer in rasterize."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from scipy import ndimage

from universalconvert.hatch import hatch_length_mm, hatch_region, travel_length_mm
from universalconvert.model import Layer, Subpath
from universalconvert.rasterize import fill_coverage, line_coverage


def poly(points) -> Subpath:
    return Subpath(np.asarray(points, dtype=float), closed=True)


def ngon(cx, cy, r, n=3000) -> Subpath:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return poly(np.c_[cx + r * np.cos(t), cy + r * np.sin(t)])


def rect(x0, y0, x1, y1) -> Subpath:
    return poly([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def star(cx, cy, r_out, r_in, k=5, rot=0.3) -> Subpath:
    pts = []
    for i in range(2 * k):
        r = r_out if i % 2 == 0 else r_in
        a = rot + i * math.pi / k
        pts.append([cx + r * math.cos(a), cy + r * math.sin(a)])
    return poly(pts)


def area(sub: Subpath) -> float:
    return abs(sub.signed_area())


def dist_to_boundary(pt: np.ndarray, contours) -> float:
    """Brute-force distance from points to the nearest contour edge."""
    best = np.full(len(pt), np.inf)
    for c in contours:
        a = c.points
        b = np.roll(a, -1, axis=0)
        ab = b - a
        denom = (ab ** 2).sum(axis=1)
        denom[denom == 0] = 1.0
        for i in range(len(pt)):
            t = np.clip(((pt[i] - a) * ab).sum(axis=1) / denom, 0.0, 1.0)
            proj = a + t[:, None] * ab
            best[i] = min(best[i], np.hypot(*(pt[i] - proj).T).min())
    return best


def endpoints(segs) -> np.ndarray:
    return np.array([p for s in segs for p in (s.points[0], s.points[-1])])


# ------------------------------------------------------------------ lengths


@pytest.mark.parametrize("spacing", [0.25, 0.5, 1.3])
@pytest.mark.parametrize("angle", [0, 13, 45, 90, 137, 200])
def test_disc_length_is_area_over_spacing(spacing, angle):
    cx, cy, r = 50.3, 40.7, 20.0
    disc = ngon(cx, cy, r)
    segs = hatch_region([disc], spacing, angle)
    # Exact answer for the true circle: the sum of its analytic chords over the
    # page-anchored rows (a Riemann sum, which differs from area/spacing by up
    # to ~0.5% for coarse spacing because of the sqrt end behaviour).
    a = math.radians(angle)
    centre_v = cx * math.sin(a) + cy * math.cos(a)
    k = np.arange(math.floor((centre_v - r) / spacing) - 1, math.ceil((centre_v + r) / spacing) + 2)
    d = k * spacing - centre_v
    chords = 2 * np.sqrt(np.clip(r * r - d * d, 0.0, None))
    assert hatch_length_mm(segs) == pytest.approx(chords.sum(), rel=2e-4)
    assert hatch_length_mm(segs) == pytest.approx(area(disc) / spacing, rel=6e-3)


@pytest.mark.parametrize("angle", [0, 22.5, 60, 90, 171])
def test_annulus_uses_even_odd(angle):
    outer, inner = ngon(60, 60, 30), ngon(60, 60, 12)
    spacing = 0.4
    segs = hatch_region([outer, inner], spacing, angle)
    expected = (area(outer) - area(inner)) / spacing
    assert hatch_length_mm(segs) == pytest.approx(expected, rel=3e-3)
    # Nothing may fall inside the hole.
    mid = np.array([(s.points[0] + s.points[1]) / 2 for s in segs])
    r = np.hypot(mid[:, 0] - 60, mid[:, 1] - 60)
    assert r.min() > 11.9


@pytest.mark.parametrize("angle", [0, 10, 33, 45, 90, 120])
@pytest.mark.parametrize("spacing", [0.3, 0.7])
def test_rotated_square_and_star(angle, spacing):
    sq = poly(
        [[50 + 20 * math.cos(a), 50 + 20 * math.sin(a)] for a in
         (math.radians(25 + 90 * i) for i in range(4))]
    )
    assert area(sq) == pytest.approx(800.0)
    segs = hatch_region([sq], spacing, angle)
    assert hatch_length_mm(segs) == pytest.approx(800.0 / spacing, rel=3e-3)
    st = star(80, 70, 25, 10)
    segs = hatch_region([st], spacing, angle)
    assert hatch_length_mm(segs) == pytest.approx(area(st) / spacing, rel=3e-3)


def test_endpoints_lie_on_the_boundary():
    st = star(80, 70, 25, 10)
    hole = ngon(80, 70, 5, 200)
    for angle in (0, 30, 77):
        segs = hatch_region([st, hole], 0.8, angle)
        assert len(segs) > 20
        d = dist_to_boundary(endpoints(segs), [st, hole])
        assert d.max() < 0.01


def test_segments_are_open_two_point_subpaths_at_the_right_angle():
    segs = hatch_region([rect(10, 10, 60, 40)], 2.0, 45.0)
    assert segs
    for s in segs:
        assert not s.closed and not s.curved and s.points.shape == (2, 2)
        d = s.points[1] - s.points[0]
        # visual anticlockwise 45 degrees on a y-down page: up and to the right
        assert abs(abs(d[0]) - abs(d[1])) < 1e-9


def test_angle_is_anticlockwise_on_a_y_down_page():
    segs = hatch_region([rect(10, 10, 60, 40)], 2.0, 30.0)
    s = segs[0]  # first row runs in the +direction
    d = s.points[1] - s.points[0]
    assert d[0] > 0 and d[1] < 0
    assert math.degrees(math.atan2(-d[1], d[0])) == pytest.approx(30.0, abs=1e-6)


# --------------------------------------------------------------- anchoring


@pytest.mark.parametrize("angle", [0, 30, 90, 118])
def test_rows_are_anchored_to_the_page_origin(angle):
    spacing = 1.7
    a = math.radians(angle)
    normal = np.array([math.sin(a), math.cos(a)])
    left = hatch_region([rect(3.3, 5.1, 40.2, 33.9)], spacing, angle)
    right = hatch_region([rect(22.7, 9.4, 55.1, 27.2)], spacing, angle)
    for segs in (left, right):
        v = endpoints(segs) @ normal / spacing
        assert np.abs(v - np.round(v)).max() < 1e-9
    # same row index in both regions means the very same line
    vl = np.unique(np.round(endpoints(left) @ normal / spacing).astype(int))
    vr = np.unique(np.round(endpoints(right) @ normal / spacing).astype(int))
    assert len(set(vl) & set(vr)) > 3


def test_two_halves_hatched_separately_equal_the_whole():
    whole = hatch_region([rect(0, 0, 20, 20)], 1.0, 0.0)
    left = hatch_region([rect(0, 0, 10, 20)], 1.0, 0.0)
    right = hatch_region([rect(10, 0, 20, 20)], 1.0, 0.0)
    assert hatch_length_mm(left) + hatch_length_mm(right) == pytest.approx(
        hatch_length_mm(whole)
    )
    assert {round(s.points[0, 1], 9) for s in left} == {
        round(s.points[0, 1], 9) for s in whole
    }


# -------------------------------------------------------------- inset / min


def test_inset_shortens_each_end_and_drops_segments_that_vanish():
    segs = hatch_region([rect(0, 0, 10, 10)], 1.0, 0.0, inset_mm=0.25)
    assert len(segs) == 10
    for s in segs:
        assert abs(s.points[1, 0] - s.points[0, 0]) == pytest.approx(9.5)
        assert min(s.points[:, 0]) == pytest.approx(0.25)
        assert max(s.points[:, 0]) == pytest.approx(9.75)
    # inset is along the line: runs only 0.4 long vanish with a 0.25 inset
    assert hatch_region([rect(0, 0, 0.4, 10)], 1.0, 0.0, inset_mm=0.25) == []
    assert len(hatch_region([rect(0, 0, 0.4, 10)], 1.0, 0.0, inset_mm=0.1)) == 10
    assert hatch_region([rect(0, 0, 10, 10)], 1.0, 0.0, inset_mm=5.0) == []


def test_min_segment_filters_short_runs():
    # two 4-wide blocks with a 2-wide gap: every row makes two runs of 4
    sq, hole = rect(0, 0, 4, 10), rect(6, 0, 10, 10)
    runs = hatch_region([sq, hole], 1.0, 0.0)
    lengths = sorted(round(hatch_length_mm([s]), 9) for s in runs)
    assert len(runs) == 20 and all(l == pytest.approx(4.0) for l in lengths)
    assert hatch_region([sq, hole], 1.0, 0.0, min_segment_mm=4.5) == []
    assert len(hatch_region([sq, hole], 1.0, 0.0, min_segment_mm=3.9)) == 20


# ---------------------------------------------------------------- ordering


def test_rows_alternate_direction_and_cut_travel():
    segs = hatch_region([rect(0, 0, 20, 20)], 1.0, 0.0)
    assert len(segs) == 20
    for i, s in enumerate(segs):
        forward = s.points[1, 0] > s.points[0, 0]
        assert forward == (i % 2 == 0)
    assert travel_length_mm(segs) == pytest.approx(19 * 1.0)  # one row step each
    # row by row, top to bottom
    assert [s.points[0, 1] for s in segs] == sorted(s.points[0, 1] for s in segs)


def test_multiple_runs_in_a_row_alternate_together():
    segs = hatch_region([rect(0, 0, 10, 4), rect(14, 0, 24, 4)], 1.0, 0.0)
    assert len(segs) == 8
    row0, row1 = segs[:2], segs[2:4]
    assert [s.points[0, 0] for s in row0] == [0.0, 14.0]
    assert [s.points[0, 0] for s in row1] == [24.0, 10.0]
    assert row1[0].points[1, 0] == 14.0 and row1[1].points[1, 0] == 0.0


def test_travel_length_and_hatch_length_basics():
    a = Subpath([[0, 0], [3, 4]])
    b = Subpath([[3, 4], [3, 4.0]])
    c = Subpath([[10, 4], [10, 10]])
    assert hatch_length_mm([a, c]) == pytest.approx(11.0)
    assert travel_length_mm([a, c]) == pytest.approx(7.0)
    assert travel_length_mm([a]) == 0.0 and travel_length_mm([]) == 0.0
    assert hatch_length_mm([]) == 0.0
    assert hatch_length_mm([b]) == 0.0


# --------------------------------------------------------------- degenerates


def test_axis_aligned_square_is_exact_with_edges_on_scanlines():
    segs = hatch_region([rect(0, 0, 10, 10)], 1.0, 0.0)
    assert len(segs) == 10  # rows y = 0..9; y = 10 is excluded (half-open)
    assert hatch_length_mm(segs) == 100.0
    segs90 = hatch_region([rect(0, 0, 10, 10)], 1.0, 90.0)
    assert len(segs90) == 10 and hatch_length_mm(segs90) == pytest.approx(100.0)
    assert hatch_length_mm(hatch_region([rect(0, 0, 10, 10)], 2.5, 0.0)) == 40.0


def test_scanline_through_vertices_of_a_diamond():
    # |x-10| + |y-10| <= 5; both extreme vertices lie exactly on scanlines
    d = poly([[10, 5], [15, 10], [10, 15], [5, 10]])
    segs = hatch_region([d], 1.0, 0.0)
    assert hatch_length_mm(segs) == pytest.approx(50.0, abs=1e-12)
    assert len(segs) == 9  # the zero-length crossing at the top vertex is dropped


def test_vertex_on_scanline_for_a_reflex_vertex_has_no_stray_segments():
    # a "W" notch whose reflex vertex sits exactly on a scanline
    w = poly([[0, 0], [10, 0], [10, 10], [5, 5], [0, 10]])
    segs = hatch_region([w], 1.0, 0.0)
    # Rows y = 0..9 (y = 10 is excluded). Analytic chord widths: 10 for
    # y <= 5, then 2 * (10 - y) below the notch apex: 6 * 10 + 8 + 6 + 4 + 2.
    expected = 6 * 10 + 8 + 6 + 4 + 2
    assert area(w) == pytest.approx(75.0)  # continuous area; the row sum is 80
    assert hatch_length_mm(segs) == pytest.approx(expected, abs=1e-12)
    # rows 0-4 one run, row 5 (through the apex) two touching runs, rows 6-9
    # two runs each
    assert len(segs) == 5 + 2 + 8
    d = endpoints(segs)
    assert dist_to_boundary(d, [w]).max() < 1e-9


def test_two_contours_touching_at_a_point():
    a, b = rect(0, 0, 5, 5), rect(5, 5, 10, 10)
    segs = hatch_region([a, b], 1.0, 0.0)
    assert hatch_length_mm(segs) == pytest.approx(50.0, abs=1e-12)
    assert len(segs) == 10
    # diamonds touching at a vertex that lies exactly on a scanline
    d1 = poly([[5, 0], [10, 5], [5, 10], [0, 5]])
    d3 = poly([[10, 5], [15, 0], [20, 5], [15, 10]])
    segs = hatch_region([d1, d3], 1.0, 0.0)
    assert hatch_length_mm(segs) == pytest.approx(area(d1) + area(d3), abs=1e-12)


def test_nested_holes_four_deep():
    shells = [rect(i, i, 20 - i, 20 - i) for i in (0, 2, 4, 6, 8)]
    expected = 400 - 256 + 144 - 64 + 16
    segs = hatch_region(shells, 1.0, 0.0)
    assert hatch_length_mm(segs) == pytest.approx(expected, abs=1e-12)
    # order of the contours must not matter
    segs2 = hatch_region(shells[::-1], 1.0, 0.0)
    assert hatch_length_mm(segs2) == pytest.approx(expected, abs=1e-12)
    # at an odd angle the area law still holds
    segs3 = hatch_region(shells, 0.1, 17.0)
    assert hatch_length_mm(segs3) == pytest.approx(expected / 0.1, rel=2e-3)


def test_zero_area_empty_open_and_bad_input():
    assert hatch_region([], 1.0) == []
    flat = poly([[0, 0], [5, 0], [10, 0]])
    assert hatch_region([flat], 1.0) == []
    assert hatch_region([flat], 1.0, 33.0) == []
    line = Subpath([[0, 0], [10, 0], [10, 10]], closed=False)
    assert hatch_region([line], 1.0) == []
    two = Subpath([[0, 0], [10, 10]], closed=True)
    assert hatch_region([two], 1.0) == []
    # a zero-area contour next to a real one changes nothing
    base = hatch_length_mm(hatch_region([rect(0, 0, 10, 10)], 1.0))
    assert hatch_length_mm(hatch_region([rect(0, 0, 10, 10), flat, two], 1.0)) == base
    # a region between two scanlines gets no lines
    assert hatch_region([rect(0.2, 0.2, 5, 0.8)], 1.0) == []
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            hatch_region([rect(0, 0, 1, 1)], bad)


def test_repeated_closing_vertex_and_winding_do_not_matter():
    sq = [[0, 0], [10, 0], [10, 10], [0, 10]]
    a = hatch_length_mm(hatch_region([poly(sq)], 1.0, 20.0))
    b = hatch_length_mm(hatch_region([poly(sq + [sq[0]])], 1.0, 20.0))
    c = hatch_length_mm(hatch_region([poly(sq[::-1])], 1.0, 20.0))
    assert a == pytest.approx(b) == pytest.approx(c)


def test_curved_contours_are_flattened():
    k = 0.5522847498
    r = 15.0
    cx, cy = 30.0, 30.0
    pts = [
        [cx + r, cy], [cx + r, cy + k * r], [cx + k * r, cy + r], [cx, cy + r],
        [cx - k * r, cy + r], [cx - r, cy + k * r], [cx - r, cy],
        [cx - r, cy - k * r], [cx - k * r, cy - r], [cx, cy - r],
        [cx + k * r, cy - r], [cx + r, cy - k * r], [cx + r, cy],
    ]
    circle = Subpath(np.array(pts), closed=True, curved=True)
    segs = hatch_region([circle], 0.25, 15.0)
    assert hatch_length_mm(segs) == pytest.approx(math.pi * r * r / 0.25, rel=4e-3)
    d = dist_to_boundary(endpoints(segs), [ngon(cx, cy, r, 4000)])
    assert d.max() < 0.02  # bezier circle deviates ~0.03% of r from a true circle


# ------------------------------------------------- independent renderer check


def test_segments_render_inside_the_filled_region():
    outer, hole = ngon(25, 20, 18, 800), star(25, 20, 8, 3, rot=0.1)
    region = Layer("fill", (0, 0, 0), "fill", [outer, hole])
    ppm = 10.0
    fill = fill_coverage(region, 50, 40, ppm)
    for angle in (0, 35, 90):
        segs = hatch_region([outer, hole], 1.0, angle, inset_mm=0.2)
        lines = Layer("lines", (0, 0, 0), "line", segs)
        cov = line_coverage(lines, 50, 40, ppm, stroke_mm=0.1, supersample=2)
        inked = cov > 0.05
        assert inked.sum() > 500
        # The renderer rounds the pen to whole pixels and anti-aliases, so
        # allow one pixel of slack around the filled region; nothing beyond.
        near = ndimage.binary_dilation(fill > 0, iterations=1)
        assert (inked & ~near).sum() == 0
        # Almost all ink is strictly inside the fill.
        assert (inked & (fill > 0)).sum() / inked.sum() > 0.99
        # the star-shaped hole stays empty
        assert not inked[(20 * 10 - 5):(20 * 10 + 5), (25 * 10 - 5):(25 * 10 + 5)].any()


def test_line_coverage_matches_area_ratio():
    outer = ngon(25, 20, 18, 800)
    ppm = 10.0
    # ink area / region area = stroke / spacing. Axis-aligned lines only: the
    # renderer's integer-pixel pen is erratic at oblique angles (measured
    # 0.13 to 0.21 against 0.20), which says nothing about the hatch.
    for angle in (0.0, 90.0):
        segs = hatch_region([outer], 0.5, angle)
        lines = Layer("l", (0, 0, 0), "line", segs)
        cov = line_coverage(lines, 50, 40, ppm, stroke_mm=0.1, supersample=4)
        ratio = cov.sum() / (math.pi * 18 * 18 * ppm * ppm)
        assert ratio == pytest.approx(0.1 / 0.5, rel=0.03)


# --------------------------------------------------------------- photograph


def _photo_region(img: np.ndarray, level: float, mm_per_px: float):
    from skimage.measure import find_contours

    padded = np.pad(img.astype(float), 1, constant_values=0.0)
    out = []
    for c in find_contours(padded, level):
        if len(c) < 4 or not np.allclose(c[0], c[-1]):
            continue
        xy = np.c_[c[:-1, 1] - 1.0, c[:-1, 0] - 1.0] * mm_per_px
        out.append(poly(xy))
    return out


@pytest.mark.parametrize("name", ["camera", "astronaut"])
def test_hatching_a_real_photograph_threshold_region(name):
    from skimage import data

    img = getattr(data, name)()
    if img.ndim == 3:
        img = img.mean(axis=2)
    contours = _photo_region(img, 110.0, 0.1)
    assert len(contours) > 10
    spacing = 0.25
    segs = hatch_region(contours, spacing, 25.0)
    # independent measure of the area: the renderer's even-odd pixel count
    h, w = img.shape
    layer = Layer("p", (0, 0, 0), "fill", contours)
    ppm = 10.0
    cov = fill_coverage(layer, w * 0.1, h * 0.1, ppm, supersample=2)
    px_area = cov.sum() / (ppm * ppm)
    # and the plain pixel count of the thresholded photograph
    count_area = (img > 110.0).sum() * 0.01
    assert px_area == pytest.approx(count_area, rel=0.02)
    assert hatch_length_mm(segs) == pytest.approx(px_area / spacing, rel=0.02)
    # every endpoint is on some contour
    ends = endpoints(segs)
    sample = ends[:: max(1, len(ends) // 150)]
    assert dist_to_boundary(sample, contours).max() < 0.01
    # no segment crosses a stretch of dark pixels
    # (bilinear sample at the segment midpoints; the contour sits at level 110)
    mids = np.array([(s.points[0] + s.points[1]) / 2 for s in segs]) / 0.1
    vals = ndimage.map_coordinates(img, [mids[:, 1], mids[:, 0]], order=1, mode="nearest")
    assert (vals > 100).mean() > 0.99


# -------------------------------------------------------------------- speed


def test_speed_for_200k_vertices():
    n = 200_000
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    # a wobbly closed curve filling the page, so every edge is short but many
    # edges span rows
    r = 1.0 + 0.04 * np.sin(61 * t)
    pts = np.c_[100 + 99 * r / 1.04 * np.cos(t), 75 + 74 * r / 1.04 * np.sin(t)]
    sub = poly(pts)
    hole = ngon(100, 75, 30, 2000)
    t0 = time.perf_counter()
    segs = hatch_region([sub, hole], 0.2, 30.0)
    dt = time.perf_counter() - t0
    print(f"\nhatch 200k vertices @0.2mm: {dt:.3f}s, {len(segs)} segments")
    assert dt < 3.0
    expected = (area(sub) - area(hole)) / 0.2
    assert hatch_length_mm(segs) == pytest.approx(expected, rel=2e-3)
