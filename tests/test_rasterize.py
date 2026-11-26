import math

import numpy as np
import pytest

from universalconvert.model import Document, Layer, Subpath
from universalconvert.rasterize import (
    even_odd_mask,
    fill_coverage,
    line_coverage,
    raster_size,
    render_colors,
    render_tone,
    to_image,
)


def ngon(cx, cy, r, n=720):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def rect(x0, y0, x1, y1):
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=float)


def test_pixel_aligned_rectangle_is_exact():
    mask = even_odd_mask([rect(2, 3, 7, 9)], 12, 12)
    assert mask.sum() == 5 * 6
    assert mask[3:9, 2:7].all()
    assert not mask[:3].any() and not mask[9:].any()
    assert not mask[:, :2].any() and not mask[:, 7:].any()


def test_winding_direction_is_irrelevant():
    a = even_odd_mask([rect(1, 1, 6, 6)], 8, 8)
    b = even_odd_mask([rect(1, 1, 6, 6)[::-1]], 8, 8)
    assert (a == b).all()


def test_circle_area_converges():
    r = 200.0
    mask = even_odd_mask([ngon(256, 256, r, 4000)], 512, 512)
    assert mask.sum() == pytest.approx(math.pi * r * r, rel=2e-3)


def test_even_odd_makes_holes_and_islands():
    # Three nested circles: ring, hole, island.
    polys = [ngon(100, 100, 80), ngon(100, 100, 50), ngon(100, 100, 20)]
    mask = even_odd_mask(polys, 200, 200)
    assert mask[100, 100]           # inside 3 contours: filled
    assert not mask[100, 100 + 35]  # inside 2: hole
    assert mask[100, 100 + 65]      # inside 1: filled
    assert not mask[100, 100 + 90]  # outside
    expected = math.pi * (80**2 - 50**2 + 20**2)
    assert mask.sum() == pytest.approx(expected, rel=5e-3)


def test_shapes_sharing_an_edge_neither_overlap_nor_gap():
    # Shared edges at pixel centres (x = 4.5, y = 4.5) are the hard case.
    left = even_odd_mask([rect(1.5, 1.5, 4.5, 7.5)], 10, 10)
    right = even_odd_mask([rect(4.5, 1.5, 8.5, 7.5)], 10, 10)
    whole = even_odd_mask([rect(1.5, 1.5, 8.5, 7.5)], 10, 10)
    assert not (left & right).any()
    assert ((left | right) == whole).all()

    top = even_odd_mask([rect(1.5, 1.5, 8.5, 4.5)], 10, 10)
    bottom = even_odd_mask([rect(1.5, 4.5, 8.5, 7.5)], 10, 10)
    assert not (top & bottom).any()
    assert ((top | bottom) == whole).all()


def test_two_shapes_in_one_call_equal_xor_of_separate_calls():
    a = ngon(40, 50, 30)
    b = ngon(60, 50, 30)
    together = even_odd_mask([a, b], 100, 100)
    apart = even_odd_mask([a], 100, 100) ^ even_odd_mask([b], 100, 100)
    assert (together == apart).all()


def test_triangles_meeting_at_a_vertex_on_a_pixel_centre_row():
    # Vertex at y = 5.5 is exactly a row centre: each row must be counted once.
    upper = np.array([(2.0, 1.5), (8.0, 1.5), (5.0, 5.5)])
    lower = np.array([(5.0, 5.5), (8.0, 9.5), (2.0, 9.5)])
    mask = even_odd_mask([upper, lower], 10, 12)
    column_runs = np.abs(np.diff(mask.astype(np.int8), axis=1)).sum(axis=1)
    assert set(column_runs.tolist()) <= {0, 2}  # no row has a stray half-line


def test_geometry_outside_the_image_is_clipped_not_wrapped():
    mask = even_odd_mask([rect(-50, -50, 5, 5)], 10, 10)
    assert mask[:5, :5].all()
    assert mask.sum() == 25
    mask = even_odd_mask([rect(5, 5, 500, 500)], 10, 10)
    assert mask[5:, 5:].all()
    assert mask.sum() == 25
    assert not even_odd_mask([rect(20, 20, 30, 30)], 10, 10).any()
    assert not even_odd_mask([rect(-30, 2, -20, 8)], 10, 10).any()


def test_degenerate_input_is_ignored():
    assert not even_odd_mask([], 5, 5).any()
    assert not even_odd_mask([np.array([(0.0, 0.0), (4.0, 4.0)])], 5, 5).any()
    assert not even_odd_mask([np.array([(1.0, 2.0)] * 4)], 5, 5).any()
    # A horizontal sliver with no height contributes nothing.
    assert not even_odd_mask([np.array([(0.0, 2.5), (5.0, 2.5), (2.0, 2.5)])], 5, 5).any()


def test_fill_coverage_supersampled_edge_is_fractional():
    layer = Layer("a", (0, 0, 0), "fill", [Subpath(rect(0, 0, 2.5, 4), closed=True)])
    cov = fill_coverage(layer, 5, 4, px_per_mm=1, supersample=4)
    assert cov.shape == (4, 5)
    np.testing.assert_allclose(cov[:, :2], 1.0)
    np.testing.assert_allclose(cov[:, 2], 0.5)
    np.testing.assert_allclose(cov[:, 3:], 0.0)


def test_fill_coverage_ignores_open_subpaths():
    layer = Layer(
        "a",
        (0, 0, 0),
        "fill",
        [Subpath(rect(0, 0, 3, 3), closed=True), Subpath([(0, 0), (5, 5), (0, 5)], closed=False)],
    )
    cov = fill_coverage(layer, 6, 6, px_per_mm=2)
    assert cov.sum() == 36


def test_bezier_layer_renders_as_a_disc():
    k = 0.5522847498307936 * 20
    pts = [
        (50, 30), (50, 30 + k), (30 + k, 50), (30, 50),
        (30 - k, 50), (10, 30 + k), (10, 30),
        (10, 30 - k), (30 - k, 10), (30, 10),
        (30 + k, 10), (50, 30 - k), (50, 30),
    ]
    layer = Layer("disc", (0, 0, 0), "fill", [Subpath(pts, closed=True, curved=True)])
    cov = fill_coverage(layer, 60, 60, px_per_mm=10, supersample=1)
    assert cov.sum() / 100.0 == pytest.approx(math.pi * 400, rel=2e-3)


def test_render_tone_separate_and_cumulative_agree():
    outer, inner = rect(1, 1, 9, 9), rect(3, 3, 7, 7)
    separate = Document(
        10,
        10,
        [
            Layer("light", (255, 0, 0), "fill",
                  [Subpath(outer, closed=True), Subpath(inner, closed=True)], {"tone": 0.6}),
            Layer("dark", (0, 0, 255), "fill", [Subpath(inner, closed=True)], {"tone": 0.2}),
        ],
    )
    cumulative = Document(
        10,
        10,
        [
            Layer("light", (255, 0, 0), "fill", [Subpath(outer, closed=True)], {"tone": 0.6}),
            Layer("dark", (0, 0, 255), "fill", [Subpath(inner, closed=True)], {"tone": 0.2}),
        ],
    )
    a = render_tone(separate, px_per_mm=4, supersample=1)
    b = render_tone(cumulative, px_per_mm=4, supersample=1)
    np.testing.assert_allclose(a, b)
    assert a[0, 0] == pytest.approx(1.0)
    assert a[6, 6] == pytest.approx(0.6)
    assert a[20, 20] == pytest.approx(0.2)


def test_render_colors_and_to_image():
    doc = Document(
        4,
        4,
        [Layer("a", (10, 200, 30), "fill", [Subpath(rect(0, 0, 2, 4), closed=True)])],
    )
    rgb = render_colors(doc, px_per_mm=2, supersample=1)
    assert rgb.shape == (8, 8, 3) and rgb.dtype == np.uint8
    assert tuple(rgb[0, 0]) == (10, 200, 30)
    assert tuple(rgb[0, 7]) == (255, 255, 255)
    assert to_image(rgb).size == (8, 8)
    assert to_image(render_tone(doc, 2)).mode == "L"


def test_line_coverage_draws_something_near_the_line_only():
    layer = Layer("l", (0, 0, 0), "line", [Subpath([(1, 5), (9, 5)])])
    cov = line_coverage(layer, 10, 10, px_per_mm=10, stroke_mm=0.4)
    assert cov[50, 50] > 0.9
    assert cov[20, 50] == 0
    assert cov[80, 50] == 0


def test_raster_size_never_zero():
    assert raster_size(0.01, 0.01, 1) == (1, 1)
    assert raster_size(100, 50, 3) == (300, 150)
    with pytest.raises(ValueError):
        raster_size(10, 10, 0)
