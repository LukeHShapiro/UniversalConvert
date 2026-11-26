import math

import numpy as np
import pytest

from universalconvert.model import Document, Layer, Subpath
from universalconvert.units import LengthError, format_mm, parse_length_mm


def circle_bezier(cx: float, cy: float, r: float) -> Subpath:
    """Four-arc cubic approximation of a circle (max radial error ~0.027%)."""
    k = 0.5522847498307936 * r
    pts = [
        (cx + r, cy),
        (cx + r, cy + k), (cx + k, cy + r), (cx, cy + r),
        (cx - k, cy + r), (cx - r, cy + k), (cx - r, cy),
        (cx - r, cy - k), (cx - k, cy - r), (cx, cy - r),
        (cx + k, cy - r), (cx + r, cy - k), (cx + r, cy),
    ]
    return Subpath(np.array(pts), closed=True, curved=True)


def test_polyline_counts_and_area():
    square = Subpath([(0, 0), (10, 0), (10, 10), (0, 10)], closed=True)
    assert square.segment_count == 4
    assert square.node_count == 4
    assert abs(square.signed_area()) == pytest.approx(100.0)
    assert square.length() == pytest.approx(40.0)
    assert square.bbox() == (0.0, 0.0, 10.0, 10.0)


def test_open_polyline_length_excludes_closing_edge():
    path = Subpath([(0, 0), (3, 4)], closed=False)
    assert path.segment_count == 1
    assert path.length() == pytest.approx(5.0)


def test_bezier_circle_flattens_within_tolerance():
    r = 25.0
    circle = circle_bezier(50, 50, r)
    assert circle.segment_count == 4
    assert circle.node_count == 4
    for tol in (0.5, 0.05, 0.005):
        flat = circle.flatten(tol)
        radii = np.hypot(flat[:, 0] - 50, flat[:, 1] - 50)
        # Vertices lie on the Bezier, which is itself within 0.03% of the circle.
        assert np.abs(radii - r).max() < r * 0.0003 + 1e-9
        # Chord sag between neighbouring vertices must respect the tolerance.
        closed = np.vstack([flat, flat[:1]])
        chord = np.hypot(*np.diff(closed, axis=0).T)
        sag = r - np.sqrt(np.maximum(r * r - (chord / 2) ** 2, 0))
        assert sag.max() <= tol * 1.05
        # Closed subpaths must not repeat the first vertex.
        assert not np.allclose(flat[0], flat[-1])
    assert abs(circle.signed_area(0.001)) == pytest.approx(math.pi * r * r, rel=1e-3)
    assert circle.length(0.001) == pytest.approx(2 * math.pi * r, rel=1e-3)


def test_finer_tolerance_gives_more_vertices():
    circle = circle_bezier(0, 0, 40)
    assert len(circle.flatten(0.001)) > len(circle.flatten(0.1)) > 4


def test_straight_bezier_flattens_to_two_points():
    line = Subpath([(0, 0), (1, 0), (2, 0), (3, 0)], curved=True)
    assert len(line.flatten(0.01)) == 2


def test_invalid_shapes_rejected():
    with pytest.raises(ValueError):
        Subpath([(0, 0)])
    with pytest.raises(ValueError):
        Subpath([(0, 0), (1, 1), (2, 2)], curved=True)  # not 3k+1
    with pytest.raises(ValueError):
        Subpath([0, 1, 2])
    with pytest.raises(ValueError):
        Layer("x", (0, 0, 300))
    with pytest.raises(ValueError):
        Layer("x", (0, 0, 0), mode="engrave")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Document(0, 10)


def test_transform_moves_and_scales():
    path = Subpath([(1, 2), (3, 4)])
    m = [[2, 0, 10], [0, -1, 5]]
    out = path.transformed(m)
    np.testing.assert_allclose(out.points, [(12, 3), (16, 1)])


def test_document_problems_flags_shared_colours_and_open_fills():
    a = Layer("tone 1", (255, 0, 0), "fill", [Subpath([(0, 0), (1, 0), (1, 1)], closed=True)])
    b = Layer("tone 2", (255, 0, 0), "fill", [Subpath([(0, 0), (1, 0), (1, 1)], closed=False)])
    doc = Document(10, 10, [a, b])
    problems = doc.problems()
    assert any("share colour" in p for p in problems)
    assert any("is open" in p for p in problems)

    clean = Document(10, 10, [a, Layer("lines", (0, 0, 255), "line", [Subpath([(0, 0), (5, 5)])])])
    assert clean.problems() == []
    assert clean.node_count == 5
    assert clean.bbox() == (0.0, 0.0, 5.0, 5.0)


def test_empty_layers_do_not_count_as_colour_clashes():
    a = Layer("a", (1, 2, 3))
    b = Layer("b", (1, 2, 3))
    assert Document(10, 10, [a, b]).problems() == []


def test_non_finite_coordinates_reported():
    bad = Layer("bad", (0, 0, 0), "line", [Subpath([(0, 0), (float("nan"), 1)])])
    assert any("non-finite" in p for p in Document(5, 5, [bad]).problems())


@pytest.mark.parametrize(
    "text, expected",
    [
        ("150mm", 150.0),
        ("15 cm", 150.0),
        ("6in", 152.4),
        ('6"', 152.4),
        ("72pt", 25.4),
        ("96px", 25.4),
        ("1e2", 100.0),
        (42, 42.0),
        (".5in", 12.7),
    ],
)
def test_parse_length(text, expected):
    assert parse_length_mm(text) == pytest.approx(expected)


def test_parse_length_default_unit():
    assert parse_length_mm("2", default_unit="in") == pytest.approx(50.8)


@pytest.mark.parametrize("text", ["", "abc", "10 furlongs", "50%", "1,5mm", "mm"])
def test_parse_length_rejects(text):
    with pytest.raises(LengthError):
        parse_length_mm(text)


def test_format_mm():
    assert format_mm(1.5) == "1.5"
    assert format_mm(2.0) == "2"
    assert format_mm(-0.00001) == "0"
    assert format_mm(0.12345, 3) == "0.123"
    assert format_mm(1e-7) == "0"
    assert format_mm(123456.789, 2) == "123456.79"
