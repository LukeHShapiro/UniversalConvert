"""The SVG reader is checked on hand-written SVG whose geometry has a known
answer (radii, lengths, areas, positions)."""

import math

import numpy as np
import pytest

pytest.importorskip("svgelements")

from universalconvert.importers import VectorReadError  # noqa: E402
from universalconvert.importers.svg_in import read_svg  # noqa: E402

HEAD = '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" {attrs}>'
MM = 'width="100mm" height="60mm" viewBox="0 0 100 60"'     # 1 user unit = 1 mm


def load(tmp_path, body, attrs=MM, name="t.svg"):
    path = tmp_path / name
    path.write_text(HEAD.format(attrs=attrs) + body + "</svg>", encoding="utf-8")
    return read_svg(path)


def layer(doc, name):
    return next(l for l in doc.layers if l.name == name)


def area(sub):
    return abs(sub.signed_area(1e-4))


def test_rect_size_position_and_layer_naming(tmp_path):
    doc = load(tmp_path, '<rect x="5" y="7" width="10" height="20" fill="none" stroke="#ff0000"/>')
    assert (doc.width_mm, doc.height_mm) == pytest.approx((100, 60))
    assert doc.meta["source"] == "svg" and doc.meta["skipped"] == {}
    lay = layer(doc, "#ff0000 stroke")
    assert lay.mode == "line" and lay.color == (255, 0, 0)
    sub = lay.subpaths[0]
    assert sub.closed and not sub.curved and len(sub.points) == 4
    assert sub.points.min(axis=0) == pytest.approx((5, 7), abs=1e-9)
    assert sub.points.max(axis=0) == pytest.approx((15, 27), abs=1e-9)
    assert sub.length() == pytest.approx(60)


def test_rounded_rect_area(tmp_path):
    doc = load(tmp_path, '<rect x="10" y="10" width="30" height="20" rx="4" ry="4" fill="blue"/>')
    lay = layer(doc, "#0000ff fill")
    assert lay.mode == "fill"
    sub = lay.subpaths[0]
    assert sub.curved and sub.closed
    assert area(sub) == pytest.approx(30 * 20 - (4 - math.pi) * 16, rel=1e-3)


def test_circle_radius_and_area(tmp_path):
    doc = load(tmp_path, '<circle cx="40" cy="30" r="12" fill="#00ff00"/>')
    sub = layer(doc, "#00ff00 fill").subpaths[0]
    assert sub.curved and sub.closed and np.allclose(sub.points[0], sub.points[-1])
    pts = sub.flatten(1e-4)
    assert np.abs(np.hypot(pts[:, 0] - 40, pts[:, 1] - 30) - 12).max() < 1e-3
    assert area(sub) == pytest.approx(math.pi * 144, rel=1e-4)


def test_ellipse_extent(tmp_path):
    doc = load(tmp_path, '<ellipse cx="50" cy="30" rx="16" ry="6" stroke="black" fill="none"/>')
    pts = layer(doc, "#000000 stroke").subpaths[0].flatten(1e-4)
    assert pts.min(axis=0) == pytest.approx((34, 24), abs=1e-3)
    assert pts.max(axis=0) == pytest.approx((66, 36), abs=1e-3)


def test_line_polyline_and_polygon(tmp_path):
    doc = load(tmp_path, '''
        <line x1="1" y1="2" x2="4" y2="6" stroke="red"/>
        <polyline points="0,0 10,0 10,10" stroke="red" fill="none"/>
        <polygon points="20,20 30,20 30,30 20,30" fill="red"/>''')
    stroke = layer(doc, "#ff0000 stroke")
    assert len(stroke.subpaths) == 2
    ln, pl = stroke.subpaths
    assert not ln.curved and not ln.closed and ln.length() == pytest.approx(5)
    assert not pl.closed and len(pl.points) == 3 and pl.length() == pytest.approx(20)
    poly = layer(doc, "#ff0000 fill").subpaths[0]
    assert poly.closed and len(poly.points) == 4 and area(poly) == pytest.approx(100)
    assert [l.name for l in doc.layers] == ["#ff0000 stroke", "#ff0000 fill"]   # first appearance


def test_path_relative_commands_and_closed_square(tmp_path):
    doc = load(tmp_path, '<path d="M10 10 h20 v10 h-20 z" stroke="black" fill="none"/>')
    sub = layer(doc, "#000000 stroke").subpaths[0]
    assert sub.closed and not sub.curved and len(sub.points) == 4
    assert sub.points == pytest.approx(np.array([(10, 10), (30, 10), (30, 20), (10, 20)]), abs=1e-9)


def test_path_explicit_return_to_start_is_not_duplicated(tmp_path):
    doc = load(tmp_path, '<path d="M0 0 L10 0 L10 10 L0 0 Z" stroke="black"/>')
    sub = layer(doc, "#000000 stroke").subpaths[0]
    assert sub.closed and len(sub.points) == 3


def test_path_arc_becomes_cubics_of_the_right_radius_and_length(tmp_path):
    doc = load(tmp_path, '<path d="M10 30 A10 10 0 0 1 30 30" stroke="black" fill="none"/>')
    sub = layer(doc, "#000000 stroke").subpaths[0]
    assert sub.curved and not sub.closed
    assert sub.points[0] == pytest.approx((10, 30), abs=1e-9)
    assert sub.points[-1] == pytest.approx((30, 30), abs=1e-6)
    pts = sub.flatten(1e-4)
    assert np.abs(np.hypot(pts[:, 0] - 20, pts[:, 1] - 30) - 10).max() < 1e-3
    assert pts[:, 1].min() == pytest.approx(20, abs=1e-3)       # sweep flag 1 goes over the top
    assert sub.length(1e-4) == pytest.approx(math.pi * 10, abs=2e-3)


def test_large_arc_flag_and_radius_scaling(tmp_path):
    doc = load(tmp_path, '''
        <path d="M0 30 A10 10 0 1 1 20 30" stroke="red" fill="none"/>
        <path d="M30 30 A1 1 0 0 1 50 30" stroke="blue" fill="none"/>''')
    big = layer(doc, "#ff0000 stroke").subpaths[0]
    assert big.length(1e-4) == pytest.approx(math.pi * 10, abs=2e-3)     # 180 degrees: radius exact
    small = layer(doc, "#0000ff stroke").subpaths[0]
    # radii too small for the chord are scaled up to the smallest that fits: a semicircle of r 10
    assert small.length(1e-4) == pytest.approx(math.pi * 10, abs=2e-3)


def test_quadratic_becomes_an_exact_cubic(tmp_path):
    doc = load(tmp_path, '<path d="M0 0 Q 10 20 20 0" stroke="black" fill="none"/>')
    sub = layer(doc, "#000000 stroke").subpaths[0]
    assert sub.curved and len(sub.points) == 4
    p = sub.points
    mid = 0.125 * p[0] + 0.375 * p[1] + 0.375 * p[2] + 0.125 * p[3]
    assert mid == pytest.approx((10, 10), abs=1e-9)          # quadratic midpoint: (0+2*10+20)/4, (0+2*20+0)/4
    # and a quarter point: B(0.25) = 0.5625*P0 + 0.375*Q + 0.0625*P2
    t = 0.25
    b = ((1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t * t * p[2] + t ** 3 * p[3])
    assert b == pytest.approx(0.5625 * np.array([0, 0]) + 0.375 * np.array([10, 20]) + 0.0625 * np.array([20, 0]),
                              abs=1e-9)


def test_cubic_is_kept_exactly_and_mixed_subpath_becomes_one_curved_subpath(tmp_path):
    doc = load(tmp_path, '<path d="M0 0 C 5 10 15 10 20 0 L 20 5 L 0 5 Z" stroke="black" fill="none"/>')
    sub = layer(doc, "#000000 stroke").subpaths[0]
    assert sub.curved and sub.closed and len(sub.points) == 1 + 3 * 4   # C + L + L + the closing line
    assert sub.points[:4] == pytest.approx(np.array([(0, 0), (5, 10), (15, 10), (20, 0)]), abs=1e-9)
    # the line (20,0)->(20,5) is a straight cubic with controls on the chord thirds
    assert sub.points[4:7] == pytest.approx(np.array([(20, 1 + 2 / 3), (20, 3 + 1 / 3), (20, 5)]), abs=1e-9)
    assert np.allclose(sub.points[0], sub.points[-1])


def test_multiple_subpaths_in_one_path(tmp_path):
    doc = load(tmp_path, '<path d="M0 0 h10 v10 h-10 z M3 3 h4 v4 h-4 z" fill="red"/>')
    subs = layer(doc, "#ff0000 fill").subpaths
    assert len(subs) == 2 and all(s.closed for s in subs)
    assert sorted(area(s) for s in subs) == pytest.approx([16, 100])


def test_nested_group_transforms_are_applied(tmp_path):
    doc = load(tmp_path, '''
        <g transform="translate(10,20)">
          <g transform="scale(2) rotate(90)">
            <path d="M0 0 L5 0 L5 1" stroke="black" fill="none"/>
          </g>
        </g>''')
    sub = layer(doc, "#000000 stroke").subpaths[0]
    # (5,0) -> rotate 90 -> (0,5) -> x2 -> (0,10) -> +(10,20); (5,1) -> (-1,5) -> (-2,10) -> (8,30)
    assert sub.points == pytest.approx(np.array([(10, 20), (10, 30), (8, 30)]), abs=1e-9)


def test_transform_on_a_circle_with_non_uniform_scale(tmp_path):
    doc = load(tmp_path, '<circle r="5" transform="translate(50 30) scale(2 1)" fill="red"/>')
    pts = layer(doc, "#ff0000 fill").subpaths[0].flatten(1e-4)
    assert pts.min(axis=0) == pytest.approx((40, 25), abs=1e-3)
    assert pts.max(axis=0) == pytest.approx((60, 35), abs=1e-3)


@pytest.mark.parametrize(
    "attrs, expect_mm, rect_mm",
    [
        ('width="2in" height="1in"', (50.8, 25.4), 25.4),                       # px geometry, 96/in
        ('width="20cm" height="10cm" viewBox="0 0 200 100"', (200, 100), 10),   # 1 unit = 1 mm
        ('width="100mm" height="100mm" viewBox="0 0 50 50"', (100, 100), 20),   # 1 unit = 2 mm
        ('viewBox="0 0 96 48"', (25.4, 12.7), 25.4),                            # viewBox only: px
        ('width="192px" height="96px"', (50.8, 25.4), 25.4),
        ('width="100%" height="100%" viewBox="0 0 96 96"', (25.4, 25.4), 25.4),
    ],
)
def test_physical_size_rules(tmp_path, attrs, expect_mm, rect_mm):
    # the rect is 10 user units wide in the mm / viewBox cases, 96 px in the px cases
    side = {"2in": 96, "192px": 96, "96 48": 96, "96 96": 96}
    unit = 96 if any(k in attrs for k in side) else 10
    doc = load(tmp_path, f'<rect width="{unit}" height="{unit}" stroke="black" fill="none"/>', attrs=attrs)
    assert (doc.width_mm, doc.height_mm) == pytest.approx(expect_mm, abs=1e-4)
    pts = layer(doc, "#000000 stroke").subpaths[0].points
    assert pts.max(axis=0) - pts.min(axis=0) == pytest.approx((rect_mm, rect_mm), abs=1e-4)


def test_without_any_size_the_page_is_the_geometry_box(tmp_path):
    doc = load(tmp_path, '<rect x="96" y="192" width="192" height="96" stroke="black"/>', attrs="")
    assert (doc.width_mm, doc.height_mm) == pytest.approx((50.8, 25.4), abs=1e-4)
    pts = layer(doc, "#000000 stroke").subpaths[0].points
    assert pts.min(axis=0) == pytest.approx((0, 0), abs=1e-9)


def test_css_style_block_style_attribute_and_inheritance(tmp_path):
    doc = load(tmp_path, '''
        <style>.a { stroke: #ff0000; fill: none } #r2 { fill: #0000ff }</style>
        <rect class="a" width="5" height="5"/>
        <rect id="r2" x="10" width="5" height="5"/>
        <g fill="#00ff00" stroke="none"><rect x="20" width="5" height="5"/></g>
        <rect x="30" width="5" height="5" style="fill:none;stroke:rgb(0,128,0)"/>
        <rect x="40" width="5" height="5" fill="yellow" style="fill:orange"/>''')
    names = [l.name for l in doc.layers]
    assert names == ["#ff0000 stroke", "#0000ff fill", "#00ff00 fill", "#008000 stroke", "#ffa500 fill"]


def test_both_fill_and_stroke_goes_to_the_stroke_line_layer(tmp_path):
    doc = load(tmp_path, '<rect width="5" height="5" fill="red" stroke="blue"/>')
    assert [l.name for l in doc.layers] == ["#0000ff stroke"]
    assert doc.layers[0].mode == "line"


def test_shapes_with_no_paint_or_hidden_are_skipped(tmp_path):
    doc = load(tmp_path, '''
        <rect width="5" height="5" fill="none" stroke="none"/>
        <rect width="6" height="6" fill="none"/>
        <rect width="7" height="7" fill="red" style="display:none"/>
        <rect width="8" height="8" stroke="black" stroke-width="0" fill="none"/>
        <rect x="20" width="9" height="9" fill="red"/>''')
    assert [l.name for l in doc.layers] == ["#ff0000 fill"]
    assert area(doc.layers[0].subpaths[0]) == pytest.approx(81)


def test_use_element_places_a_copy(tmp_path):
    doc = load(tmp_path, '''
        <defs><rect id="r" width="4" height="4"/></defs>
        <use xlink:href="#r" x="10" y="20" fill="red"/>
        <use href="#r" x="30" y="40" stroke="black" fill="none"/>''')
    fills = layer(doc, "#ff0000 fill").subpaths
    assert len(fills) == 1 and fills[0].points.min(axis=0) == pytest.approx((10, 20))
    strokes = layer(doc, "#000000 stroke").subpaths
    assert len(strokes) == 1 and strokes[0].points.min(axis=0) == pytest.approx((30, 40))
    # the definition itself is not drawn
    assert sum(len(l.subpaths) for l in doc.layers) == 2


def test_colour_notations(tmp_path):
    doc = load(tmp_path, '''
        <rect width="1" height="1" fill="#f00"/>
        <rect width="1" height="1" fill="rgb(0, 255, 0)"/>
        <rect width="1" height="1" fill="navy"/>''')
    assert [l.color for l in doc.layers] == [(255, 0, 0), (0, 255, 0), (0, 0, 128)]


def test_text_images_and_gradients_are_counted_not_converted(tmp_path):
    doc = load(tmp_path, '''
        <defs><linearGradient id="g"><stop offset="0" stop-color="red"/></linearGradient></defs>
        <text x="1" y="5">one</text><text x="1" y="9">two</text>
        <image href="data:image/png;base64,iVBORw0KGgo=" width="4" height="4"/>
        <rect width="5" height="5" fill="url(#g)"/>
        <rect x="20" width="5" height="5" stroke="black" fill="none"/>''')
    assert doc.meta["skipped"] == {"text": 2, "image": 1, "gradient": 1}
    assert [l.name for l in doc.layers] == ["#000000 stroke"]


def test_filled_open_path_is_closed_like_svg_renders_it(tmp_path):
    doc = load(tmp_path, '<path d="M0 0 L10 0 L10 10" fill="red"/>')
    sub = layer(doc, "#ff0000 fill").subpaths[0]
    assert sub.closed and area(sub) == pytest.approx(50)


def test_photograph_contours_survive_an_svg_file(tmp_path):
    from skimage import data, measure, transform

    gray = transform.resize(data.astronaut()[..., 0], (96, 96), anti_aliasing=True)
    contours = measure.find_contours(np.pad(gray < 0.35, 1).astype(float), 0.5)
    polys = [c[:-1, ::-1] + 0.5 for c in contours if len(c) >= 5]
    assert len(polys) > 5
    d = " ".join("M" + " L".join(f"{x:.4f} {y:.4f}" for x, y in p) + " Z" for p in polys)
    doc = load(tmp_path, f'<path d="{d}" fill="#101010" fill-rule="evenodd"/>',
               attrs='width="98mm" height="98mm" viewBox="0 0 98 98"')
    subs = layer(doc, "#101010 fill").subpaths
    assert (doc.width_mm, doc.height_mm) == pytest.approx((98, 98))
    assert len(subs) == len(polys)
    for s, p in zip(subs, polys):
        assert s.closed and not s.curved and s.points.shape == p.shape
        assert np.abs(s.points - p).max() < 1e-3


def test_errors_raise_vector_read_error(tmp_path):
    with pytest.raises(VectorReadError, match="not found"):
        read_svg(tmp_path / "missing.svg")
    bad = tmp_path / "bad.svg"
    bad.write_text("<svg><rect", encoding="utf-8")
    with pytest.raises(VectorReadError, match="well-formed"):
        read_svg(bad)
    html = tmp_path / "page.svg"
    html.write_text("<html><body>hi</body></html>", encoding="utf-8")
    with pytest.raises(VectorReadError, match="not an SVG"):
        read_svg(html)
    with pytest.raises(VectorReadError, match="no convertible geometry"):
        load(tmp_path, '<text x="1" y="1">only text</text>', name="text.svg")
    with pytest.raises(VectorReadError, match="no convertible geometry"):
        load(tmp_path, '<rect width="5" height="5" fill="none"/>', name="none.svg")
    garbage = tmp_path / "garbage.svg"
    garbage.write_bytes(b"\x00\x01\x02 not xml")
    with pytest.raises(VectorReadError):
        read_svg(garbage)


# -- round trips through the writers ----------------------------------------


def _circle(cx, cy, r):
    k = 0.5522847498307936 * r
    pts = [
        (cx + r, cy),
        (cx + r, cy + k), (cx + k, cy + r), (cx, cy + r),
        (cx - k, cy + r), (cx - r, cy + k), (cx - r, cy),
        (cx - r, cy - k), (cx - k, cy - r), (cx, cy - r),
        (cx + k, cy - r), (cx + r, cy - k), (cx + r, cy),
    ]
    return pts


def _round_trip_doc():
    from universalconvert.model import Document, Layer, Subpath

    ring = Layer("ring", (200, 30, 30), "fill",
                 [Subpath(_circle(40, 30, 25), closed=True, curved=True),
                  Subpath(_circle(40, 30, 12), closed=True, curved=True)])
    block = Layer("block", (30, 30, 200), "fill",
                  [Subpath([(60.123, 5.456), (95, 5), (95, 20.5), (60, 20)], closed=True)])
    lines = Layer("hatch", (0, 160, 0), "line",
                  [Subpath([(5, 55), (95, 55.25)]),
                   Subpath([(70, 30), (90, 30.5), (90, 50)], closed=True),
                   Subpath([(5, 5), (6, 12), (12, 12), (20, 4)], curved=True)])
    return Document(100, 60, [ring, block, lines])


def test_document_to_svg_to_document_keeps_every_coordinate(tmp_path):
    from universalconvert.export.svg import write_svg

    doc = _round_trip_doc()
    out = write_svg(doc, tmp_path / "rt.svg", precision=4)
    back = read_svg(out)
    assert (back.width_mm, back.height_mm) == pytest.approx((100, 60), abs=1e-6)
    assert [(l.mode, l.color) for l in back.layers] == [(l.mode, l.color) for l in doc.layers]
    assert [l.name for l in back.layers] == ["#c81e1e fill", "#1e1ec8 fill", "#00a000 stroke"]
    for a, b in zip(doc.layers, back.layers):
        assert len(a.subpaths) == len(b.subpaths)
        for sa, sb in zip(a.subpaths, b.subpaths):
            assert (sa.closed, sa.curved) == (sb.closed, sb.curved)
            assert sa.points.shape == sb.points.shape
            assert np.abs(sa.points - sb.points).max() < 0.01


def test_one_inch_dxf_square_becomes_a_25_4_mm_svg_square(tmp_path):
    ezdxf = pytest.importorskip("ezdxf")
    from universalconvert.export.svg import write_svg
    from universalconvert.importers.dxf_in import read_dxf
    import xml.etree.ElementTree as ET

    dxf = ezdxf.new("R2010")
    dxf.units = 1
    dxf.modelspace().add_lwpolyline([(0, 0), (1, 0), (1, 1), (0, 1)], close=True)
    dxf.saveas(tmp_path / "sq.dxf")
    doc = read_dxf(tmp_path / "sq.dxf")
    svg_path = write_svg(doc, tmp_path / "sq.svg", distinct_colors=False)
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    assert root.get("width") == "25.4mm" and root.get("height") == "25.4mm"
    assert root.get("viewBox") == "0 0 25.4 25.4"
    back = read_svg(svg_path)
    assert (back.width_mm, back.height_mm) == pytest.approx((25.4, 25.4), abs=1e-6)
    pts = back.layers[0].subpaths[0].points
    assert pts.min(axis=0) == pytest.approx((0, 0), abs=1e-6) and pts.max(axis=0) == pytest.approx((25.4, 25.4), abs=1e-6)


def test_svg_to_dxf_to_svg_keeps_geometry(tmp_path):
    ezdxf = pytest.importorskip("ezdxf")
    from universalconvert.export.dxf import write_dxf

    src = tmp_path / "in.svg"
    src.write_text(HEAD.format(attrs=MM) + '''
        <rect x="10" y="10" width="30" height="20" fill="none" stroke="#ff0000"/>
        <circle cx="70" cy="30" r="10" fill="none" stroke="#0000ff"/>''' + "</svg>", encoding="utf-8")
    doc = read_svg(src)
    out = write_dxf(doc, tmp_path / "out.dxf", curves="spline", distinct_colors=True)
    dxf = ezdxf.readfile(str(out))
    kinds = sorted(e.dxftype() for e in dxf.modelspace())
    assert kinds == ["LWPOLYLINE", "SPLINE"]
    rect = next(e for e in dxf.modelspace() if e.dxftype() == "LWPOLYLINE")
    # SVG y 10..30 on a 60 mm page -> DXF y 30..50
    assert sorted(map(tuple, np.round([p for p in rect.get_points("xy")], 6))) == [
        (10, 30), (10, 50), (40, 30), (40, 50)]
