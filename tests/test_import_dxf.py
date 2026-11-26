"""The DXF reader is checked on drawings built with ezdxf whose geometry has a
known answer (radii, lengths, areas, positions)."""

import math

import numpy as np
import pytest

ezdxf = pytest.importorskip("ezdxf")
from ezdxf.math import Bezier, Vec3, bezier_to_bspline  # noqa: E402

from universalconvert.importers import VectorReadError  # noqa: E402
from universalconvert.importers.dxf_in import read_dxf  # noqa: E402

ANCHOR = {"layer": "anchor"}


def load(tmp_path, build, units=4, anchor=(0, 0, 30, 20), name="t.dxf", **kw):
    """Build a DXF with ``build(msp, dxf)``, add an anchor line so the page is
    a known box, save, and read it back."""
    dxf = ezdxf.new("R2010")
    dxf.units = units
    if units == 0:
        dxf.header["$INSUNITS"] = 0
    dxf.layers.add("anchor", color=8)
    msp = dxf.modelspace()
    if anchor:
        msp.add_line(anchor[:2], anchor[2:], dxfattribs=ANCHOR)
    build(msp, dxf)
    path = tmp_path / name
    dxf.saveas(path)
    return read_dxf(path, **kw)


def layer(doc, name):
    return next(l for l in doc.layers if l.name == name)


def dense(sub, tol=1e-4):
    return sub.flatten(tol)


def polygon_area(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def test_line_is_flipped_into_a_top_left_page(tmp_path):
    doc = load(tmp_path, lambda m, d: m.add_line((2, 3), (12, 15), dxfattribs={"layer": "L"}))
    assert (doc.width_mm, doc.height_mm) == pytest.approx((30, 20))
    assert doc.meta["source"] == "dxf" and doc.meta["skipped"] == {}
    sub = layer(doc, "L").subpaths[0]
    assert not sub.curved and not sub.closed
    # DXF y-up -> page y-down: y' = 20 - y
    assert sub.points == pytest.approx(np.array([(2, 17), (12, 5)]), abs=1e-9)
    assert sub.length() == pytest.approx(math.hypot(10, 12), abs=1e-9)
    assert all(l.mode == "line" for l in doc.layers)


def test_circle_radius_area_and_closed_bezier_chain(tmp_path):
    doc = load(tmp_path, lambda m, d: m.add_circle((10, 8), 3, dxfattribs={"layer": "C"}))
    sub = layer(doc, "C").subpaths[0]
    assert sub.curved and sub.closed
    assert np.allclose(sub.points[0], sub.points[-1])
    pts = dense(sub)
    assert np.abs(np.hypot(pts[:, 0] - 10, pts[:, 1] - 12) - 3).max() < 1e-3   # centre (10, 20-8)
    assert polygon_area(pts) == pytest.approx(math.pi * 9, rel=1e-3)


def test_arc_endpoints_and_length(tmp_path):
    doc = load(tmp_path, lambda m, d: m.add_arc((0, 0), 10, 0, 90, dxfattribs={"layer": "A"}))
    sub = layer(doc, "A").subpaths[0]
    assert sub.curved and not sub.closed
    assert sub.points[0] == pytest.approx((10, 20), abs=1e-6)
    assert sub.points[-1] == pytest.approx((0, 10), abs=1e-6)
    assert sub.length(1e-4) == pytest.approx(math.pi * 10 / 2, abs=2e-3)


def test_ellipse_extent_and_area(tmp_path):
    doc = load(tmp_path, lambda m, d: m.add_ellipse((15, 10), (10, 0), 0.5, dxfattribs={"layer": "E"}),
               anchor=(0, 0, 40, 30))
    sub = layer(doc, "E").subpaths[0]
    assert sub.closed
    pts = dense(sub)
    assert (pts[:, 0].max() - pts[:, 0].min()) == pytest.approx(20, abs=2e-3)
    assert (pts[:, 1].max() - pts[:, 1].min()) == pytest.approx(10, abs=2e-3)
    assert polygon_area(pts) == pytest.approx(math.pi * 10 * 5, rel=1e-3)


def test_lwpolyline_with_bulges(tmp_path):
    def build(m, d):
        # two bulge-1 half circles over a 10 mm chord: a circle of radius 5
        m.add_lwpolyline([(10, 10, 0, 0, 1), (20, 10, 0, 0, 1)], format="xyseb", close=True,
                         dxfattribs={"layer": "circle"})
        m.add_lwpolyline([(0, 0), (4, 0), (4, 3), (0, 3)], close=True, dxfattribs={"layer": "rect"})
        m.add_lwpolyline([(1, 12), (5, 12), (5, 18)], dxfattribs={"layer": "open"})
        # a single quarter-circle bulge, bulge = tan(angle/4) = tan(22.5 deg)
        m.add_lwpolyline([(22, 2, 0, 0, math.tan(math.pi / 8)), (28, 2)], format="xyseb",
                         dxfattribs={"layer": "quarter"})
    doc = load(tmp_path, build, anchor=(0, 0, 30, 20))
    circ = layer(doc, "circle").subpaths[0]
    assert circ.closed and circ.curved
    assert polygon_area(dense(circ)) == pytest.approx(math.pi * 25, rel=2e-3)
    rect = layer(doc, "rect").subpaths[0]
    assert rect.closed and not rect.curved and len(rect.points) == 4
    assert abs(rect.signed_area()) == pytest.approx(12)
    op = layer(doc, "open").subpaths[0]
    assert not op.closed and len(op.points) == 3
    q = layer(doc, "quarter").subpaths[0]
    # arc through chord 6 with a 90 degree sweep: radius = 6/sqrt(2), length = r*pi/2
    r = 6 / math.sqrt(2)
    assert q.length(1e-4) == pytest.approx(r * math.pi / 2, abs=2e-3)


def test_old_style_polyline_with_bulge_and_closing(tmp_path):
    def build(m, d):
        m.add_polyline2d([(0, 0, 0, 0, 1), (10, 0, 0, 0, 1)], format="xyseb", close=True,
                         dxfattribs={"layer": "P"})
    doc = load(tmp_path, build, anchor=(0, -10, 30, 10))
    sub = layer(doc, "P").subpaths[0]
    assert sub.closed
    assert polygon_area(dense(sub)) == pytest.approx(math.pi * 25, rel=2e-3)


def test_spline_matches_its_bezier(tmp_path):
    ctrl = [Vec3(2, 2), Vec3(2, 12), Vec3(12, 12), Vec3(12, 2)]

    def build(m, d):
        sp = m.add_spline(dxfattribs={"layer": "S"})
        sp.apply_construction_tool(bezier_to_bspline([Bezier(ctrl)]))
    doc = load(tmp_path, build)
    sub = layer(doc, "S").subpaths[0]
    assert sub.curved and not sub.closed and len(sub.points) == 4
    assert sub.points == pytest.approx(np.array([(2, 18), (2, 8), (12, 8), (12, 18)]), abs=1e-6)
    # the midpoint of the cubic is (7, 9.5) in DXF space -> y' = 20 - 9.5
    t = 0.5
    mid = sum(w * p for w, p in zip(((1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t * t, t ** 3),
                                    sub.points))
    assert mid == pytest.approx((7, 10.5), abs=1e-6)


def test_multi_segment_spline_and_closed_spline(tmp_path):
    def build(m, d):
        a = [Vec3(0, 0), Vec3(1, 4), Vec3(3, 4), Vec3(4, 0)]
        b = [Vec3(4, 0), Vec3(5, -4), Vec3(7, -4), Vec3(8, 0)]
        sp = m.add_spline(dxfattribs={"layer": "S"})
        sp.apply_construction_tool(bezier_to_bspline([Bezier(a), Bezier(b)]))
        loop = m.add_spline(dxfattribs={"layer": "loop"})
        c = [Vec3(10, 10), Vec3(14, 10), Vec3(14, 14), Vec3(10, 14)]
        d2 = [Vec3(10, 14), Vec3(6, 14), Vec3(6, 10), Vec3(10, 10)]
        loop.apply_construction_tool(bezier_to_bspline([Bezier(c), Bezier(d2)]))
    doc = load(tmp_path, build, anchor=(-2, -6, 30, 20))
    s = layer(doc, "S").subpaths[0]
    assert len(s.points) == 7 and not s.closed
    loop = layer(doc, "loop").subpaths[0]
    assert loop.closed and np.allclose(loop.points[0], loop.points[-1])


def test_insert_with_scale_rotation_and_mirroring(tmp_path):
    def build(m, d):
        b = d.blocks.new("B")
        b.add_line((0, 0), (10, 0), dxfattribs={"layer": "inblock"})
        m.add_blockref("B", (100, 50), dxfattribs={"xscale": -2, "yscale": 2, "rotation": 90,
                                                    "layer": "ins"})
    doc = load(tmp_path, build, anchor=(0, 0, 200, 100))
    # (10,0) -> scale (-20,0) -> rotate 90 (0,-20) -> translate (100,30); y' = 100 - y
    lines = [s for l in doc.layers if l.name != "anchor" for s in l.subpaths]
    assert len(lines) == 1
    assert lines[0].points == pytest.approx(np.array([(100, 50), (100, 70)]), abs=1e-6)
    # a block entity on a layer other than "0" keeps that layer; the INSERT's layer is not used
    assert [l.name for l in doc.layers] == ["anchor", "inblock"]


def test_mirrored_arc_in_a_block(tmp_path):
    def build(m, d):
        b = d.blocks.new("B")
        b.add_arc((5, 0), 5, 0, 90)                       # from (10,0) round to (5,5)
        m.add_blockref("B", (20, 10), dxfattribs={"xscale": -1, "layer": "I"})
    doc = load(tmp_path, build, anchor=(0, 0, 40, 30))
    sub = layer(doc, "I").subpaths[0]
    # mirrored about x: (10,0)->(-10,0), (5,5)->(-5,5); plus insertion (20,10); y' = 30 - y
    ends = {tuple(np.round(sub.points[0], 6)), tuple(np.round(sub.points[-1], 6))}
    assert ends == {(10.0, 20.0), (15.0, 15.0)}
    pts = dense(sub)
    assert np.abs(np.hypot(pts[:, 0] - 15, pts[:, 1] - 20) - 5).max() < 2e-3   # centre (15, 20)
    assert sub.length(1e-4) == pytest.approx(5 * math.pi / 2, abs=2e-3)


def test_non_uniformly_scaled_circle_becomes_an_ellipse(tmp_path):
    def build(m, d):
        b = d.blocks.new("B")
        b.add_circle((0, 0), 2)
        m.add_blockref("B", (15, 10), dxfattribs={"xscale": 3, "yscale": 1, "layer": "I"})
    doc = load(tmp_path, build, anchor=(0, 0, 30, 20))
    pts = dense(layer(doc, "I").subpaths[0])
    assert (pts[:, 0].max() - pts[:, 0].min()) == pytest.approx(12, abs=3e-3)
    assert (pts[:, 1].max() - pts[:, 1].min()) == pytest.approx(4, abs=3e-3)
    assert polygon_area(pts) == pytest.approx(math.pi * 6 * 2, rel=1e-3)


def test_nested_blocks_compose_their_transforms(tmp_path):
    def build(m, d):
        inner = d.blocks.new("INNER")
        inner.add_line((0, 0), (1, 0))
        outer = d.blocks.new("OUTER")
        outer.add_blockref("INNER", (5, 0), dxfattribs={"rotation": 90, "xscale": 2})
        m.add_blockref("OUTER", (10, 10), dxfattribs={"xscale": 3, "yscale": 3, "layer": "N"})
    doc = load(tmp_path, build, anchor=(0, 0, 40, 40))
    sub = layer(doc, "N").subpaths[0]
    # inner (1,0) -> x2 -> (2,0) -> rot90 -> (0,2) -> +(5,0) -> (5,2); outer x3 -> (15,6) +(10,10)
    # inner (0,0) -> (5,0) -> (15,0) -> (25,10)
    assert sub.points == pytest.approx(np.array([(25, 30), (25, 24)]), abs=1e-6)   # y' = 40 - y


def test_insert_inherits_layer_and_byblock_colour(tmp_path):
    def build(m, d):
        d.layers.add("PARTS", color=1)
        b = d.blocks.new("B")
        b.add_line((0, 0), (1, 0))                                    # layer 0, BYLAYER
        b.add_line((0, 1), (1, 1), dxfattribs={"color": 0})           # layer 0, BYBLOCK
        m.add_blockref("B", (5, 5), dxfattribs={"layer": "PARTS", "color": 5})
        m.add_blockref("B", (5, 10), dxfattribs={"layer": "PARTS"})   # insert BYLAYER
    doc = load(tmp_path, build)
    by_name = {l.name: l for l in doc.layers}
    assert set(by_name) == {"anchor", "PARTS", "PARTS #0000ff"}
    assert by_name["PARTS #0000ff"].color == (0, 0, 255)
    assert len(by_name["PARTS #0000ff"].subpaths) == 1
    assert by_name["PARTS"].color == (255, 0, 0)
    # the BYLAYER line of both inserts plus the BYBLOCK line of the BYLAYER insert
    assert len(by_name["PARTS"].subpaths) == 3


def test_layer_colours_aci_true_colour_and_white(tmp_path):
    def build(m, d):
        d.layers.add("RED", color=1)
        tc = d.layers.add("TC")
        tc.rgb = (10, 20, 30)
        d.layers.add("WHITE", color=7)
        d.layers.add("GREEN", color=3)
        for n in ("RED", "TC", "WHITE", "GREEN"):
            m.add_line((0, 0), (5, 5), dxfattribs={"layer": n})
    doc = load(tmp_path, build)
    colours = {l.name: l.color for l in doc.layers}
    assert colours["RED"] == (255, 0, 0)
    assert colours["TC"] == (10, 20, 30)
    assert colours["WHITE"] == (0, 0, 0)
    assert colours["GREEN"] == (0, 255, 0)
    assert [l.name for l in doc.layers] == ["anchor", "RED", "TC", "WHITE", "GREEN"]


def test_entity_colour_overrides_go_to_their_own_layer(tmp_path):
    def build(m, d):
        d.layers.add("RED", color=1)
        m.add_line((0, 0), (5, 5), dxfattribs={"layer": "RED"})
        m.add_line((0, 1), (5, 6), dxfattribs={"layer": "RED", "color": 3})
        m.add_line((0, 2), (5, 7), dxfattribs={"layer": "RED", "true_color": 0x112233})
        m.add_line((0, 3), (5, 8), dxfattribs={"layer": "RED", "color": 7})
        m.add_line((0, 4), (5, 9), dxfattribs={"layer": "RED", "color": 3})
    doc = load(tmp_path, build)
    by_name = {l.name: l for l in doc.layers}
    assert set(by_name) == {"anchor", "RED", "RED #00ff00", "RED #112233", "RED #000000"}
    assert by_name["RED #00ff00"].color == (0, 255, 0) and len(by_name["RED #00ff00"].subpaths) == 2
    assert by_name["RED #112233"].color == (0x11, 0x22, 0x33)
    assert by_name["RED #000000"].color == (0, 0, 0)
    assert len(by_name["RED"].subpaths) == 1


def test_unconvertible_entities_are_counted_not_converted(tmp_path):
    def build(m, d):
        m.add_text("hello", dxfattribs={"insert": (1, 1), "height": 2})
        m.add_text("again", dxfattribs={"insert": (1, 5), "height": 2})
        m.add_mtext("multi", dxfattribs={"insert": (3, 3)})
        m.add_point((4, 4))
        m.add_line((0, 0), (3, 3), dxfattribs={"layer": "ok"})
    doc = load(tmp_path, build)
    assert doc.meta["skipped"] == {"TEXT": 2, "MTEXT": 1, "POINT": 1}
    assert {l.name for l in doc.layers} == {"anchor", "ok"}


def test_hatch_boundaries_become_closed_subpaths(tmp_path):
    def build(m, d):
        h = m.add_hatch(color=2, dxfattribs={"layer": "H"})
        h.paths.add_polyline_path([(1, 1), (9, 1), (9, 9), (1, 9)], is_closed=True)
        h2 = m.add_hatch(dxfattribs={"layer": "H2"})
        e = h2.paths.add_edge_path()
        e.add_arc((15, 10), 4, 0, 180)
        e.add_line((11, 10), (19, 10))
    doc = load(tmp_path, build, anchor=(0, 0, 30, 20))
    sq = layer(doc, "H #ffff00").subpaths[0]      # the hatch has its own colour (ACI 2)
    assert sq.closed and abs(sq.signed_area()) == pytest.approx(64)
    half = layer(doc, "H2 #000000").subpaths[0]   # ezdxf gives hatches ACI 7 explicitly
    assert half.closed and polygon_area(dense(half)) == pytest.approx(math.pi * 16 / 2, rel=2e-3)


@pytest.mark.parametrize(
    "units, expected_mm, unit_name, assumed",
    [(1, 25.4, "in", False), (4, 1.0, "mm", False), (5, 10.0, "cm", False),
     (6, 1000.0, "m", False), (2, 304.8, "ft", False)],
)
def test_units_come_from_insunits(tmp_path, units, expected_mm, unit_name, assumed):
    def build(m, d):
        m.add_lwpolyline([(0, 0), (1, 0), (1, 1), (0, 1)], close=True, dxfattribs={"layer": "sq"})
    doc = load(tmp_path, build, units=units, anchor=None)
    assert doc.width_mm == pytest.approx(expected_mm)
    assert doc.height_mm == pytest.approx(expected_mm)
    assert doc.meta["unit"] == unit_name and doc.meta["unit_assumed"] is assumed
    assert abs(layer(doc, "sq").subpaths[0].signed_area()) == pytest.approx(expected_mm ** 2)


def test_unset_units_use_the_default_unit(tmp_path):
    def build(m, d):
        m.add_lwpolyline([(0, 0), (2, 0), (2, 1), (0, 1)], close=True)
    doc = load(tmp_path, build, units=0, anchor=None)
    assert (doc.width_mm, doc.height_mm) == pytest.approx((2, 1))
    assert doc.meta["unit"] == "mm" and doc.meta["unit_assumed"] is True
    doc = load(tmp_path, build, units=0, anchor=None, default_unit="in", name="u2.dxf")
    assert (doc.width_mm, doc.height_mm) == pytest.approx((50.8, 25.4))
    assert doc.meta["unit"] == "in" and doc.meta["unit_assumed"] is True
    # a file that states its units ignores the default
    doc = load(tmp_path, build, units=4, anchor=None, default_unit="in", name="u3.dxf")
    assert (doc.width_mm, doc.height_mm) == pytest.approx((2, 1))


def test_origin_is_the_original_lower_left_corner_in_mm(tmp_path):
    def build(m, d):
        m.add_lwpolyline([(2, -1), (4, -1), (4, 3), (2, 3)], close=True)
    doc = load(tmp_path, build, units=1, anchor=None)
    assert doc.meta["origin_mm"] == pytest.approx((2 * 25.4, -1 * 25.4))
    assert (doc.width_mm, doc.height_mm) == pytest.approx((2 * 25.4, 4 * 25.4))
    pts = doc.layers[0].subpaths[0].points
    assert pts.min(axis=0) == pytest.approx((0, 0)) and pts.max(axis=0) == pytest.approx((50.8, 101.6))


def test_photograph_contours_survive_a_dxf_file(tmp_path):
    from skimage import data, measure, transform

    gray = transform.resize(data.camera(), (96, 96), anti_aliasing=True)
    contours = measure.find_contours(np.pad(gray < 0.45, 1).astype(float), 0.5)
    polys = [c[:-1, ::-1] for c in contours if len(c) >= 4]   # drop the repeated end point
    assert len(polys) > 5

    def build(m, d):
        for p in polys:
            m.add_lwpolyline(p.tolist(), close=True, dxfattribs={"layer": "dark"})
    doc = load(tmp_path, build, anchor=None)
    got = layer(doc, "dark").subpaths
    assert len(got) == len(polys)
    lo = np.min([p.min(axis=0) for p in polys], axis=0)
    hi = np.max([p.max(axis=0) for p in polys], axis=0)
    for g, p in zip(got, polys):
        want = np.column_stack([p[:, 0] - lo[0], hi[1] - p[:, 1]])
        assert g.closed and g.points.shape == want.shape
        assert np.abs(g.points - want).max() < 1e-6
    assert doc.width_mm == pytest.approx(hi[0] - lo[0]) and doc.height_mm == pytest.approx(hi[1] - lo[1])


def test_errors_raise_vector_read_error(tmp_path):
    with pytest.raises(VectorReadError, match="not found"):
        read_dxf(tmp_path / "missing.dxf")
    junk = tmp_path / "junk.dxf"
    junk.write_bytes(b"this is not a dxf file at all\n" * 5)
    with pytest.raises(VectorReadError):
        read_dxf(junk)
    only_text = tmp_path / "text.dxf"
    d = ezdxf.new("R2010")
    d.modelspace().add_text("just words")
    d.saveas(only_text)
    with pytest.raises(VectorReadError, match="no convertible geometry"):
        read_dxf(only_text)
    empty = tmp_path / "empty.dxf"
    ezdxf.new("R2010").saveas(empty)
    with pytest.raises(VectorReadError, match="no convertible geometry"):
        read_dxf(empty)
    with pytest.raises(ValueError, match="default_unit"):
        read_dxf(empty, default_unit="furlong")


def test_a_single_horizontal_line_still_gives_a_valid_document(tmp_path):
    doc = load(tmp_path, lambda m, d: None, anchor=(0, 5, 10, 5))
    assert doc.width_mm == pytest.approx(10) and 0 < doc.height_mm < 0.01


def test_ascii_and_binary_files_read_alike(tmp_path):
    dxf = ezdxf.new("R2010")
    dxf.units = 4
    dxf.modelspace().add_lwpolyline([(0, 0), (5, 0), (5, 5)], close=True)
    dxf.saveas(tmp_path / "a.dxf")
    dxf.saveas(tmp_path / "b.dxf", fmt="bin")
    a, b = read_dxf(tmp_path / "a.dxf"), read_dxf(tmp_path / "b.dxf")
    assert np.allclose(a.layers[0].subpaths[0].points, b.layers[0].subpaths[0].points)


def _max_distance_to_polyline(points, poly, closed):
    """Largest distance from any of ``points`` to the polyline ``poly``."""
    a = poly
    b = np.roll(poly, -1, axis=0) if closed else poly[1:]
    a = a if closed else poly[:-1]
    ab = b - a
    t = ((points[:, None, :] - a[None]) * ab[None]).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-300)[None]
    t = np.clip(t, 0, 1)
    nearest = a[None] + t[..., None] * ab[None]
    return float(np.sqrt(((points[:, None, :] - nearest) ** 2).sum(-1)).min(axis=1).max())


def test_document_to_dxf_to_document_keeps_every_coordinate(tmp_path):
    from universalconvert.export.dxf import write_dxf
    from universalconvert.model import Document, Layer, Subpath

    def circle(cx, cy, r):
        k = 0.5522847498307936 * r
        return [(cx + r, cy), (cx + r, cy + k), (cx + k, cy + r), (cx, cy + r),
                (cx - k, cy + r), (cx - r, cy + k), (cx - r, cy), (cx - r, cy - k),
                (cx - k, cy - r), (cx, cy - r), (cx + k, cy - r), (cx + r, cy - k), (cx + r, cy)]

    # the polylines reach the extreme edges so the document box equals the page
    doc = Document(100, 60, [
        Layer("outline", (200, 30, 30), "line", [
            Subpath([(0, 0), (100, 0), (100, 60), (0, 60)], closed=True),
            Subpath(circle(40, 30, 12), closed=True, curved=True)]),
        Layer("marks", (0, 160, 0), "line", [
            Subpath([(5, 55), (95, 55.25), (50, 10.125)]),
            Subpath([(20, 20), (30, 25), (35, 20), (45, 15)], curved=True)]),
    ])
    for mode in ("polyline", "spline"):
        out = write_dxf(doc, tmp_path / f"rt_{mode}.dxf", curves=mode, flatten_mm=0.005)
        back = read_dxf(out)
        assert (back.width_mm, back.height_mm) == pytest.approx((100, 60), abs=1e-6)
        assert back.meta["origin_mm"] == pytest.approx((0, 0), abs=1e-6)
        assert [(l.name, l.color) for l in back.layers] == [(l.name, l.color) for l in doc.layers]
        for a, b in zip(doc.layers, back.layers):
            assert len(a.subpaths) == len(b.subpaths)
            for sa, sb in zip(a.subpaths, b.subpaths):
                assert sa.closed == sb.closed
                if mode == "spline" or not sa.curved:
                    assert sb.curved == sa.curved
                    assert sa.points.shape == sb.points.shape
                    assert np.abs(sa.points - sb.points).max() < 0.01
                else:
                    # flattened on the way out: every original point is near the new polyline
                    assert _max_distance_to_polyline(sa.flatten(0.002), sb.points, sb.closed) < 0.02


def test_other_spline_kinds_go_through_ezdxf_approximation(tmp_path):
    def build(m, d):
        # a quadratic B-spline: its midpoint is known (de Boor for 3 points = (P0 + 2 P1 + P2) / 4)
        m.add_open_spline([(2, 2), (8, 12), (14, 2)], degree=2, dxfattribs={"layer": "quad"})
        # a spline through fit points must pass through them
        m.add_spline(fit_points=[(2, 15), (10, 18), (20, 15), (28, 18)], dxfattribs={"layer": "fit"})
    doc = load(tmp_path, build)
    quad = dense(layer(doc, "quad").subpaths[0])
    assert quad[0] == pytest.approx((2, 18), abs=1e-6) and quad[-1] == pytest.approx((14, 18), abs=1e-6)
    assert np.hypot(quad[:, 0] - 8, quad[:, 1] - 13).min() < 0.01      # DXF (8, 7) -> page y = 20 - 7
    fit = dense(layer(doc, "fit").subpaths[0])
    for x, y in [(2, 15), (10, 18), (20, 15), (28, 18)]:
        assert np.hypot(fit[:, 0] - x, fit[:, 1] - (20 - y)).min() < 0.02
