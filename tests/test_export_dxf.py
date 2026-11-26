"""The DXF writer is checked by reading its output back with ezdxf and
comparing coordinates, units, layers and colours against known values."""

import numpy as np
import pytest

ezdxf = pytest.importorskip("ezdxf")
from ezdxf import path as ezpath  # noqa: E402

from universalconvert.export.dxf import nearest_aci, write_dxf  # noqa: E402
from universalconvert.model import Document, Layer, Subpath  # noqa: E402


def circle(cx, cy, r):
    k = 0.5522847498307936 * r
    pts = [
        (cx + r, cy),
        (cx + r, cy + k), (cx + k, cy + r), (cx, cy + r),
        (cx - k, cy + r), (cx - r, cy + k), (cx - r, cy),
        (cx - r, cy - k), (cx - k, cy - r), (cx, cy - r),
        (cx + k, cy - r), (cx + r, cy - k), (cx + r, cy),
    ]
    return Subpath(np.array(pts), closed=True, curved=True)


def sample_doc():
    ring = Layer("tone 1", (255, 0, 0), "fill", [circle(40, 30, 25), circle(40, 30, 12)])
    block = Layer("tone 2", (0, 0, 255), "fill",
                  [Subpath([(60, 5), (95, 5), (95, 20), (60, 20)], closed=True)])
    lines = Layer("hatch", (0, 160, 0), "line",
                  [Subpath([(5, 55), (95, 55)]), Subpath([(70, 30), (90, 30), (90, 50)], closed=True)])
    return Document(100, 60, [ring, block, lines, Layer("unused", (1, 2, 3))])


def read(path):
    return ezdxf.readfile(str(path))


def test_units_version_and_measurement(tmp_path):
    out = tmp_path / "a.dxf"
    write_dxf(sample_doc(), out)
    dxf = read(out)
    assert dxf.dxfversion == "AC1024"          # R2010
    assert dxf.header["$INSUNITS"] == 4
    assert dxf.header["$MEASUREMENT"] == 1


def test_layers_have_names_true_colour_and_nearest_aci(tmp_path):
    out = tmp_path / "a.dxf"
    write_dxf(sample_doc(), out)
    dxf = read(out)
    names = [l.dxf.name for l in dxf.layers if l.dxf.name not in ("0", "Defpoints")]
    assert names == ["tone 1", "tone 2", "hatch"]        # the empty layer is dropped
    red = dxf.layers.get("tone 1")
    assert red.dxf.true_color == 0xFF0000 and red.dxf.color == 1
    blue = dxf.layers.get("tone 2")
    assert blue.dxf.true_color == 0x0000FF and blue.dxf.color == 5
    green = dxf.layers.get("hatch")
    assert green.dxf.true_color == 0x00A000
    # the stored index really is the closest AutoCAD colour
    from ezdxf import colors
    rgb = np.array(tuple(colors.aci2rgb(green.dxf.color)))
    best = min(range(1, 256), key=lambda i: np.sum((np.array(tuple(colors.aci2rgb(i))) - (0, 160, 0)) ** 2))
    assert np.sum((rgb - (0, 160, 0)) ** 2) == np.sum((np.array(tuple(colors.aci2rgb(best))) - (0, 160, 0)) ** 2)
    assert nearest_aci((255, 0, 0)) == 1 and nearest_aci((0, 255, 0)) == 3
    # entities are BYLAYER and sit on their layer
    for e in dxf.modelspace():
        assert e.dxf.color == 256 and not e.dxf.hasattr("true_color")
    assert {e.dxf.layer for e in dxf.modelspace()} == {"tone 1", "tone 2", "hatch"}


def test_lwpolyline_coordinates_flip_y_and_closed_flags(tmp_path):
    out = tmp_path / "a.dxf"
    write_dxf(sample_doc(), out)
    msp = read(out).modelspace()
    block = [e for e in msp if e.dxf.layer == "tone 2"]
    assert len(block) == 1 and block[0].dxftype() == "LWPOLYLINE" and block[0].closed
    pts = [tuple(p) for p in block[0].get_points("xy")]
    expected = [(60, 55), (95, 55), (95, 40), (60, 40)]      # y -> 60 - y
    assert np.allclose(pts, expected, atol=1e-3)
    hatch = [e for e in msp if e.dxf.layer == "hatch"]
    open_line = next(e for e in hatch if not e.closed)
    assert np.allclose([tuple(p) for p in open_line.get_points("xy")], [(5, 5), (95, 5)], atol=1e-3)
    tri = next(e for e in hatch if e.closed)
    assert len(tri) == 3


def test_polyline_mode_flattens_within_tolerance(tmp_path):
    out = tmp_path / "a.dxf"
    write_dxf(sample_doc(), out, flatten_mm=0.02)
    msp = read(out).modelspace()
    ring = [e for e in msp if e.dxf.layer == "tone 1"]
    assert len(ring) == 2 and all(e.dxftype() == "LWPOLYLINE" and e.closed for e in ring)
    for e, r in zip(ring, (25, 12)):
        v = np.array([tuple(p) for p in e.get_points("xy")])
        # every vertex lies on the bezier circle (error of a Bezier circle is 2.7e-4 r)
        radius = np.hypot(v[:, 0] - 40, v[:, 1] - 30)
        assert np.abs(radius - r).max() < 3e-4 * r + 1e-6
        # chord sag between neighbouring vertices stays under the tolerance
        chord = np.hypot(*(v - np.roll(v, -1, axis=0)).T)
        sag = r - np.sqrt(np.maximum(r * r - (chord / 2) ** 2, 0))
        assert sag.max() < 0.02 + 3e-4 * r
        assert len(v) > 20


def test_spline_mode_writes_exact_splines_for_curves_only(tmp_path):
    out = tmp_path / "a.dxf"
    write_dxf(sample_doc(), out, curves="spline")
    msp = read(out).modelspace()
    kinds = sorted(e.dxftype() for e in msp)
    assert kinds == ["LWPOLYLINE"] * 3 + ["SPLINE"] * 2
    splines = [e for e in msp if e.dxftype() == "SPLINE"]
    for sp, r in zip(splines, (25, 12)):
        assert sp.dxf.degree == 3
        p = ezpath.make_path(sp)
        dense = np.array([(v.x, v.y) for v in p.flattening(0.001)])
        radius = np.hypot(dense[:, 0] - 40, dense[:, 1] - 30)
        assert np.abs(radius - r).max() < 4e-4 * r        # on the original Bezier circle
        assert abs(dense[:, 1].min() - (60 - 30 - r)) < 1e-3  # y flipped: 60-(30+r)
        assert np.allclose(dense[0], dense[-1], atol=1e-6)    # the chain closes


def test_fill_layers_are_closed_outlines(tmp_path):
    out = tmp_path / "a.dxf"
    write_dxf(sample_doc(), out)
    msp = read(out).modelspace()
    assert not [e for e in msp if e.dxftype() == "HATCH"]
    assert all(e.closed for e in msp if e.dxf.layer in ("tone 1", "tone 2"))


def test_layer_names_are_sanitised_and_unique(tmp_path):
    def lay(name, c):
        return Layer(name, c, "line", [Subpath([(0, 0), (1, 1)])])

    doc = Document(10, 10, [lay("a/b<c>", (1, 1, 1)), lay("a_b_c_", (2, 2, 2)), lay("A_B_C_", (3, 3, 3)),
                            lay("x" * 300, (4, 4, 4)), lay("", (5, 5, 5)), lay("ok name-1", (6, 6, 6))])
    out = tmp_path / "n.dxf"
    write_dxf(doc, out)
    names = [l.dxf.name for l in read(out).layers if l.dxf.name not in ("0", "Defpoints")]
    assert names == ["a_b_c_", "a_b_c__2", "A_B_C__3", "x" * 255, "_", "ok name-1"]
    assert all(len(n) <= 255 for n in names)


def test_layer_structure_survives_with_many_layers_and_curves_modes(tmp_path):
    doc = sample_doc()
    for mode in ("polyline", "spline"):
        out = tmp_path / f"{mode}.dxf"
        write_dxf(doc, out, curves=mode)
        assert read(out).audit().errors == []


def test_photograph_contours_round_trip_through_the_file(tmp_path):
    from skimage import data, measure, transform

    gray = transform.resize(data.astronaut()[..., 1], (96, 96), anti_aliasing=True)
    contours = measure.find_contours(np.pad(gray < 0.4, 1).astype(float), 0.5)
    subs = [Subpath(c[:, ::-1] + 0.5, closed=True) for c in contours if len(c) >= 3]
    assert len(subs) > 5
    doc = Document(98, 98, [Layer("dark", (0, 0, 0), "fill", subs)])
    out = tmp_path / "photo.dxf"
    write_dxf(doc, out)
    entities = list(read(out).modelspace())
    assert len(entities) == len(subs)
    for e, s in zip(entities, subs):
        got = np.array([tuple(p) for p in e.get_points("xy")])
        want = s.points * [1, -1] + [0, 98]
        assert got.shape == want.shape and np.abs(got - want).max() < 1e-6


def test_refuses_bad_documents_and_arguments(tmp_path):
    shared = Document(10, 10, [
        Layer("a", (9, 9, 9), "line", [Subpath([(0, 0), (1, 1)])]),
        Layer("b", (9, 9, 9), "line", [Subpath([(2, 2), (3, 3)])])])
    with pytest.raises(ValueError, match="share colour"):
        write_dxf(shared, tmp_path / "x.dxf")
    assert not (tmp_path / "x.dxf").exists()
    write_dxf(shared, tmp_path / "ok.dxf", distinct_colors=False)
    with pytest.raises(ValueError, match="curves"):
        write_dxf(sample_doc(), tmp_path / "y.dxf", curves="arcs")
    nan = Document(10, 10, [Layer("n", (0, 0, 0), "line", [Subpath([(0, 0), (np.nan, 1)])])])
    with pytest.raises(ValueError, match="non-finite"):
        write_dxf(nan, tmp_path / "z.dxf")


def test_write_creates_folders_and_leaves_no_temp_files(tmp_path):
    target = tmp_path / "deep" / "er" / "out.dxf"
    assert write_dxf(sample_doc(), target) == target
    assert [p.name for p in target.parent.iterdir()] == ["out.dxf"]
    write_dxf(sample_doc(), target)          # overwriting also leaves nothing behind
    assert [p.name for p in target.parent.iterdir()] == ["out.dxf"]
