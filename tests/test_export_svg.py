"""The SVG writer is checked by re-parsing its output with svgelements and by
rendering it with resvg, an independent renderer, then comparing with
universalconvert.rasterize."""

import io
import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from PIL import Image

from universalconvert.export.svg import svg_text, write_svg
from universalconvert.model import Document, Layer, Subpath
from universalconvert.rasterize import render_colors

resvg_py = pytest.importorskip("resvg_py")
svgelements = pytest.importorskip("svgelements")

NS = {"s": "http://www.w3.org/2000/svg", "i": "http://www.inkscape.org/namespaces/inkscape"}
INK = "{http://www.inkscape.org/namespaces/inkscape}"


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
    ring = Layer("tone 1 <ring> & \"co\"", (255, 0, 0), "fill",
                 [circle(40, 30, 25), circle(40, 30, 12)])
    block = Layer("tone 2 blöck", (0, 0, 255), "fill",
                  [Subpath([(60, 5), (95, 5), (95, 20), (60, 20)], closed=True)])
    lines = Layer("hatch", (0, 160, 0), "line",
                  [Subpath([(5, 55), (95, 55)]), Subpath([(70, 30), (90, 30), (90, 50)], closed=True)])
    return Document(100, 60, [ring, block, lines, Layer("unused", (1, 2, 3))], title="sample")


def render_svg(text: str, width_px: int, height_px: int) -> np.ndarray:
    """resvg needs dpi=96 to resolve mm units. It rounds the height up, so
    allow one extra pixel row/column and compare the common area."""
    png = resvg_py.svg_to_bytes(svg_string=text, width=width_px, dpi=96.0, background="#ffffff")
    img = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(np.float64)
    assert 0 <= img.shape[0] - height_px <= 1 and img.shape[1] == width_px
    return img[:height_px]


def test_root_declares_physical_size_in_millimetres():
    root = ET.fromstring(svg_text(sample_doc()).encode("utf-8"))
    assert root.get("width") == "100mm" and root.get("height") == "60mm"
    assert root.get("viewBox") == "0 0 100 60"
    # an independent parser agrees on the size (svgelements works in 96-dpi px)
    svg = svgelements.SVG.parse(io.StringIO(svg_text(sample_doc())), ppi=96)
    assert svg.width * 25.4 / 96 == pytest.approx(100, abs=1e-3)
    assert svg.height * 25.4 / 96 == pytest.approx(60, abs=1e-3)


def test_fractional_size_and_precision():
    text = svg_text(Document(12.3456, 7.0, [Layer("a", (0, 0, 0), "line",
                                                  [Subpath([(0.123456, 0), (1, 2.5)])])]),
                    precision=2)
    root = ET.fromstring(text)
    assert root.get("width") == "12.35mm" and root.get("height") == "7mm"
    assert 'd="M0.12 0L1 2.5"' in text


def test_layer_groups_ids_labels_titles_and_order():
    text = svg_text(sample_doc())
    root = ET.fromstring(text.encode("utf-8"))
    groups = root.findall("s:g", NS)
    assert [g.get("id") for g in groups] == ["layer-1", "layer-2", "layer-3"]  # empty one dropped
    assert all(g.get(INK + "groupmode") == "layer" for g in groups)
    assert [g.get(INK + "label") for g in groups] == [
        'tone 1 <ring> & "co"', "tone 2 blöck", "hatch"]
    assert [g.find("s:title", NS).text for g in groups] == [
        'tone 1 <ring> & "co"', "tone 2 blöck", "hatch"]
    assert [len(g.findall("s:path", NS)) for g in groups] == [1, 1, 1]
    assert text.startswith('<?xml version="1.0" encoding="UTF-8"?>')


def test_plain_output_has_no_css_transforms_defs_or_use():
    text = svg_text(sample_doc())
    for forbidden in ("<style", "transform", "<defs", "<use", "clip", "class="):
        assert forbidden not in text


def test_path_data_uses_only_absolute_mlcz_and_straight_beziers_become_lines():
    straight = Subpath([(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (3, 3)], curved=True)
    doc = Document(10, 10, [Layer("l", (0, 0, 0), "line", [straight, circle(5, 5, 2)])])
    d = re.search(r' d="([^"]*)"', svg_text(doc)).group(1)
    assert set(re.findall(r"[A-Za-z]", d)) <= set("MLCZ")
    assert d.startswith("M0 0L3 0L3 3M7 5C")
    assert d.endswith("Z")


def test_layer_attributes_by_mode_and_fill_style():
    fill = Layer("f", (18, 52, 86), "fill", [Subpath([(1, 1), (5, 1), (5, 5)], closed=True)])
    line = Layer("l", (255, 171, 0), "line", [Subpath([(0, 0), (9, 9)])])
    doc = Document(10, 10, [fill, line])

    def attrs(style):
        root = ET.fromstring(svg_text(doc, fill_style=style, stroke_mm=0.25))
        return [dict(g.find("s:path", NS).attrib) for g in root.findall("s:g", NS)]

    f, l = attrs("fill")
    assert (f["fill"], f["stroke"], f["fill-rule"]) == ("#123456", "none", "evenodd")
    assert l["fill"] == "none" and l["stroke"] == "#ffab00" and l["stroke-width"] == "0.25"
    assert l["stroke-linecap"] == "round" and l["stroke-linejoin"] == "round"
    f, _ = attrs("outline")
    assert (f["fill"], f["stroke"], f["stroke-width"]) == ("none", "#123456", "0.25")
    f, _ = attrs("both")
    assert (f["fill"], f["stroke"], f["stroke-width"]) == ("#123456", "#123456", "0.25")
    with pytest.raises(ValueError, match="fill_style"):
        svg_text(doc, fill_style="shaded")


def test_reparsed_geometry_matches_the_document():
    svg = svgelements.SVG.parse(io.StringIO(svg_text(sample_doc())), ppi=96)
    paths = [e for e in svg.elements() if isinstance(e, svgelements.Path)]
    assert len(paths) == 3
    px = 25.4 / 96
    x0, y0, x1, y1 = (v * px for v in paths[0].bbox())
    assert (x0, y0, x1, y1) == pytest.approx((15, 5, 65, 55), abs=1e-3)   # outer circle
    x0, y0, x1, y1 = (v * px for v in paths[1].bbox())
    assert (x0, y0, x1, y1) == pytest.approx((60, 5, 95, 20), abs=1e-3)


def test_render_matches_independent_rasteriser():
    doc = sample_doc()
    ppm = 8
    got = render_svg(svg_text(doc, stroke_mm=0.5), 800, 480)
    want = render_colors(doc, ppm, supersample=4, stroke_mm=0.5).astype(np.float64)
    assert got.shape == want.shape
    assert np.abs(got - want).mean() < 1.5

    def px(x, y):
        return tuple(int(v) for v in got[int(y * ppm), int(x * ppm)])

    assert px(40, 30) == (255, 255, 255)   # hole: even-odd
    assert px(40, 11) == (255, 0, 0)
    assert px(77, 12) == (0, 0, 255)
    assert px(50, 55.05) == (0, 160, 0)
    assert px(85, 35) == (255, 255, 255)   # closed stroke is not filled
    assert px(2, 2) == (255, 255, 255)


def test_filled_area_is_right():
    doc = Document(100, 100, [Layer("disc", (0, 0, 0), "fill", [circle(50, 50, 40)])])
    img = render_svg(svg_text(doc), 1000, 1000)
    dark = (img[..., 0] < 128).sum() / 100.0
    assert dark == pytest.approx(np.pi * 40 * 40, rel=3e-3)


def test_photograph_contours_render_like_the_thresholded_photo():
    """A real photograph (the cameraman), thresholded and traced into nested
    contours with scikit-image, written as SVG and rendered by resvg."""
    from skimage import data, measure, transform

    gray = transform.resize(data.camera(), (128, 128), anti_aliasing=True)
    mask = np.pad(gray < 0.45, 1)  # padded so every contour closes
    # find_contours reports pixel-centre coordinates; pixel i spans [i, i+1]
    contours = measure.find_contours(mask.astype(float), 0.5)
    subs = [Subpath(c[:, ::-1] + 0.5, closed=True) for c in contours if len(c) >= 3]
    assert len(subs) > 10
    doc = Document(130, 130, [Layer("dark", (0, 0, 0), "fill", subs)])
    img = render_svg(svg_text(doc), 130 * 4, 130 * 4)[..., 0]
    dark = img < 128
    # Reference: the mask itself, upsampled by nearest neighbour.
    ref = np.kron(mask, np.ones((4, 4), dtype=bool))
    agreement = (dark == ref).mean()
    assert agreement > 0.97
    assert abs(dark.sum() / ref.sum() - 1) < 0.03
    # and the writer's own rasteriser agrees with resvg
    ours = render_colors(doc, 4, supersample=2)[..., 0] < 128
    assert (ours == dark).mean() > 0.99


def test_output_is_deterministic():
    assert svg_text(sample_doc()) == svg_text(sample_doc())


def test_refuses_a_document_with_problems():
    shared = Document(10, 10, [
        Layer("a", (9, 9, 9), "fill", [Subpath([(0, 0), (1, 0), (1, 1)], closed=True)]),
        Layer("b", (9, 9, 9), "fill", [Subpath([(2, 2), (3, 2), (3, 3)], closed=True)])])
    with pytest.raises(ValueError, match="share colour"):
        svg_text(shared)
    assert "<svg" in svg_text(shared, distinct_colors=False)
    open_fill = Document(10, 10, [Layer("a", (9, 9, 9), "fill", [Subpath([(0, 0), (1, 1)])])])
    with pytest.raises(ValueError, match="open"):
        svg_text(open_fill)


def test_empty_document_is_valid_svg():
    root = ET.fromstring(svg_text(Document(30, 20)))
    assert root.get("width") == "30mm" and root.findall("s:g", NS) == []


def test_control_characters_in_names_do_not_break_the_xml():
    doc = Document(10, 10, [Layer("bad\x00name\x0b!", (0, 0, 0), "line", [Subpath([(0, 0), (1, 1)])])])
    root = ET.fromstring(svg_text(doc).encode("utf-8"))
    assert root.find("s:g", NS).get(INK + "label") == "bad name !"


def test_write_svg_creates_folders_and_leaves_no_temp_files(tmp_path):
    target = tmp_path / "deep" / "er" / "out.svg"
    assert write_svg(sample_doc(), target) == target
    assert target.read_bytes().decode("utf-8") == svg_text(sample_doc())
    assert [p.name for p in target.parent.iterdir()] == ["out.svg"]
