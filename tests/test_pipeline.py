"""Engraving jobs and exporting, checked against independent facts: analytic
shapes, a second reader for every written file, and rendering."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import pytest
import skimage.data as skdata
from PIL import Image, ImageDraw

from universalconvert import pipeline
from universalconvert.importers.dxf_in import read_dxf
from universalconvert.importers.svg_in import read_svg
from universalconvert.model import Document, Layer, Subpath
from universalconvert.palette import hex_color, lightburn_layer
from universalconvert.pipeline import (
    band_hatch_params,
    engrave,
    export_document,
    layer_sheet,
    resolve_output,
)
from universalconvert.rasterize import fill_coverage, render_tone
from universalconvert.settings import (
    EngraveSettings,
    ExportSettings,
    HatchSettings,
    PrepSettings,
    SettingsError,
)


# --------------------------------------------------------------------------
# fixtures and helpers
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def astronaut() -> Image.Image:
    return Image.fromarray(skdata.astronaut()).resize((256, 256), Image.Resampling.LANCZOS)


@pytest.fixture(scope="module")
def camera() -> Image.Image:
    return Image.fromarray(skdata.camera()).resize((256, 256), Image.Resampling.LANCZOS).convert("RGB")


def _settings(mode: str, width_mm: float = 50.0, **prep) -> EngraveSettings:
    s = EngraveSettings(mode=mode, prep=PrepSettings(width_mm=width_mm, auto_levels=False, **prep))
    return s


def _drawn_mm(layer: Layer) -> float:
    return sum(sub.length() for sub in layer.subpaths)


def _fill_area_mm2(layer: Layer, doc: Document, ppm: float = 8.0) -> float:
    cov = fill_coverage(layer, doc.width_mm, doc.height_mm, ppm, 2)
    return float(cov.sum()) / (ppm * ppm)


def _page_mm_of_pdf(path: Path) -> list[tuple[float, float]]:
    pdf = pdfium.PdfDocument(str(path))
    try:
        return [tuple(v * 25.4 / 72.0 for v in pdf[i].get_size()) for i in range(len(pdf))]
    finally:
        pdf.close()


def _disc_image(size=240, radius=70, hole=0) -> Image.Image:
    im = Image.new("L", (size, size), 255)
    d = ImageDraw.Draw(im)
    c = size // 2
    d.ellipse([c - radius, c - radius, c + radius, c + radius], fill=0)
    if hole:
        d.ellipse([c - hole, c - hole, c + hole, c + hole], fill=255)
    return im.convert("RGB")


# --------------------------------------------------------------------------
# band_hatch_params: arithmetic from the docstring
# --------------------------------------------------------------------------
def test_band_hatch_params_values():
    h = HatchSettings(levels=5, spacing_dark_mm=0.2, spacing_light_mm=1.0, angle_deg=30,
                      angle_step_deg=10, crosshatch_levels=2)
    p = band_hatch_params(h)
    assert len(p) == 4
    assert [x[0] for x in p] == pytest.approx([0.2, 0.2 + 0.8 / 3, 0.2 + 1.6 / 3, 1.0])
    assert [x[1] for x in p] == [60.0, 50.0, 40.0, 30.0]
    assert [x[2] for x in p] == [True, True, False, False]


def test_band_hatch_params_single_band():
    p = band_hatch_params(HatchSettings(levels=2, spacing_dark_mm=0.3, spacing_light_mm=2.0, angle_deg=15))
    assert p == [(0.3, 15.0, False)]


# --------------------------------------------------------------------------
# tone mode
# --------------------------------------------------------------------------
@pytest.mark.parametrize("stacking", ["separate", "cumulative"])
def test_engrave_tone_astronaut_matches_picture(astronaut, stacking):
    s = _settings("tone")
    s.tone.stacking = stacking
    doc = engrave(astronaut, s, title="astro")
    assert doc.title == "astro"
    assert (doc.width_mm, doc.height_mm) == pytest.approx((50.0, 50.0))
    assert len(doc.layers) == s.tone.levels - 1
    assert all(l.mode == "fill" and not l.is_empty for l in doc.layers)
    colours = [l.color for l in doc.layers]
    assert len(set(colours)) == len(colours)
    assert colours[-1] == (0, 0, 0)  # darkest layer is LightBurn 00
    assert doc.problems() == []
    # Independent check: the simulated engraving resembles the greyscale
    # picture (PIL's own conversion, not the package's).
    ppm = 5.0
    sim = render_tone(doc, ppm)
    ref = np.asarray(
        astronaut.convert("L").resize((sim.shape[1], sim.shape[0]), Image.Resampling.LANCZOS), dtype=np.float64
    ) / 255.0
    assert np.corrcoef(sim.ravel(), ref.ravel())[0, 1] > 0.93
    assert np.abs(sim - ref).mean() < 0.10
    assert abs(float((sim - ref).mean())) < 0.04


def test_engrave_tone_camera_cumulative_layers_nest(camera):
    s = _settings("tone")
    s.tone.stacking = "cumulative"
    doc = engrave(camera, s)
    areas = [_fill_area_mm2(l, doc) for l in doc.layers]
    # lightest first: each cumulative layer covers at most what the previous did
    assert all(a >= b - 0.5 for a, b in zip(areas, areas[1:]))
    assert areas[0] > areas[-1] * 1.5


def test_engrave_separate_layers_do_not_overlap(camera):
    doc = engrave(camera, _settings("tone"))
    ppm = 8.0
    cov = [fill_coverage(l, doc.width_mm, doc.height_mm, ppm, 2) for l in doc.layers]
    total = np.sum(cov, axis=0)
    assert total.max() <= 1.05


def test_engrave_levels_and_balanced_thresholds(camera):
    s = _settings("tone")
    s.tone.levels = 4
    s.tone.thresholds = "balanced"
    doc = engrave(camera, s)
    assert len(doc.layers) == 3
    assert doc.meta["mode"] == "tone"


def test_engrave_page_size_follows_aspect_and_height(astronaut):
    wide = astronaut.resize((300, 150))
    doc = engrave(wide, _settings("tone", width_mm=60.0))
    assert (doc.width_mm, doc.height_mm) == pytest.approx((60.0, 30.0))
    s = EngraveSettings(prep=PrepSettings(height_mm=20.0))
    s.tone.resolution = 4
    doc = engrave(wide, s)
    assert (doc.width_mm, doc.height_mm) == pytest.approx((40.0, 20.0))


def test_engrave_invert_flips_tone(camera):
    s = _settings("tone")
    plain = render_tone(engrave(camera, s), 4)
    s.prep.invert = True
    inv = render_tone(engrave(camera, s), 4)
    assert np.corrcoef(plain.ravel(), inv.ravel())[0, 1] < -0.85


def test_engrave_rejects_bad_settings(astronaut):
    s = _settings("tone")
    s.tone.levels = 1
    with pytest.raises(SettingsError, match="levels"):
        engrave(astronaut, s)
    s = _settings("tone")
    s.mode = "sculpt"  # type: ignore[assignment]
    with pytest.raises(SettingsError, match="mode"):
        engrave(astronaut, s)


def test_engrave_refuses_oversized_job(astronaut):
    s = _settings("tone", width_mm=5000.0)
    s.tone.resolution = 20
    with pytest.raises(SettingsError, match="too large"):
        engrave(astronaut, s)


def test_engrave_full_size_sanity():
    img = Image.fromarray(skdata.astronaut())  # 512 x 512, default settings
    doc = engrave(img, EngraveSettings())
    assert doc.width_mm == pytest.approx(101.6)
    assert len(doc.non_empty_layers()) >= 4
    assert doc.node_count > 1000


# --------------------------------------------------------------------------
# hatch mode
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def hatch_doc(camera):
    s = _settings("hatch")
    s.hatch.crosshatch_levels = 0
    return engrave(camera, s), s


def test_hatch_density_rises_with_darkness(hatch_doc):
    doc, _s = hatch_doc
    layers = doc.layers
    assert len(layers) == 5
    assert all(l.mode == "line" for l in layers)
    spacings = [l.meta["spacing_mm"] for l in layers]
    assert spacings == sorted(spacings, reverse=True)
    assert spacings[0] == pytest.approx(1.2) and spacings[-1] == pytest.approx(0.25)
    # drawn length per unit area of the band, measured per layer
    tone_s = _settings("tone")
    # Measure the areas of the very regions that were hatched: the tone trace
    # must split the picture with the hatch job's band settings, which have
    # their own defaults (more smoothing than tone layers).
    for name in ("levels", "thresholds", "stacking", "smooth_mm", "resolution",
                 "min_area_mm2", "simplify_mm"):
        setattr(tone_s.tone, name, getattr(_s.hatch, name))
    tone_doc = engrave(Image.fromarray(skdata.camera()).resize((256, 256)).convert("RGB"), tone_s)
    for hl, tl in zip(layers, tone_doc.layers):
        area = _fill_area_mm2(tl, tone_doc)
        assert area > 20
        expected = area / hl.meta["spacing_mm"]
        got = _drawn_mm(hl)
        # lines are shortened by min-segment dropping and edge effects; a few percent
        assert got == pytest.approx(expected, rel=0.12), hl.name
    densities = [_drawn_mm(l) / _fill_area_mm2(t, tone_doc) for l, t in zip(layers, tone_doc.layers)]
    assert densities == sorted(densities)


def test_hatch_layer_names_and_meta(hatch_doc):
    doc, s = hatch_doc
    assert doc.meta["mode"] == "hatch" and doc.meta["levels"] == 6
    assert doc.layers[0].name.startswith("Hatch 1 of 5 - ")
    for l in doc.layers:
        assert l.meta["kind"] == "hatch"
        assert "tone" not in l.meta
        assert l.meta["stacking"] == "separate"
    assert doc.layers[-1].color == (0, 0, 0)


def test_hatch_lines_have_the_layer_angle(hatch_doc):
    doc, s = hatch_doc
    for l in doc.layers:
        want = l.meta["angle_deg"]
        for sub in l.subpaths[:30]:
            d = sub.points[-1] - sub.points[0]
            got = math.degrees(math.atan2(-d[1], d[0])) % 180.0  # y is down
            assert min(abs(got - want % 180.0), 180 - abs(got - want % 180.0)) < 0.5


def test_hatch_crosshatch_doubles_dark_layers(camera):
    base = _settings("hatch")
    cross = _settings("hatch")
    cross.hatch.crosshatch_levels = 2
    a = engrave(camera, base)
    b = engrave(camera, cross)
    for k in (0, 1):  # the two lightest layers are untouched...
        assert _drawn_mm(b.layers[k]) == pytest.approx(_drawn_mm(a.layers[k]))
    for k in (3, 4):  # ...the two darkest get a second set at right angles
        assert _drawn_mm(b.layers[k]) == pytest.approx(2 * _drawn_mm(a.layers[k]), rel=0.1)
        assert b.layers[k].meta["crosshatch"] is True
    angles = set()
    for sub in b.layers[4].subpaths:
        d = sub.points[-1] - sub.points[0]
        angles.add(round(math.degrees(math.atan2(-d[1], d[0])) % 180.0))
    assert angles == {45, 135}


def test_hatch_cumulative_covers_more_than_separate(camera):
    sep = _settings("hatch")
    cum = _settings("hatch")
    cum.hatch.stacking = "cumulative"
    a, b = engrave(camera, sep), engrave(camera, cum)
    assert _drawn_mm(b.layers[0]) > _drawn_mm(a.layers[0])
    assert b.layers[0].meta["stacking"] == "cumulative"


def test_hatch_astronaut_simulation_resembles_picture(astronaut):
    s = _settings("hatch")
    s.hatch.spacing_light_mm = 0.9
    doc = engrave(astronaut, s)
    for l in doc.layers:
        l.meta["tone"] = 0.0  # lines are burned fully dark
    sim = render_tone(doc, 8, stroke_mm=0.1)
    ref = np.asarray(astronaut.convert("L").resize((sim.shape[1], sim.shape[0])), dtype=np.float64) / 255.0
    # compare after the same blur so line structure averages out
    from scipy import ndimage

    a = ndimage.gaussian_filter(sim, 12)
    b = ndimage.gaussian_filter(ref, 12)
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.85


# --------------------------------------------------------------------------
# outline mode
# --------------------------------------------------------------------------
def test_outline_of_a_disc_is_a_circle():
    img = _disc_image(size=240, radius=70)
    s = EngraveSettings(mode="outline", prep=PrepSettings(width_mm=60.0, auto_levels=False))
    doc = engrave(img, s)
    assert len(doc.layers) == 1
    layer = doc.layers[0]
    assert layer.name == "Outline" and layer.mode == "line"
    assert layer.meta["kind"] == "outline"
    assert 0.2 < layer.meta["threshold"] < 0.8
    assert doc.meta == {"mode": "outline", "threshold": layer.meta["threshold"], "centerline": False}
    assert len(layer.subpaths) == 1
    sub = layer.subpaths[0]
    assert sub.closed
    radius_mm = 70 * 60.0 / 240
    flat = sub.flatten(0.005)
    c = np.array([30.0, 30.0])
    r = np.hypot(*(flat - c).T)
    assert r.mean() == pytest.approx(radius_mm, abs=0.15)
    assert r.std() < 0.2  # source pixels are 0.25 mm
    assert abs(sub.signed_area(0.005)) == pytest.approx(math.pi * radius_mm**2, rel=0.02)


def test_outline_ring_gives_outer_and_inner_loops():
    img = _disc_image(size=240, radius=80, hole=40)
    s = EngraveSettings(mode="outline", prep=PrepSettings(width_mm=60.0, auto_levels=False))
    doc = engrave(img, s)
    subs = doc.layers[0].subpaths
    assert len(subs) == 2
    areas = sorted(abs(x.signed_area(0.005)) for x in subs)
    k = 60.0 / 240
    assert areas[0] == pytest.approx(math.pi * (40 * k) ** 2, rel=0.03)
    assert areas[1] == pytest.approx(math.pi * (80 * k) ** 2, rel=0.03)


def test_outline_curves_off_gives_polylines():
    img = _disc_image()
    s = EngraveSettings(mode="outline", prep=PrepSettings(width_mm=60.0, auto_levels=False))
    s.outline.curves = True
    curved = engrave(img, s).layers[0]
    s.outline.curves = False
    poly = engrave(img, s).layers[0]
    assert all(x.curved for x in curved.subpaths)
    assert not any(x.curved for x in poly.subpaths)
    assert curved.node_count < poly.node_count


def test_outline_explicit_threshold_changes_result():
    # light grey disc on white: only a high threshold sees it
    im = Image.new("L", (200, 200), 255)
    ImageDraw.Draw(im).ellipse([40, 40, 160, 160], fill=170)
    s = EngraveSettings(mode="outline", prep=PrepSettings(width_mm=50.0, auto_levels=False))
    s.outline.threshold = 0.3
    assert engrave(im.convert("RGB"), s).layers[0].subpaths == []
    s.outline.threshold = 0.8
    assert len(engrave(im.convert("RGB"), s).layers[0].subpaths) == 1


def test_outline_flat_image_is_empty_not_an_error():
    flat = Image.new("RGB", (80, 80), (255, 255, 255))
    doc = engrave(flat, EngraveSettings(mode="outline", prep=PrepSettings(width_mm=30.0)))
    assert doc.layers[0].subpaths == []
    assert doc.meta["threshold"] == 0.5


def test_outline_of_photograph_stays_on_the_page(camera):
    s = EngraveSettings(mode="outline", prep=PrepSettings(width_mm=50.0))
    doc = engrave(camera, s)
    box = doc.bbox()
    assert box is not None
    assert box[0] >= -1e-6 and box[1] >= -1e-6
    assert box[2] <= doc.width_mm + 1e-6 and box[3] <= doc.height_mm + 1e-6
    assert doc.layers[0].node_count > 100


def test_centerline_of_a_bar_is_one_line_through_its_middle():
    im = Image.new("L", (300, 120), 255)
    ImageDraw.Draw(im).rectangle([30, 50, 270, 69], fill=0)  # 240 x 20 px bar
    s = EngraveSettings(mode="outline", prep=PrepSettings(width_mm=60.0, auto_levels=False))
    s.outline.centerline = True
    doc = engrave(im.convert("RGB"), s)
    layer = doc.layers[0]
    assert layer.name == "Centre lines"
    assert doc.meta["centerline"] is True
    assert len(layer.subpaths) == 1
    pts = layer.subpaths[0].flatten(0.01)
    k = 60.0 / 300  # mm per source pixel
    assert np.allclose(pts[:, 1], 60 * k, atol=0.3)  # y of bar middle
    length = layer.subpaths[0].length()
    assert length == pytest.approx((240 - 20) * k, abs=0.8) or length == pytest.approx(240 * k, abs=1.5)
    assert pts[:, 0].min() >= 30 * k - 0.1 and pts[:, 0].max() <= 270 * k + 0.1


def test_centerline_of_a_ring_is_one_closed_circle():
    img = _disc_image(size=240, radius=80, hole=60)  # ring 20 px thick, mean radius 70 px
    s = EngraveSettings(mode="outline", prep=PrepSettings(width_mm=60.0, auto_levels=False))
    s.outline.centerline = True
    doc = engrave(img, s)
    subs = doc.layers[0].subpaths
    assert len(subs) == 1 and subs[0].closed
    flat = subs[0].flatten(0.01)
    r = np.hypot(*(flat - 30.0).T)
    assert r.mean() == pytest.approx(70 * 0.25, abs=0.3)


# --------------------------------------------------------------------------
# resolve_output
# --------------------------------------------------------------------------
def test_resolve_output_policies(tmp_path):
    p = tmp_path / "a.svg"
    assert resolve_output(p, "rename") == p
    assert resolve_output(p, "skip") == p
    assert resolve_output(p, "overwrite") == p
    p.write_text("x")
    assert resolve_output(p, "overwrite") == p
    assert resolve_output(p, "skip") is None
    assert resolve_output(p, "rename") == tmp_path / "a (2).svg"
    (tmp_path / "a (2).svg").write_text("y")
    assert resolve_output(p, "rename") == tmp_path / "a (3).svg"
    with pytest.raises(ValueError, match="policy"):
        resolve_output(p, "clobber")


# --------------------------------------------------------------------------
# layer sheet
# --------------------------------------------------------------------------
def test_layer_sheet_lists_every_layer_with_lightburn_number(camera):
    s = _settings("hatch")
    s.hatch.crosshatch_levels = 1
    doc = engrave(camera, s)
    text = layer_sheet(doc, "photo.png")
    lines = text.splitlines()
    assert lines[0] == "Source: photo.png"
    assert "Page: 1.97 x 1.97 in (50.0 x 50.0 mm)" in text
    assert f"Layers: {len(doc.non_empty_layers())}" in text
    for number, layer in enumerate(doc.non_empty_layers(), start=1):
        row = next(ln for ln in lines if ln.startswith(f"{number:02d} "))
        assert layer.name in row
        assert hex_color(layer.color) in row
        lb = lightburn_layer(layer.color)
        assert lb is not None and f" {lb} " in row + " "
        assert "Line" in row
        assert f"{layer.node_count}" in row.split()[-1]
    assert "90 deg" in text  # the crosshatched layer says so
    assert lines[-1].startswith("Speed and power")
    assert text.endswith("\n")


def test_layer_sheet_tone_and_unknown_colour():
    doc = Document(40, 20, [
        Layer("Fill", (12, 34, 56), "fill", [Subpath(np.array([[0, 0], [5, 0], [5, 5]]), closed=True)],
              {"tone": 0.25}),
        Layer("Empty", (0, 0, 0), "fill", []),
    ])
    text = layer_sheet(doc)
    assert "Source" not in text
    assert "#0c2238" in text
    assert "75%" in text  # 1 - 0.25 darkness
    assert "Empty" not in text  # empty layers are left out
    row = next(l for l in text.splitlines() if l.startswith("01 "))
    assert " - " in row  # no LightBurn number for that colour


# --------------------------------------------------------------------------
# export_document
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tone_doc(camera):
    return engrave(camera, _settings("tone", width_mm=40.0), title="cam")


def test_export_all_formats_reread_with_other_readers(tone_doc, tmp_path):
    ex = ExportSettings(formats=["svg", "dxf", "pdf"], sidecar=False)
    written = export_document(tone_doc, tmp_path / "out", "cam", ex)
    names = sorted(p.name for p in written)
    assert names == ["cam.dxf", "cam.pdf", "cam.svg"]
    n = len(tone_doc.non_empty_layers())
    svg = read_svg(tmp_path / "out" / "cam.svg")
    assert (svg.width_mm, svg.height_mm) == pytest.approx((40.0, 40.0), abs=0.01)
    assert len(svg.non_empty_layers()) == n
    dxf = read_dxf(tmp_path / "out" / "cam.dxf")
    assert (dxf.width_mm, dxf.height_mm) == pytest.approx((40.0, 40.0), abs=0.6)
    assert len(dxf.non_empty_layers()) == n
    pages = _page_mm_of_pdf(tmp_path / "out" / "cam.pdf")
    assert len(pages) == 1 and pages[0] == pytest.approx((40.0, 40.0), abs=0.05)


def test_export_pdf_renders_like_the_simulation(tone_doc, tmp_path):
    written = export_document(tone_doc, tmp_path, "cam", ExportSettings(formats=["pdf"], sidecar=False))
    pdf = pdfium.PdfDocument(str(written[0]))
    try:
        bmp = pdf[0].render(scale=4 * 25.4 / 72.0).to_pil().convert("L")  # 4 px/mm
    finally:
        pdf.close()
    got = np.asarray(bmp, dtype=np.float64) / 255.0
    sim = render_tone(tone_doc, 4.0)
    # layers are drawn black in the PDF, so compare coverage to "not paper": the
    # darkest layer must sit where the simulation is darkest.
    h = min(got.shape[0], sim.shape[0])
    w = min(got.shape[1], sim.shape[1])
    assert np.corrcoef(got[:h, :w].ravel(), sim[:h, :w].ravel())[0, 1] > 0.5


def test_export_split_layers_line_up_on_the_same_page(tone_doc, tmp_path):
    ex = ExportSettings(formats=["svg", "dxf", "pdf"], split_layers=True, sidecar=True, preview_png=True)
    written = export_document(tone_doc, tmp_path, "cam", ex, source_name="cam.png")
    names = [p.name for p in written]
    n = len(tone_doc.non_empty_layers())
    # main files first
    assert names[:3] == ["cam.svg", "cam.dxf", "cam.pdf"]
    for k in range(1, n + 1):
        for ext in ("svg", "dxf", "pdf"):
            assert f"cam.layer{k:02d}.{ext}" in names
    assert "cam.layers.txt" in names and "cam.preview.png" in names
    assert len(names) == 3 + 3 * n + 2
    # every per-layer file: same page, exactly one layer, that layer's colour
    layers = tone_doc.non_empty_layers()
    for k, layer in enumerate(layers, start=1):
        svg = read_svg(tmp_path / f"cam.layer{k:02d}.svg")
        assert (svg.width_mm, svg.height_mm) == pytest.approx((40.0, 40.0), abs=0.01)
        assert len(svg.non_empty_layers()) == 1
        assert svg.non_empty_layers()[0].color == layer.color
        assert _page_mm_of_pdf(tmp_path / f"cam.layer{k:02d}.pdf")[0] == pytest.approx((40.0, 40.0), abs=0.05)
        d = read_dxf(tmp_path / f"cam.layer{k:02d}.dxf")
        assert len(d.non_empty_layers()) == 1
    # preview: 10 px per mm
    with Image.open(tmp_path / "cam.preview.png") as pv:
        assert pv.size == (400, 400)
    sheet = (tmp_path / "cam.layers.txt").read_text(encoding="utf-8")
    assert "Source: cam.png" in sheet
    assert sheet == layer_sheet(tone_doc, "cam.png")


def test_export_split_layers_skip_empty_layers(tmp_path):
    sq = Subpath(np.array([[1, 1], [9, 1], [9, 9], [1, 9]]), closed=True)
    doc = Document(10, 10, [Layer("a", (0, 0, 255), "fill", [sq]), Layer("b", (255, 0, 0), "fill", []),
                            Layer("c", (0, 0, 0), "fill", [sq])])
    ex = ExportSettings(formats=["svg"], split_layers=True, sidecar=False)
    names = sorted(p.name for p in export_document(doc, tmp_path, "x", ex))
    assert names == ["x.layer01.svg", "x.layer02.svg", "x.svg"]


def test_export_overwrite_policies(tone_doc, tmp_path):
    ex = ExportSettings(formats=["svg"], sidecar=False, overwrite="rename")
    first = export_document(tone_doc, tmp_path, "cam", ex)
    second = export_document(tone_doc, tmp_path, "cam", ex)
    assert [p.name for p in first] == ["cam.svg"] and [p.name for p in second] == ["cam (2).svg"]
    ex.overwrite = "skip"
    assert export_document(tone_doc, tmp_path, "cam", ex) == []
    before = (tmp_path / "cam.svg").stat().st_mtime_ns
    ex.overwrite = "overwrite"
    third = export_document(tone_doc, tmp_path, "cam", ex)
    assert [p.name for p in third] == ["cam.svg"]
    assert (tmp_path / "cam.svg").stat().st_mtime_ns >= before
    assert not (tmp_path / "cam (3).svg").exists()


def test_export_rejects_bad_settings_and_shared_colours(tone_doc, tmp_path):
    with pytest.raises(SettingsError, match="format"):
        export_document(tone_doc, tmp_path, "x", ExportSettings(formats=["eps"]))
    sq = Subpath(np.array([[1, 1], [9, 1], [9, 9], [1, 9]]), closed=True)
    twin = Document(10, 10, [Layer("a", (0, 0, 0), "fill", [sq]), Layer("b", (0, 0, 0), "fill", [sq])])
    with pytest.raises(ValueError, match="share colour"):
        export_document(twin, tmp_path, "twin", ExportSettings(sidecar=False))
    # a plain drawing may reuse a colour
    out = export_document(twin, tmp_path, "twin", ExportSettings(sidecar=False), distinct_colors=False)
    assert len(out) == 1


def test_export_duplicate_formats_written_once(tone_doc, tmp_path):
    ex = ExportSettings(formats=["svg", "SVG", ".svg"], sidecar=False)
    assert [p.name for p in export_document(tone_doc, tmp_path, "d", ex)] == ["d.svg"]


def test_engrave_then_export_hatch_dxf_round_trip(camera, tmp_path):
    s = _settings("hatch", width_mm=40.0)
    s.export.formats = ["dxf"]
    doc = engrave(camera, s)
    export_document(doc, tmp_path, "h", s.export)
    back = read_dxf(tmp_path / "h.dxf")
    assert len(back.non_empty_layers()) == 5
    for a, b in zip(doc.non_empty_layers(), back.non_empty_layers()):
        assert _drawn_mm(b) == pytest.approx(_drawn_mm(a), rel=0.01)
