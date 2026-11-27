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
from universalconvert.prep import Prepared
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
    img = Image.fromarray(skdata.astronaut())  # 512 x 512, default tone settings
    doc = engrave(img, EngraveSettings(mode="tone"))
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
    # The density check below compares drawn length with band area, so it needs
    # regions that hatch fully. Edge smoothing leaves thin ribbons between flat
    # patches in the middle bands, and hatch drops lines shorter than
    # min_segment_mm, so use the plain blur here (the default is covered by
    # test_hatch_under_default_smoothing_still_hatches_most_of_each_band).
    s.hatch.smoothing = "blur"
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
    for name in ("levels", "thresholds", "stacking", "smoothing", "smooth_mm", "min_feature_mm", "resolution",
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


def test_hatch_under_default_smoothing_still_hatches_most_of_each_band(camera):
    s = _settings("hatch")
    s.hatch.crosshatch_levels = 0
    # Hatching defaults to plain blur: edge-keeping smoothing leaves thin ribbons
    # between flat patches that are too narrow to hold a line.
    assert (s.hatch.smoothing, s.hatch.thresholds) == ("blur", "natural")
    doc = engrave(camera, s)
    t = _settings("tone")
    for name in ("levels", "thresholds", "stacking", "smoothing", "smooth_mm", "min_feature_mm", "resolution",
                 "min_area_mm2", "simplify_mm"):
        setattr(t.tone, name, getattr(s.hatch, name))
    tone_doc = engrave(camera, t)
    for hl, tl in zip(doc.layers, tone_doc.layers):
        expected = _fill_area_mm2(tl, tone_doc) / hl.meta["spacing_mm"]
        # never more than the area allows; the thin ribbons between flat patches
        # (narrower than min_segment_mm) get no line, so the middle bands fall short
        assert 0.6 * expected <= _drawn_mm(hl) <= 1.05 * expected, hl.name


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


# ==========================================================================
# the new defaults and the new modes
# ==========================================================================
def _gray_ref(image: Image.Image, s: EngraveSettings, mode_settings) -> tuple[np.ndarray, "Prepared"]:
    from universalconvert.prep import prepare
    from universalconvert.tone import smooth_grey

    prep = prepare(image, s.prep, mode_settings.resolution)
    return smooth_grey(prep, mode_settings), prep


@pytest.mark.parametrize("photo", ["astronaut", "camera"])
@pytest.mark.parametrize("stacking", ["separate", "cumulative"])
def test_engrave_tone_with_default_settings_matches_direct_thresholding(request, photo, stacking):
    """The whole pipeline under the new defaults against thresholding the same
    processed picture directly (no contours involved)."""
    image = request.getfixturevalue(photo)
    s = _settings("tone", width_mm=60.0)
    s.tone.stacking = stacking
    assert (s.tone.smoothing, s.tone.thresholds, s.tone.min_feature_mm) == ("edge", "natural", 0.3)
    doc = engrave(image, s)
    sm, prep = _gray_ref(image, s, s.tone)
    th = doc.meta["thresholds"]
    from universalconvert.tone import compute_thresholds

    assert th == pytest.approx(compute_thresholds(prep.grey, s.tone))
    ppm = s.tone.resolution
    for layer in doc.layers:
        b = layer.meta["band"]
        lower = (sm >= th[b - 1]) if (b > 0 and stacking == "separate") else True
        ref = lower & (sm < th[b])
        cov = fill_coverage(layer, doc.width_mm, doc.height_mm, ppm) > 0.5
        assert ref.sum() > 500
        assert (cov & ref).sum() / (cov | ref).sum() >= 0.97, layer.name


def test_engrave_old_and_new_defaults_both_work_and_new_one_is_not_blurrier(camera):
    old = _settings("tone", width_mm=60.0)
    old.tone.smoothing, old.tone.thresholds, old.tone.min_feature_mm = "blur", "even", 0.0
    new = _settings("tone", width_mm=60.0)
    d_old, d_new = engrave(camera, old), engrave(camera, new)
    assert d_old.meta["thresholds"] == pytest.approx([k / 6 for k in range(1, 6)])
    assert d_new.meta["thresholds"] != pytest.approx(d_old.meta["thresholds"], abs=0.005)
    assert d_old.problems() == [] and d_new.problems() == []
    ppm = 8.0
    ref = np.asarray(camera.convert("L").resize(render_tone(d_new, ppm).shape[::-1], Image.Resampling.LANCZOS),
                     dtype=np.float64) / 255.0
    for d in (d_old, d_new):
        sim = render_tone(d, ppm)
        assert np.corrcoef(sim.ravel(), ref.ravel())[0, 1] > 0.9


def test_outline_keeps_hairlines_whatever_the_band_defaults_are():
    """Outline mode must not inherit the tone defaults (feature-width limit,
    edge smoothing): a 0.15 mm line is exactly the sort of thing it is for."""
    size = 480
    im = Image.new("L", (size, size), 255)
    ImageDraw.Draw(im).rectangle([100, 0, 101, size - 1], fill=0)  # 2 px wide at 12 px/mm = 0.17 mm
    s = EngraveSettings(mode="outline", prep=PrepSettings(width_mm=40.0, auto_levels=False))
    s.outline.threshold = 0.6
    doc = engrave(im.convert("RGB"), s)
    layer = doc.layers[0]
    assert len(layer.subpaths) == 1
    x0, y0, x1, y1 = layer.bbox()
    assert x0 == pytest.approx(100 / 12, abs=0.1) and x1 == pytest.approx(102 / 12, abs=0.1)
    assert y0 == 0.0 and y1 == pytest.approx(40.0)


# --------------------------------------------------------------------------
# regions mode
# --------------------------------------------------------------------------
def _quadrants(noise=0.02) -> Image.Image:
    rng = np.random.default_rng(5)
    g = np.empty((200, 200))
    g[:100, :100], g[:100, 100:], g[100:, :100], g[100:, 100:] = 0.1, 0.4, 0.7, 1.0
    g = np.clip(g + rng.normal(0, noise, g.shape), 0, 1)
    return Image.fromarray(np.rint(g * 255).astype(np.uint8)).convert("RGB")


def test_regions_mode_flattens_then_traces_tone_layers():
    s = _settings("regions", width_mm=40.0)
    s.regions.levels = 4
    s.regions.region_mm = 8.0
    s.regions.merge = 0.5
    doc = engrave(_quadrants(), s, title="q")
    assert doc.title == "q"
    assert doc.meta["mode"] == "regions" and doc.meta["levels"] == 4
    assert len(doc.layers) == 3 and doc.problems() == []
    for i, layer in enumerate(doc.layers, start=1):
        assert layer.mode == "fill" and layer.meta["kind"] == "tone"
        assert layer.name.startswith(f"Tone {i} of 3 - ")
    # three tones are engraved (the white quadrant is bare material), one quadrant each
    areas = sorted(_fill_area_mm2(l, doc) for l in doc.layers)
    assert areas == pytest.approx([400.0] * 3, rel=0.05)
    # and the engraving is flat: each quadrant renders as one tone
    sim = render_tone(doc, 4.0)
    for sl in (np.s_[5:75, 5:75], np.s_[5:75, 85:155], np.s_[85:155, 5:75]):
        assert sim[sl].std() < 0.005
    assert sim[85:155, 85:155].min() == 1.0


def test_regions_mode_uses_region_settings_and_resolution(monkeypatch, camera):
    seen = {}
    real = pipeline.filters.flatten_regions

    def spy(grey, region_px, merge=0.5):
        seen.update(shape=grey.shape, region_px=region_px, merge=merge)
        return real(grey, region_px, merge)

    monkeypatch.setattr(pipeline.filters, "flatten_regions", spy)
    s = _settings("regions", width_mm=40.0)
    s.regions.resolution = 5.0
    s.regions.region_mm = 3.0
    s.regions.merge = 0.25
    s.tone.resolution = 20.0  # must be ignored in regions mode
    doc = engrave(camera, s)
    assert seen["shape"] == (200, 200)
    assert seen["region_px"] == pytest.approx(15.0) and seen["merge"] == 0.25
    assert doc.meta["mode"] == "regions" and (doc.width_mm, doc.height_mm) == pytest.approx((40.0, 40.0))


def test_regions_make_simpler_shapes_than_plain_tones(camera):
    tone = _settings("tone", width_mm=60.0)
    reg = _settings("regions", width_mm=60.0)
    reg.regions.region_mm = 4.0
    d_tone, d_reg = engrave(camera, tone), engrave(camera, reg)
    assert d_reg.node_count < 0.7 * d_tone.node_count
    big = _settings("regions", width_mm=60.0)
    big.regions.region_mm = 12.0
    assert engrave(camera, big).node_count < d_reg.node_count
    ref = np.asarray(camera.convert("L").resize(render_tone(d_reg, 4.0).shape[::-1], Image.Resampling.LANCZOS),
                     dtype=np.float64) / 255.0
    assert np.corrcoef(render_tone(d_reg, 4.0).ravel(), ref.ravel())[0, 1] > 0.85


@pytest.mark.parametrize("stacking", ["separate", "cumulative"])
def test_regions_astronaut_traces_and_exports(astronaut, stacking, tmp_path):
    s = _settings("regions", width_mm=50.0)
    s.regions.stacking = stacking
    s.export.formats = ["svg", "dxf", "pdf"]
    s.export.preview_png = True
    doc = engrave(astronaut, s)
    assert doc.problems() == [] and len(doc.non_empty_layers()) >= 3
    files = export_document(doc, tmp_path, "astro", s.export, source_name="astro.png")
    assert {f.name for f in files} == {"astro.svg", "astro.dxf", "astro.pdf", "astro.layers.txt", "astro.preview.png"}
    back = read_svg(tmp_path / "astro.svg")
    assert len(back.non_empty_layers()) == len(doc.non_empty_layers())
    sheet = (tmp_path / "astro.layers.txt").read_text()
    assert sheet.count("Fill") == len(doc.non_empty_layers()) and "Line " not in sheet.split("Nodes")[1]


# --------------------------------------------------------------------------
# lines mode
# --------------------------------------------------------------------------
def _lines_settings(**lines) -> EngraveSettings:
    s = _settings("lines", width_mm=50.0)
    s.lines.engine = "classic"
    for k, v in lines.items():
        setattr(s.lines, k, v)
    return s


def test_lines_mode_calls_linedraw_with_the_aligned_colour_picture(monkeypatch, astronaut):
    from universalconvert.prep import prepare, prepare_rgb

    seen = {}
    real = pipeline._linedraw.trace_line_drawing

    def spy(prepared, settings, color=(0, 0, 0), shadow_color=(0, 0, 255), rgb=None):
        seen.update(prepared=prepared, settings=settings, color=color, shadow_color=shadow_color, rgb=rgb)
        return real(prepared, settings, color=color, shadow_color=shadow_color, rgb=rgb)

    monkeypatch.setattr(pipeline._linedraw, "trace_line_drawing", spy)
    s = _lines_settings(resolution=6.0, shadows=0.2)
    s.tone.resolution = 20.0  # ignored in lines mode
    doc = engrave(astronaut, s, title="astro")
    p = seen["prepared"]
    assert p.px_per_mm == 6.0 and p.grey.shape == (300, 300)
    assert seen["settings"] is s.lines
    want = prepare_rgb(astronaut, s.prep, 6.0)
    assert seen["rgb"].dtype == np.uint8 and np.array_equal(seen["rgb"], want)
    # aligned: the rgb picture is the grey picture's colour original (auto levels are off here)
    from universalconvert.prep import to_grey

    assert np.abs(to_grey(Image.fromarray(seen["rgb"])) - p.grey).max() < 0.01
    assert seen["color"] != seen["shadow_color"]
    assert doc.title == "astro" and doc.meta["mode"] == "lines"


def _line_layers(doc: Document) -> list[Layer]:
    """The stroke layers of a line drawing (there may be one or two)."""
    return [l for l in doc.layers if l.meta.get("kind") == "lines"]


def test_lines_mode_on_photographs_gives_strokes_inside_the_page(camera, astronaut):
    for image in (camera, astronaut):
        doc = engrave(image, _lines_settings())
        drawn = _line_layers(doc)
        assert drawn and all(l.mode == "line" for l in drawn)
        assert sum(len(l.subpaths) for l in drawn) > 20
        assert doc.problems() == []
        x0, y0, x1, y1 = doc.bbox()
        assert x0 >= 0 and y0 >= 0 and x1 <= 50.0 + 1e-9 and y1 <= 50.0 + 1e-9
        assert doc.meta["strokes"] == sum(len(l.subpaths) for l in drawn)


def test_lines_mode_never_gives_two_layers_one_colour(camera):
    doc = engrave(camera, _lines_settings(shadows=0.25))
    assert any(l.meta.get("kind") == "shadows" for l in doc.layers) and _line_layers(doc)
    colours = [l.color for l in doc.layers]
    assert len(set(colours)) == len(colours) == len(doc.layers)
    assert doc.problems() == []  # Document.problems demands one colour per layer


def test_distinct_colors_repairs_a_repeated_colour():
    from universalconvert.model import Layer

    line = Subpath(np.array([[0.0, 0.0], [1.0, 1.0]]), closed=False)
    doc = Document(10, 10, [Layer("a", (0, 0, 0), "line", [line]), Layer("b", (0, 0, 0), "line", [line]),
                            Layer("c", (0, 0, 0), "line", [line])])
    pipeline._distinct_colors(doc)
    colours = [l.color for l in doc.layers]
    assert colours[0] == (0, 0, 0) and len(set(colours)) == 3
    ok = Document(10, 10, [Layer("a", (0, 0, 255), "line", [line]), Layer("b", (0, 0, 0), "line", [line])])
    pipeline._distinct_colors(ok)
    assert [l.color for l in ok.layers] == [(0, 0, 255), (0, 0, 0)]


def test_lines_mode_exports_and_the_sheet_lists_line_layers(camera, tmp_path):
    s = _lines_settings(shadows=0.2)
    s.export.formats = ["svg", "dxf", "pdf"]
    s.export.preview_png = True
    s.export.split_layers = True
    doc = engrave(camera, s)
    files = export_document(doc, tmp_path, "cam", s.export, source_name="cam.png")
    names = {f.name for f in files}
    assert {"cam.svg", "cam.dxf", "cam.pdf", "cam.layers.txt", "cam.preview.png", "cam.layer01.svg"} <= names
    sheet = layer_sheet(doc, "cam.png")
    rows = [ln for ln in sheet.splitlines() if ln[:2].isdigit()]
    assert len(rows) == len(doc.non_empty_layers()) >= 2
    for layer, row in zip(doc.non_empty_layers(), rows):
        assert layer.name in row and row.split()[-1] == str(layer.node_count)
        assert (" Fill " in row) == (layer.mode == "fill")
        assert (" Line " in row) == (layer.mode == "line")
    shadow_row = next(r for r in rows if "Shadows" in r)
    assert "90%" in shadow_row
    assert read_svg(tmp_path / "cam.svg").width_mm == pytest.approx(50.0, abs=0.01)
    # the preview draws the lines dark on white
    prev = np.asarray(Image.open(tmp_path / "cam.preview.png").convert("L"), dtype=np.float64) / 255
    assert prev.max() == 1.0 and prev.min() < 0.2 and prev.mean() > 0.6


def test_lines_mode_flat_picture_is_an_empty_document_not_an_error(tmp_path):
    flat = Image.new("RGB", (80, 80), (120, 120, 120))
    s = _lines_settings()
    doc = engrave(flat, s)
    assert doc.non_empty_layers() == []
    files = export_document(doc, tmp_path, "flat", s.export)
    assert any(f.suffix == ".svg" for f in files)
    assert "Layers: 0" in layer_sheet(doc)


def test_lines_mode_resolution_and_size_limit(astronaut):
    s = _lines_settings(resolution=50.0)
    s.prep.width_mm = 5000.0
    with pytest.raises(SettingsError, match="too large"):
        engrave(astronaut, s)


# --------------------------------------------------------------------------
# lines around the grey regions
# --------------------------------------------------------------------------
def _outlined(mode: str, **band) -> EngraveSettings:
    s = _settings(mode, width_mm=40.0)
    part = getattr(s, mode)
    part.levels = 4
    part.resolution = 6.0
    part.outline = True
    for key, value in band.items():
        setattr(part, key, value)
    return s


@pytest.mark.parametrize("mode", ["tone", "hatch", "regions"])
def test_outline_option_adds_one_last_line_layer_in_every_band_mode(camera, mode):
    off = engrave(camera, _outlined_off(mode))
    on = engrave(camera, _outlined(mode))
    assert len(on.layers) == len(off.layers) + 1
    assert [l.name for l in on.layers[:-1]] == [l.name for l in off.layers]
    last = on.layers[-1]
    assert last.name == "Outlines" and last.mode == "line" and last.subpaths
    assert last.meta == {"kind": "outline"}
    assert on.meta["outline"] is True and "outline" not in off.meta
    assert on.meta["mode"] == mode
    assert len({l.color for l in on.layers}) == len(on.layers)
    assert on.problems() == []


def _outlined_off(mode: str) -> EngraveSettings:
    s = _settings(mode, width_mm=40.0)
    part = getattr(s, mode)
    part.levels = 4
    part.resolution = 6.0
    return s


def test_hatch_outline_is_built_from_the_same_boundaries_as_the_fills(camera):
    tone = engrave(camera, _outlined("tone", curves=False, smoothing="blur", smooth_mm=0.5,
                                     min_area_mm2=0.5, min_feature_mm=0.0))
    hatch = engrave(camera, _outlined("hatch", smoothing="blur", smooth_mm=0.5,
                                      min_area_mm2=0.5, min_feature_mm=0.0))
    assert _drawn_mm(hatch.layers[-1]) == pytest.approx(_drawn_mm(tone.layers[-1]), rel=1e-6)


def test_outline_layer_is_listed_exported_and_rendered_dark(camera, tmp_path):
    doc = engrave(camera, _outlined("tone"))
    last = doc.layers[-1]
    sheet = layer_sheet(doc)
    row = next(line for line in sheet.splitlines() if "Outlines" in line)
    assert " Line " in row and hex_color(last.color) in row
    settings = ExportSettings(formats=["svg", "dxf", "pdf"], split_layers=True, preview_png=True)
    files = export_document(doc, tmp_path, "o", settings)
    names = {p.name for p in files}
    number = len(doc.non_empty_layers())
    assert f"o.layer{number:02d}.svg" in names
    single = read_svg(tmp_path / f"o.layer{number:02d}.svg")
    assert [l.mode for l in single.non_empty_layers()] == ["line"]
    whole = read_svg(tmp_path / "o.svg")
    assert any(l.color == last.color and l.mode == "line" for l in whole.layers)
    assert read_dxf(tmp_path / "o.dxf").non_empty_layers()
    # and in the simulation the line is dark where the fills are lighter
    plain = engrave(camera, _outlined_off("tone"))
    a = render_tone(doc, 10.0, stroke_mm=0.15)
    b = render_tone(plain, 10.0, stroke_mm=0.15)
    assert (a < 0.05).sum() > (b < 0.05).sum()
    assert float(a.mean()) < float(b.mean())


def test_outline_option_through_engrave_with_curves_off_gives_polylines(camera):
    s = _outlined("tone", curves=False)
    doc = engrave(camera, s)
    assert not any(sub.curved for sub in doc.layers[-1].subpaths)


# --------------------------------------------------------------------------
# clean lines mode (the default style)
# --------------------------------------------------------------------------
CLEAN_MODELS = Path(r"L:\_scratch\greylayers\models\all")


@pytest.fixture
def models(monkeypatch):
    """The subject-finder and edge-finder models, or skip."""
    from universalconvert import neural, subject

    missing = [n for n in (neural.MODEL_FILE, subject.MODEL_FILE) if not (CLEAN_MODELS / n).is_file()]
    if missing:
        pytest.skip(f"model file(s) {', '.join(missing)} not found in {CLEAN_MODELS}")
    monkeypatch.setenv(neural.MODELS_ENV, str(CLEAN_MODELS))
    neural._clear_cache()
    subject._reset()
    yield
    neural._clear_cache()
    subject._reset()


def _clean_settings(width_mm: float = 50.0, **clean) -> EngraveSettings:
    s = EngraveSettings(prep=PrepSettings(width_mm=width_mm))
    for k, v in clean.items():
        setattr(s.clean, k, v)
    return s


def test_clean_is_the_default_mode_and_engrave_follows_it(models, astronaut):
    from universalconvert.palette import layer_colors

    s = _clean_settings()
    assert s.mode == "clean" and EngraveSettings().mode == "clean"
    doc = engrave(astronaut, s, title="astro")
    assert doc.title == "astro" and doc.meta["mode"] == "clean" and doc.meta["subject"] == "found"
    assert [l.name for l in doc.layers] == ["Main lines", "Features", "Outline"]
    assert all(l.mode == "line" for l in doc.layers)
    assert [l.color for l in doc.layers] == layer_colors(3)
    assert doc.layers[-1].color == (0, 0, 0)  # the outline is the darkest layer
    assert len({l.color for l in doc.layers}) == 3 and doc.problems() == []
    x0, y0, x1, y1 = doc.bbox()
    assert x0 >= 0 and y0 >= 0 and x1 <= 50.0 + 1e-9 and y1 <= 50.0 + 1e-9


def test_clean_mode_prepares_at_its_own_resolution_and_hands_over_the_aligned_picture(monkeypatch, astronaut):
    from universalconvert.palette import layer_colors
    from universalconvert.prep import prepare_rgb, to_grey

    seen = {}
    real = pipeline._clean.trace_clean

    def spy(prepared, settings, rgb, colors=()):
        seen.update(prepared=prepared, settings=settings, rgb=rgb, colors=list(colors))
        return real(prepared, settings, rgb, colors)

    monkeypatch.setattr(pipeline._clean, "trace_clean", spy)
    s = _clean_settings(resolution=6.0, subject_only=False)
    s.prep.auto_levels = False  # so the grey and colour pictures can be compared directly
    s.tone.resolution = 20.0   # ignored in clean mode
    s.lines.resolution = 15.0  # so is this
    engrave(astronaut, s)
    p = seen["prepared"]
    assert p.px_per_mm == 6.0 and p.grey.shape == (300, 300)
    assert seen["settings"] is s.clean
    assert np.array_equal(seen["rgb"], prepare_rgb(astronaut, s.prep, 6.0))
    assert np.abs(to_grey(Image.fromarray(seen["rgb"])) - p.grey).max() < 0.02
    assert seen["colors"] == layer_colors(3) and len(set(seen["colors"])) == 3


def test_clean_mode_without_any_model_still_traces_and_says_so(monkeypatch, tmp_path, astronaut):
    from universalconvert import neural, subject

    monkeypatch.setenv(neural.MODELS_ENV, str(tmp_path))
    if subject.model_path() is not None:
        pytest.skip("a subject model is installed in the package's own models folder")
    subject._reset()
    doc = engrave(astronaut, _clean_settings())
    assert doc.meta["subject"] == "whole page" and subject.MODEL_FILE in doc.meta["subject_note"]
    assert "Outline" not in [l.name for l in doc.layers] and doc.problems() == []
    assert doc.meta["engine"] == "classic"


def test_clean_mode_resolution_and_size_limit(astronaut):
    s = _clean_settings(resolution=50.0)
    s.prep.width_mm = 5000.0
    with pytest.raises(SettingsError, match="too large"):
        engrave(astronaut, s)


def test_clean_settings_are_validated(astronaut):
    with pytest.raises(SettingsError, match="detail"):
        engrave(astronaut, _clean_settings(detail=1.5))


def _clean_doc() -> Document:
    """A clean-lines document with all three layers, one of them filled, built by hand."""
    def ring(cx, cy, r):
        t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        return Subpath(np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)]), closed=True)

    lines = Layer("Main lines", (0, 160, 255), "line", [Subpath(np.array([[5.0, 5.0], [30.0, 6.0]]))],
                  {"kind": "clean", "part": "lines"})
    feats = Layer("Features", (0, 224, 0), "fill", [ring(15, 15, 3)],
                  {"kind": "clean", "part": "features", "tone": 0.08})
    outline = Layer("Outline", (0, 0, 0), "line", [ring(20, 25, 12)], {"kind": "clean", "part": "outline"})
    return Document(40.0, 40.0, [lines, feats, outline], meta={"mode": "clean"})


def test_layer_sheet_lists_clean_layers_with_line_and_fill_and_darkness_only_for_fills():
    sheet = layer_sheet(_clean_doc(), "boat.jpg")
    rows = {name: next(ln for ln in sheet.splitlines() if ln[:2].isdigit() and name in ln)
            for name in ("Main lines", "Features", "Outline")}
    assert " Line " in rows["Main lines"] and " Line " in rows["Outline"] and " Fill " in rows["Features"]
    assert "92%" in rows["Features"]
    assert "%" not in rows["Main lines"] and "%" not in rows["Outline"], "line layers have no darkness figure"
    assert "#00a0ff" in rows["Main lines"] and " 14 " in rows["Main lines"] + " "
    assert "#000000" in rows["Outline"] and " 00 " in rows["Outline"] + " "
    assert "Layers: 3" in sheet


def test_export_of_a_clean_document_in_every_format(tmp_path):
    doc = _clean_doc()
    settings = ExportSettings(formats=["svg", "dxf", "pdf"], split_layers=True, preview_png=True)
    files = export_document(doc, tmp_path, "boat", settings, source_name="boat.jpg")
    names = {p.name for p in files}
    assert {"boat.svg", "boat.dxf", "boat.pdf", "boat.layers.txt", "boat.preview.png"} <= names
    assert {f"boat.layer{n:02d}.svg" for n in (1, 2, 3)} <= names
    svg = read_svg(tmp_path / "boat.svg")
    assert {l.color: l.mode for l in svg.non_empty_layers()} == {
        (0, 160, 255): "line", (0, 224, 0): "fill", (0, 0, 0): "line"}
    assert len(read_dxf(tmp_path / "boat.dxf").non_empty_layers()) == 3
    # the simulation: the filled feature burns almost black, the outline black, the rest is bare
    sim = render_tone(doc, 10.0, stroke_mm=0.3)
    assert sim[150, 150] < 0.15           # inside the filled feature at (15, 15) mm
    assert sim[130, 200] < 0.1            # on the outline, 12 mm above its centre (20, 25)
    assert sim[395, 395] == pytest.approx(1.0)  # bare corner


def test_clean_features_can_be_filled_through_engrave(models, astronaut):
    doc = engrave(astronaut, _clean_settings(fill_features=True))
    feats = next(l for l in doc.layers if l.name == "Features")
    assert feats.mode == "fill" and feats.meta["tone"] == 0.08 and feats.subpaths
    assert all(sub.closed for sub in feats.subpaths) and doc.problems() == []


def test_engrave_then_export_clean_round_trip(models, astronaut, tmp_path):
    doc = engrave(astronaut, _clean_settings())
    export_document(doc, tmp_path, "astro", ExportSettings(formats=["svg", "dxf"]), source_name="astro.png")
    svg = read_svg(tmp_path / "astro.svg")
    assert len(svg.non_empty_layers()) == len(doc.non_empty_layers())
    assert {l.color for l in svg.non_empty_layers()} == {l.color for l in doc.non_empty_layers()}
    assert svg.width_mm == pytest.approx(50.0, abs=0.01)
    sheet = (tmp_path / "astro.layers.txt").read_text(encoding="utf-8")
    assert "Outline" in sheet and "Tone " not in sheet
