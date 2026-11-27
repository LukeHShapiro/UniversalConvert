"""The conversion router: every valid (kind, target) pair is run on a real
fixture and the output is opened with an independent reader."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import ezdxf
import pypdfium2 as pdfium
import pytest
import skimage.data as skdata
from PIL import Image

from universalconvert import raster_io
from universalconvert.convert import (
    TARGETS,
    ConvertError,
    ConvertOptions,
    convert_file,
    find_inputs,
    input_kind,
    merge_to_pdf,
    targets_for,
    targets_for_kind,
)
from universalconvert.importers.dxf_in import read_dxf
from universalconvert.importers.svg_in import read_svg
from universalconvert.settings import EngraveSettings, PrepSettings

IMG_W, IMG_H = 160, 120
DPI = 100.0  # fixture PDF pages are IMG_W x IMG_H px at this dpi
RASTER = ("png", "jpeg", "webp", "bmp", "tiff", "gif", "avif", "ico")
EXT = {"png": ".png", "jpeg": ".jpg", "webp": ".webp", "bmp": ".bmp", "tiff": ".tif", "gif": ".gif",
       "avif": ".avif", "ico": ".ico", "pdf": ".pdf", "svg": ".svg", "dxf": ".dxf"}


# --------------------------------------------------------------------------
# fixtures: one small file of each input kind
# --------------------------------------------------------------------------
def _astro() -> Image.Image:
    return Image.fromarray(skdata.astronaut()).resize((IMG_W, IMG_H), Image.Resampling.LANCZOS)


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("sources")
    base = _astro()
    out: dict[str, Path] = {}
    out["jpg"] = d / "astro.jpg"
    base.save(out["jpg"], quality=92)
    out["png"] = d / "astro.png"
    base.save(out["png"])
    frames = [base.rotate(a) for a in (0, 30, 60)]
    out["gif"] = d / "anim.gif"
    frames[0].save(out["gif"], save_all=True, append_images=frames[1:], duration=100, loop=0)
    out["pdf"] = d / "two.pdf"
    raster_io.images_to_pdf([base, base.rotate(90, expand=True)], out["pdf"], dpi=DPI)
    out["svg"] = d / "logo.svg"
    out["svg"].write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="50mm" height="30mm" viewBox="0 0 50 30">'
        '<rect x="5" y="5" width="40" height="20" fill="#ff0000" stroke="none"/>'
        '<circle cx="25" cy="15" r="6" fill="#0000ff"/></svg>',
        encoding="utf-8",
    )
    out["dxf"] = d / "plate.dxf"
    doc = ezdxf.new("R2010")
    doc.units = 4
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (40, 0), (40, 20), (0, 20)], close=True)
    msp.add_circle((20, 10), 5)
    doc.saveas(out["dxf"])
    return out


def _check_output(path: Path, target: str, expected_px: tuple[int, int] | None, expected_mm: tuple[float, float] | None):
    assert path.exists() and path.stat().st_size > 0
    assert path.suffix == EXT[target]
    if target in RASTER:
        with Image.open(path) as im:
            im.load()
            if target == "ico":
                assert max(im.size) <= 256
            elif expected_px is not None:
                assert im.size == expected_px
    elif target == "pdf":
        pdf = pdfium.PdfDocument(str(path))
        try:
            w, h = (v * 25.4 / 72.0 for v in pdf[0].get_size())
        finally:
            pdf.close()
        assert (w, h) == pytest.approx(expected_mm, abs=0.1)
    elif target == "svg":
        doc = read_svg(path)
        assert (doc.width_mm, doc.height_mm) == pytest.approx(expected_mm, abs=0.05)
        assert doc.non_empty_layers()
    elif target == "dxf":
        doc = read_dxf(path)
        assert (doc.width_mm, doc.height_mm) == pytest.approx(expected_mm, abs=0.7)
        assert doc.non_empty_layers()


def _expected(source: str, target: str):
    """(pixels, mm) a correct conversion must have, from the fixtures' known sizes."""
    if source in ("jpg", "png"):
        px = (IMG_W, IMG_H)
        mm = (40.0, 30.0) if target in ("svg", "dxf") else (IMG_W * 25.4 / 300, IMG_H * 25.4 / 300)
    elif source == "gif":
        px = (IMG_W, IMG_H)
        mm = (40.0, 30.0)
    elif source == "pdf":  # page 1 is the unrotated picture, 160 x 120 px at 100 dpi
        px = (IMG_W, IMG_H)
        mm = (IMG_W * 25.4 / DPI, IMG_H * 25.4 / DPI)
    elif source == "svg":  # 50 x 30 mm drawn at 254 dpi = 10 px/mm
        px = (500, 300)
        mm = (50.0, 30.0)
    else:  # dxf, 40 x 20 mm
        px = (400, 200)
        mm = (40.0, 20.0)
    return px, mm


def _pairs():
    out = []
    for source in ("jpg", "png", "gif", "pdf", "svg", "dxf"):
        kind = {"jpg": "image", "png": "image", "gif": "image"}.get(source, source)
        own = {"jpg": "jpeg"}.get(source, source)
        for target in targets_for_kind(kind, own):
            out.append((source, target))
    return out


# --------------------------------------------------------------------------
# every valid pair
# --------------------------------------------------------------------------
def test_pair_table_has_every_documented_pair():
    pairs = _pairs()
    # image: 11 targets (10 for jpg/png, own format removed), gif 10, pdf 10, svg 10, dxf 10
    assert len(pairs) == 10 + 10 + 10 + 10 + 10 + 10
    kinds = {
        "image": set(TARGETS),
        "pdf": set(RASTER) | {"svg", "dxf"},
        "svg": set(RASTER) | {"pdf", "dxf"},
        "dxf": set(RASTER) | {"svg", "pdf"},
    }
    for kind, allowed in kinds.items():
        assert set(targets_for_kind(kind)) == allowed
    assert targets_for_kind("image", "png") == [t for t in TARGETS if t != "png"]
    assert targets_for_kind(None) == [] and targets_for_kind("exe") == []


@pytest.mark.parametrize("source,target", _pairs())
def test_every_valid_pair_converts(fixtures, tmp_path, source, target):
    opts = ConvertOptions(dpi=DPI if source == "pdf" else (254.0 if source in ("svg", "dxf") else 300.0))
    width = 40.0 if source in ("jpg", "png", "gif") else None
    opts.engrave = EngraveSettings(prep=PrepSettings(auto_levels=False, width_mm=width))
    opts.engrave.tone.resolution = 4  # quick
    result = convert_file(fixtures[source], target, tmp_path, opts)
    assert result.target == target and not result.skipped
    assert len(result.outputs) == 1
    px, mm = _expected(source, target)
    if source == "svg" and target == "dxf":
        mm = (40.0, 20.0)  # DXF has no page: the page is the drawing's bounding box (the 40 x 20 rect)
    if source in ("jpg", "png", "gif") and target == "pdf":
        mm = (IMG_W * 25.4 / opts.dpi, IMG_H * 25.4 / opts.dpi)
    if source in ("jpg", "png", "gif") and target == "dxf":
        # A traced picture: DXF has no page, so the size read back is the
        # drawing's own extent, and the default trace draws only the main
        # subject. It must fit the 40 x 30 mm page and fill a good part of it.
        doc = read_dxf(result.outputs[0])
        assert doc.non_empty_layers()
        assert 20.0 <= doc.width_mm <= 40.7 and 15.0 <= doc.height_mm <= 30.7
    else:
        _check_output(result.outputs[0], target, px, mm)
    assert result.outputs[0].parent == tmp_path
    assert result.outputs[0].stem == Path(fixtures[source]).stem


def test_traced_picture_to_dxf_is_at_page_scale(fixtures, tmp_path):
    """Tone layers cover the whole picture, so their DXF extent is the page:
    this pins the millimetre scale of a traced picture exactly."""
    opts = ConvertOptions(dpi=300.0)
    opts.engrave = EngraveSettings(mode="tone", prep=PrepSettings(auto_levels=False, width_mm=40.0))
    opts.engrave.tone.resolution = 4
    out = convert_file(fixtures["png"], "dxf", tmp_path, opts).outputs[0]
    _check_output(out, "dxf", None, (40.0, 30.0))


def test_pixel_content_survives_png_to_jpeg(fixtures, tmp_path):
    out = convert_file(fixtures["png"], "jpeg", tmp_path).outputs[0]
    a = Image.open(fixtures["png"]).convert("RGB")
    b = Image.open(out).convert("RGB")
    import numpy as np

    assert np.abs(np.asarray(a, dtype=int) - np.asarray(b, dtype=int)).mean() < 4


def test_svg_to_dxf_keeps_geometry_vector_and_in_mm(fixtures, tmp_path):
    out = convert_file(fixtures["svg"], "dxf", tmp_path).outputs[0]
    doc = read_dxf(out)
    assert len(doc.non_empty_layers()) == 2
    areas = sorted(abs(s.signed_area()) for l in doc.layers for s in l.subpaths)
    import math

    assert areas[0] == pytest.approx(math.pi * 36, rel=0.01)  # the circle, r = 6 mm
    assert areas[1] == pytest.approx(40 * 20, rel=0.001)


def test_dxf_to_svg_to_pdf_chain_agrees(fixtures, tmp_path):
    svg = convert_file(fixtures["dxf"], "svg", tmp_path).outputs[0]
    pdf = convert_file(svg, "pdf", tmp_path).outputs[0]
    _check_output(pdf, "pdf", None, (40.0, 20.0))


def test_dxf_raster_shows_the_drawing_in_its_colours(fixtures, tmp_path):
    out = convert_file(fixtures["dxf"], "png", tmp_path, ConvertOptions(dpi=127.0)).outputs[0]
    im = Image.open(out).convert("RGB")
    assert im.size == (200, 100)
    # white page with dark linework: some pixels non-white, corners white
    assert im.getpixel((100, 50)) == (255, 255, 255)  # inside the rectangle, away from the circle's rim
    assert im.getbbox() is not None and Image.eval(im.convert("L"), lambda v: 255 - v).getbbox() is not None  # linework drawn


def test_engrave_settings_flow_through_for_image_to_svg(fixtures, tmp_path):
    opts = ConvertOptions()
    opts.engrave = EngraveSettings(mode="hatch", prep=PrepSettings(width_mm=40.0))
    opts.engrave.hatch.resolution = 4
    out = convert_file(fixtures["png"], "svg", tmp_path, opts).outputs[0]
    doc = read_svg(out)
    assert doc.width_mm == pytest.approx(40.0, abs=0.01)
    assert all(l.mode == "line" for l in doc.non_empty_layers())
    assert len(doc.non_empty_layers()) == 5
    assert not (tmp_path / "astro.layers.txt").exists()  # plain conversion writes only the file


# --------------------------------------------------------------------------
# naming of multi-page / multi-frame sources
# --------------------------------------------------------------------------
def test_multiframe_all_frames_numbered(fixtures, tmp_path):
    r = convert_file(fixtures["gif"], "png", tmp_path, ConvertOptions(frames="all"))
    assert [p.name for p in r.outputs] == ["anim-001.png", "anim-002.png", "anim-003.png"]
    ims = [Image.open(p).convert("RGB").tobytes() for p in r.outputs]
    assert len(set(ims)) == 3  # genuinely different frames


def test_multiframe_first_only_has_plain_name(fixtures, tmp_path):
    r = convert_file(fixtures["gif"], "png", tmp_path)
    assert [p.name for p in r.outputs] == ["anim.png"]


def test_single_frame_all_frames_has_plain_name(fixtures, tmp_path):
    r = convert_file(fixtures["png"], "bmp", tmp_path, ConvertOptions(frames="all"))
    assert [p.name for p in r.outputs] == ["astro.bmp"]


def test_pdf_pages_numbered_and_sized_by_page(fixtures, tmp_path):
    r = convert_file(fixtures["pdf"], "png", tmp_path, ConvertOptions(frames="all", dpi=DPI))
    assert [p.name for p in r.outputs] == ["two-001.png", "two-002.png"]
    assert Image.open(r.outputs[0]).size == (160, 120)
    assert Image.open(r.outputs[1]).size == (120, 160)  # page 2 was rotated


def test_pdf_all_pages_to_svg(fixtures, tmp_path):
    opts = ConvertOptions(frames="all", dpi=DPI)
    opts.engrave.tone.resolution = 4
    r = convert_file(fixtures["pdf"], "svg", tmp_path, opts)
    assert [p.name for p in r.outputs] == ["two-001.svg", "two-002.svg"]
    d1, d2 = read_svg(r.outputs[0]), read_svg(r.outputs[1])
    assert d1.width_mm == pytest.approx(160 * 25.4 / DPI, abs=0.01)
    assert d2.width_mm == pytest.approx(120 * 25.4 / DPI, abs=0.01)
    assert d2.height_mm == pytest.approx(160 * 25.4 / DPI, abs=0.01)


def test_gif_all_frames_to_one_pdf(fixtures, tmp_path):
    r = convert_file(fixtures["gif"], "pdf", tmp_path, ConvertOptions(frames="all", dpi=200.0))
    assert [p.name for p in r.outputs] == ["anim.pdf"]
    pdf = pdfium.PdfDocument(str(r.outputs[0]))
    try:
        assert len(pdf) == 3
    finally:
        pdf.close()
    r2 = convert_file(fixtures["gif"], "pdf", tmp_path / "one", ConvertOptions(dpi=200.0))
    pdf = pdfium.PdfDocument(str(r2.outputs[0]))
    try:
        assert len(pdf) == 1
    finally:
        pdf.close()


def test_merge_to_pdf_orders_pages(fixtures, tmp_path):
    out = tmp_path / "merged.pdf"
    r = merge_to_pdf([fixtures["jpg"], fixtures["gif"], fixtures["png"]], out, ConvertOptions(dpi=100.0))
    assert r.outputs == [out]
    pdf = pdfium.PdfDocument(str(out))
    try:
        assert len(pdf) == 1 + 3 + 1
        assert pdf[0].get_size() == pytest.approx((160 * 72 / 100, 120 * 72 / 100), abs=0.5)
    finally:
        pdf.close()


def test_merge_to_pdf_errors(fixtures, tmp_path):
    with pytest.raises(ConvertError, match="no pictures"):
        merge_to_pdf([], tmp_path / "x.pdf")
    with pytest.raises(ConvertError, match="does not exist"):
        merge_to_pdf([tmp_path / "nope.png"], tmp_path / "x.pdf")
    with pytest.raises(ConvertError, match="not a picture"):
        merge_to_pdf([fixtures["svg"]], tmp_path / "x.pdf")
    assert not (tmp_path / "x.pdf").exists()


# --------------------------------------------------------------------------
# overwrite policies
# --------------------------------------------------------------------------
def test_overwrite_rename_then_skip_then_overwrite(fixtures, tmp_path):
    first = convert_file(fixtures["png"], "bmp", tmp_path)
    assert first.outputs[0].name == "astro.bmp"
    second = convert_file(fixtures["png"], "bmp", tmp_path)
    assert second.outputs[0].name == "astro (2).bmp"
    skip = convert_file(fixtures["png"], "bmp", tmp_path, ConvertOptions(overwrite="skip"))
    assert skip.skipped and skip.outputs == []
    (tmp_path / "astro.bmp").write_bytes(b"old")
    over = convert_file(fixtures["png"], "bmp", tmp_path, ConvertOptions(overwrite="overwrite"))
    assert over.outputs == [tmp_path / "astro.bmp"] and not over.skipped
    assert (tmp_path / "astro.bmp").read_bytes()[:2] == b"BM"
    assert not (tmp_path / "astro (3).bmp").exists()


@pytest.mark.parametrize("target", ["svg", "pdf", "dxf"])
def test_overwrite_policies_for_vector_and_pdf_outputs(fixtures, tmp_path, target):
    source = fixtures["svg"] if target != "svg" else fixtures["dxf"]
    a = convert_file(source, target, tmp_path)
    b = convert_file(source, target, tmp_path)
    assert b.outputs[0].name == f"{source.stem} (2){EXT[target]}"
    s = convert_file(source, target, tmp_path, ConvertOptions(overwrite="skip"))
    assert s.skipped and s.outputs == []
    o = convert_file(source, target, tmp_path, ConvertOptions(overwrite="overwrite"))
    assert o.outputs == a.outputs


def test_image_to_pdf_overwrite_skip(fixtures, tmp_path):
    convert_file(fixtures["png"], "pdf", tmp_path)
    r = convert_file(fixtures["png"], "pdf", tmp_path, ConvertOptions(overwrite="skip"))
    assert r.skipped


def test_out_dir_created_and_default_is_beside_source(fixtures, tmp_path):
    deep = tmp_path / "a" / "b"
    r = convert_file(fixtures["png"], "bmp", deep)
    assert r.outputs[0].parent == deep
    work = tmp_path / "work"
    work.mkdir()
    src = work / "p.png"
    src.write_bytes(fixtures["png"].read_bytes())
    r = convert_file(src, "bmp")
    assert r.outputs[0].parent == work


# --------------------------------------------------------------------------
# resizing and greyscale
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kw,expected",
    [
        (dict(scale=0.5), (80, 60)),
        (dict(scale=2.0), (320, 240)),
        (dict(max_width_px=80), (80, 60)),
        (dict(max_height_px=30), (40, 30)),
        (dict(max_width_px=100, max_height_px=30), (40, 30)),
        (dict(max_width_px=1000), (160, 120)),          # never enlarges
        (dict(scale=2.0, max_width_px=160), (160, 120)),  # scale first, then shrink to fit
        (dict(scale=0.5, max_width_px=1000), (80, 60)),
    ],
)
def test_resize_rules(fixtures, tmp_path, kw, expected):
    r = convert_file(fixtures["jpg"], "png", tmp_path, ConvertOptions(**kw))
    assert Image.open(r.outputs[0]).size == expected


def test_resize_applies_to_pdf_output_from_picture(fixtures, tmp_path):
    r = convert_file(fixtures["png"], "pdf", tmp_path, ConvertOptions(scale=0.5, dpi=100.0))
    pdf = pdfium.PdfDocument(str(r.outputs[0]))
    try:
        assert pdf[0].get_size() == pytest.approx((80 * 72 / 100, 60 * 72 / 100), abs=0.5)
    finally:
        pdf.close()


def test_grey_output_is_greyscale(fixtures, tmp_path):
    r = convert_file(fixtures["jpg"], "png", tmp_path, ConvertOptions(grey=True))
    with Image.open(r.outputs[0]) as im:
        assert im.mode in ("L", "LA")
    r = convert_file(fixtures["jpg"], "bmp", tmp_path, ConvertOptions(grey=False))
    with Image.open(r.outputs[0]) as im:
        assert im.convert("RGB").getbbox() is not None
        arr = im.convert("RGB")
        import numpy as np

        a = np.asarray(arr, dtype=int)
        assert (a[..., 0] != a[..., 1]).any()  # colour is kept without --grey


def test_dpi_is_stored_in_raster_output(fixtures, tmp_path):
    r = convert_file(fixtures["jpg"], "png", tmp_path, ConvertOptions(dpi=150.0))
    with Image.open(r.outputs[0]) as im:
        assert im.info["dpi"] == pytest.approx((150.0, 150.0), abs=0.1)


def test_svg_dpi_sets_pixel_size(fixtures, tmp_path):
    r = convert_file(fixtures["svg"], "png", tmp_path, ConvertOptions(dpi=508.0))
    assert Image.open(r.outputs[0]).size == (1000, 600)


# --------------------------------------------------------------------------
# warnings
# --------------------------------------------------------------------------
def _dxf_with(tmp_path, name, *, units, text):
    doc = ezdxf.new("R2010")
    if units is not None:
        doc.units = units
    msp = doc.modelspace()
    msp.add_line((0, 0), (10, 0))
    msp.add_line((10, 0), (10, 5))
    for i in range(text):
        msp.add_text(f"t{i}", dxfattribs={"insert": (1, 1)})
    path = tmp_path / name
    doc.saveas(path)
    return path


def test_warning_for_skipped_text(tmp_path):
    src = _dxf_with(tmp_path, "t.dxf", units=4, text=3)
    r = convert_file(src, "svg", tmp_path / "o")
    assert any("3 TEXT objects were not converted" in w for w in r.warnings)
    src1 = _dxf_with(tmp_path, "t1.dxf", units=4, text=1)
    r1 = convert_file(src1, "svg", tmp_path / "o")
    assert any("1 TEXT object was not converted" in w for w in r1.warnings)
    assert r.outputs and r1.outputs  # still converted


def test_warning_for_assumed_dxf_units_and_the_assumption_matters(tmp_path):
    src = _dxf_with(tmp_path, "u.dxf", units=0, text=0)
    mm = convert_file(src, "svg", tmp_path / "mm")
    assert any("did not state its units" in w and "millimetres" in w for w in mm.warnings)
    inch = convert_file(src, "svg", tmp_path / "in", ConvertOptions(dxf_unit="in"))
    assert any("inches were assumed" in w for w in inch.warnings)
    w_mm = read_svg(mm.outputs[0]).width_mm
    w_in = read_svg(inch.outputs[0]).width_mm
    assert w_mm == pytest.approx(10.0, abs=0.01) and w_in == pytest.approx(254.0, abs=0.1)


def test_no_warning_when_units_are_stated(fixtures, tmp_path):
    assert convert_file(fixtures["dxf"], "svg", tmp_path).warnings == []


def test_dxf_in_inches_is_converted_to_mm(tmp_path):
    src = _dxf_with(tmp_path, "i.dxf", units=1, text=0)  # 10 inch line
    r = convert_file(src, "svg", tmp_path / "o")
    assert read_svg(r.outputs[0]).width_mm == pytest.approx(254.0, abs=0.1)
    assert r.warnings == []


# --------------------------------------------------------------------------
# errors
# --------------------------------------------------------------------------
def test_missing_file_folder_and_unsupported_type(tmp_path):
    with pytest.raises(ConvertError, match="does not exist"):
        convert_file(tmp_path / "gone.png", "jpeg")
    with pytest.raises(ConvertError, match="folder"):
        convert_file(tmp_path, "jpeg")
    odd = tmp_path / "notes.txt"
    odd.write_text("hello")
    with pytest.raises(ConvertError, match="not a supported file type"):
        convert_file(odd, "png")
    noext = tmp_path / "README"
    noext.write_text("x")
    with pytest.raises(ConvertError, match="no extension"):
        convert_file(noext, "png")


@pytest.mark.parametrize(
    "source,target,fragment",
    [
        ("png", "png", "already a PNG"),
        ("jpg", "jpeg", "already a JPEG"),
        ("svg", "svg", "already a SVG"),
        ("pdf", "pdf", "already a PDF"),
        ("dxf", "dxf", "already a DXF"),
        ("pdf", "docx", "not a known output format"),
        ("png", "", "not a known output format"),
        ("svg", "pdf", None),   # valid, the control
    ],
)
def test_invalid_pairs_say_why(fixtures, tmp_path, source, target, fragment):
    if fragment is None:
        assert convert_file(fixtures[source], target, tmp_path).outputs
        return
    with pytest.raises(ConvertError, match=fragment):
        convert_file(fixtures[source], target, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_jpg_and_tif_are_the_same_formats_as_jpeg_and_tiff(fixtures, tmp_path):
    assert "jpeg" not in targets_for("x.jpg") and "jpeg" not in targets_for("x.JPEG")
    assert "tiff" not in targets_for("x.tif") and "tiff" not in targets_for("x.tiff")
    r = convert_file(fixtures["png"], "jpg", tmp_path)  # alias accepted
    assert r.target == "jpeg" and r.outputs[0].suffix == ".jpg"
    r = convert_file(fixtures["png"], ".TIF", tmp_path)
    assert r.target == "tiff"


def test_vector_kinds_cannot_become_each_other_wrongly(fixtures, tmp_path):
    # svg -> svg and dxf -> dxf are refused, but the cross conversions work
    assert "svg" not in targets_for(fixtures["svg"]) and "dxf" in targets_for(fixtures["svg"])
    assert "dxf" not in targets_for(fixtures["dxf"]) and "svg" in targets_for(fixtures["dxf"])
    assert "pdf" not in targets_for(fixtures["pdf"])


def test_corrupt_files_give_plain_errors_not_tracebacks(tmp_path):
    bad_png = tmp_path / "bad.png"
    bad_png.write_bytes(b"this is not a png at all")
    with pytest.raises(ConvertError) as e:
        convert_file(bad_png, "jpeg", tmp_path / "o")
    assert "bad.png" in str(e.value) and "Traceback" not in str(e.value)
    bad_svg = tmp_path / "bad.svg"
    bad_svg.write_text("<svg><oops")
    with pytest.raises(ConvertError):
        convert_file(bad_svg, "dxf", tmp_path / "o")
    with pytest.raises(ConvertError):
        convert_file(bad_svg, "png", tmp_path / "o")
    bad_dxf = tmp_path / "bad.dxf"
    bad_dxf.write_text("not a dxf")
    with pytest.raises(ConvertError):
        convert_file(bad_dxf, "svg", tmp_path / "o")
    bad_pdf = tmp_path / "bad.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4 garbage")
    with pytest.raises(ConvertError):
        convert_file(bad_pdf, "png", tmp_path / "o")
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(ConvertError):
        convert_file(empty, "jpeg", tmp_path / "o")


@pytest.mark.parametrize(
    "kw,fragment",
    [
        (dict(frames="some"), "frames"),
        (dict(overwrite="clobber"), "overwrite"),
        (dict(dpi=0), "dpi"),
        (dict(scale=-1), "scale"),
        (dict(max_width_px=0), "max width"),
        (dict(dxf_unit="yd"), "DXF unit"),
    ],
)
def test_bad_options_are_refused_before_any_work(fixtures, tmp_path, kw, fragment):
    with pytest.raises(ConvertError, match=fragment):
        convert_file(fixtures["png"], "bmp", tmp_path, ConvertOptions(**kw))
    assert list(tmp_path.iterdir()) == []


def test_bad_engrave_settings_become_convert_errors(fixtures, tmp_path):
    opts = ConvertOptions()
    opts.engrave.tone.levels = 1
    with pytest.raises(ConvertError, match="levels"):
        convert_file(fixtures["png"], "svg", tmp_path, opts)


def test_unwritable_output_folder_is_a_convert_error(fixtures, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(ConvertError):
        convert_file(fixtures["png"], "bmp", blocker / "sub")


# --------------------------------------------------------------------------
# classification and input discovery
# --------------------------------------------------------------------------
def test_input_kind():
    assert input_kind("a.JPG") == "image" and input_kind("a.heic") == "image"
    assert input_kind("a.pdf") == "pdf" and input_kind("a.svg") == "svg" and input_kind("a.DXF") == "dxf"
    assert input_kind("a.docx") is None and input_kind("a") is None


def test_find_inputs_expands_sorts_and_dedupes(tmp_path):
    (tmp_path / "sub").mkdir()
    for name in ("b.png", "A.jpg", "c.txt", "sub/d.svg", "sub/e.dxf"):
        (tmp_path / name).write_bytes(b"x")
    flat = find_inputs([tmp_path])
    assert [p.name for p in flat] == ["A.jpg", "b.png"]
    deep = find_inputs([tmp_path], recursive=True)
    assert sorted(p.name for p in deep) == ["A.jpg", "b.png", "d.svg", "e.dxf"]
    # duplicates collapse, and a missing or unsupported named file is still returned
    again = find_inputs([tmp_path / "b.png", tmp_path, tmp_path / "missing.png", tmp_path / "c.txt"])
    assert [p.name for p in again] == ["b.png", "A.jpg", "missing.png", "c.txt"]
