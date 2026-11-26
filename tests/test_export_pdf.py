"""The PDF writer is checked against an independent renderer (PDFium), not
against its own assumptions."""

import math
import zlib

import numpy as np
import pytest

from universalconvert.export.pdf import pdf_bytes, write_pdf
from universalconvert.model import Document, Layer, Subpath
from universalconvert.rasterize import render_colors

pdfium = pytest.importorskip("pypdfium2")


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
    ring = Layer("tone 1 (ring)", (255, 0, 0), "fill", [circle(40, 30, 25), circle(40, 30, 12)],
                 {"tone": 0.5})
    block = Layer(
        "tone 2 — blöck (x)",
        (0, 0, 255),
        "fill",
        [Subpath([(60, 5), (95, 5), (95, 20), (60, 20)], closed=True)],
    )
    lines = Layer(
        "hatch",
        (0, 160, 0),
        "line",
        [Subpath([(5, 55), (95, 55)]), Subpath([(70, 30), (90, 30), (90, 50)], closed=True)],
    )
    empty = Layer("unused", (1, 2, 3))
    return Document(100, 60, [ring, block, lines, empty], title="sample")


def render_pdf(data: bytes, px_per_mm: float) -> np.ndarray:
    pdf = pdfium.PdfDocument(data)
    try:
        page = pdf[0]
        scale = px_per_mm * 25.4 / 72.0
        bitmap = page.render(scale=scale)
        return np.asarray(bitmap.to_pil().convert("RGB"))
    finally:
        pdf.close()


def test_page_size_matches_document():
    pdf = pdfium.PdfDocument(pdf_bytes(sample_doc()))
    try:
        assert len(pdf) == 1
        w_pt, h_pt = pdf[0].get_size()
    finally:
        pdf.close()
    assert w_pt == pytest.approx(100 * 72 / 25.4, abs=1e-3)
    assert h_pt == pytest.approx(60 * 72 / 25.4, abs=1e-3)


def test_rendering_matches_independent_rasteriser():
    doc = sample_doc()
    px_per_mm = 8
    got = render_pdf(pdf_bytes(doc, stroke_mm=0.5), px_per_mm).astype(np.float64)
    want = render_colors(doc, px_per_mm, supersample=4, stroke_mm=0.5).astype(np.float64)
    # PDFium rounds the bitmap size UP, so a page a hair over 800 px wide
    # renders 801 px. Allow that one pixel and compare the common area.
    assert 0 <= got.shape[0] - want.shape[0] <= 1
    assert 0 <= got.shape[1] - want.shape[1] <= 1
    got = got[: want.shape[0], : want.shape[1]]
    # Anti-aliasing differs along edges, so judge the picture as a whole and
    # then probe points well inside each region.
    assert np.abs(got - want).mean() < 1.5

    def px(x_mm, y_mm):
        return tuple(int(v) for v in got[int(y_mm * px_per_mm), int(x_mm * px_per_mm)])

    assert px(40, 30) == (255, 255, 255)     # hole of the ring (even-odd)
    assert px(40, 11) == (255, 0, 0)         # ring body, top
    assert px(22, 30) == (255, 0, 0)         # ring body, left
    assert px(77, 12) == (0, 0, 255)         # block
    assert px(50, 55.05) == (0, 160, 0)      # open stroke
    assert px(90, 40) == (0, 160, 0)         # closed stroke, right side
    assert px(80, 40) == (0, 160, 0)         # closing edge of the stroked triangle
    assert px(85, 35) == (255, 255, 255)     # inside the stroked triangle: not filled
    assert px(2, 2) == (255, 255, 255)       # paper


def test_y_axis_is_not_flipped():
    doc = Document(
        20,
        20,
        [Layer("top-left", (0, 0, 0), "fill",
               [Subpath([(0, 0), (6, 0), (6, 6), (0, 6)], closed=True)])],
    )
    img = render_pdf(pdf_bytes(doc), 4)
    assert tuple(img[4, 4]) == (0, 0, 0)
    assert tuple(img[-5, 4]) == (255, 255, 255)
    assert tuple(img[4, -5]) == (255, 255, 255)


def test_filled_area_is_right():
    doc = Document(100, 100, [Layer("disc", (0, 0, 0), "fill", [circle(50, 50, 40)])])
    img = render_pdf(pdf_bytes(doc), 10)
    dark = (img[..., 0] < 128).sum() / 100.0
    assert dark == pytest.approx(math.pi * 40 * 40, rel=3e-3)


def test_layers_are_optional_content_groups_with_names():
    data = pdf_bytes(sample_doc(), compress=False)
    assert data.count(b"/Type /OCG") == 3            # the empty layer is left out
    assert "﻿tone 1 (ring)".encode("utf-16-be").hex().upper().encode() in data
    assert "﻿tone 2 — blöck (x)".encode("utf-16-be").hex().upper().encode() in data
    assert data.count(b"BDC") == 3 and data.count(b"EMC") == 3
    assert b"f*" in data                             # even-odd fill, not nonzero
    assert b"\nf\n" not in data
    assert data.startswith(b"%PDF-1.5")
    assert data.rstrip().endswith(b"%%EOF")


def test_xref_offsets_point_at_their_objects():
    data = pdf_bytes(sample_doc())
    start = int(data[data.rindex(b"startxref") + 9 : data.rindex(b"%%EOF")].strip())
    assert data[start : start + 4] == b"xref"
    lines = data[start:].split(b"\n")
    count = int(lines[1].split()[1])
    for number in range(1, count):
        offset = int(lines[2 + number][:10])
        assert data[offset:].startswith(f"{number} 0 obj".encode())


def test_compressed_stream_round_trips():
    raw = pdf_bytes(sample_doc(), compress=False)
    packed = pdf_bytes(sample_doc(), compress=True)
    body = packed[packed.index(b"stream\n") + 7 : packed.index(b"\nendstream")]
    assert zlib.decompress(body) in raw
    assert len(packed) < len(raw)


def test_output_is_deterministic():
    assert pdf_bytes(sample_doc()) == pdf_bytes(sample_doc())


def test_refuses_a_document_with_problems():
    bad = Document(
        10,
        10,
        [
            Layer("a", (9, 9, 9), "fill", [Subpath([(0, 0), (1, 0), (1, 1)], closed=True)]),
            Layer("b", (9, 9, 9), "fill", [Subpath([(2, 2), (3, 2), (3, 3)], closed=True)]),
        ],
    )
    with pytest.raises(ValueError, match="share colour"):
        pdf_bytes(bad)


def test_empty_document_is_still_a_valid_pdf():
    pdf = pdfium.PdfDocument(pdf_bytes(Document(30, 20)))
    try:
        assert len(pdf) == 1
    finally:
        pdf.close()


def test_write_pdf_creates_folders_and_leaves_no_temp_files(tmp_path):
    target = tmp_path / "deep" / "er" / "out.pdf"
    assert write_pdf(sample_doc(), target) == target
    assert target.read_bytes().startswith(b"%PDF")
    assert [p.name for p in target.parent.iterdir()] == ["out.pdf"]
