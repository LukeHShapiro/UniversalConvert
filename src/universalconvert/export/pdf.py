"""Vector PDF export, written directly with no PDF library.

The page is the document's physical size. Each non-empty layer becomes a PDF
optional content group (what Illustrator, Inkscape and Acrobat show as a
"layer"), drawn in the layer's colour. Fill layers use the even-odd fill
operator ``f*``, matching the model's definition.
"""

from __future__ import annotations

import os
import zlib
from pathlib import Path

import numpy as np

from .. import APP_NAME, __version__
from ..fileio import atomic_write_bytes
from ..model import Document, Layer, Subpath
from ..units import PT_PER_INCH, MM_PER_INCH

_PT_PER_MM = PT_PER_INCH / MM_PER_INCH


def _num(value: float, places: int) -> str:
    text = f"{value:.{places}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _text_string(text: str) -> bytes:
    """A PDF text string that is safe for any characters: UTF-16BE in hex."""
    return b"<" + ("﻿" + text).encode("utf-16-be").hex().upper().encode("ascii") + b">"


def _subpath_ops(sub: Subpath, places: int) -> str:
    pts = sub.points
    n = places
    parts = [f"{_num(pts[0, 0], n)} {_num(pts[0, 1], n)} m"]
    if sub.curved:
        for i in range(1, len(pts), 3):
            c1, c2, end = pts[i], pts[i + 1], pts[i + 2]
            parts.append(
                f"{_num(c1[0], n)} {_num(c1[1], n)} {_num(c2[0], n)} {_num(c2[1], n)} "
                f"{_num(end[0], n)} {_num(end[1], n)} c"
            )
    else:
        parts.extend(f"{_num(x, n)} {_num(y, n)} l" for x, y in pts[1:])
    if sub.closed:
        parts.append("h")
    return "\n".join(parts)


def _layer_ops(layer: Layer, tag: str, stroke_mm: float, places: int) -> str:
    r, g, b = (c / 255.0 for c in layer.color)
    rgb = f"{_num(r, 4)} {_num(g, 4)} {_num(b, 4)}"
    out = [f"/OC /{tag} BDC"]
    if layer.mode == "fill":
        subs = [s for s in layer.subpaths if s.closed]
        if subs:
            out.append(f"{rgb} rg")
            out.extend(_subpath_ops(s, places) for s in subs)
            out.append("f*")
    else:
        if layer.subpaths:
            out.append(f"{rgb} RG")
            out.append(f"{_num(stroke_mm, 4)} w 1 J 1 j")
            out.extend(_subpath_ops(s, places) for s in layer.subpaths)
            out.append("S")
    out.append("EMC")
    return "\n".join(out)


def pdf_bytes(
    doc: Document,
    *,
    stroke_mm: float = 0.1,
    precision: int = 3,
    compress: bool = True,
    distinct_colors: bool = True,
) -> bytes:
    """The document as a single-page vector PDF."""
    problems = doc.problems(distinct_colors=distinct_colors)
    if problems:
        raise ValueError("cannot export: " + "; ".join(problems))

    layers = doc.non_empty_layers()
    width_pt = doc.width_mm * _PT_PER_MM
    height_pt = doc.height_mm * _PT_PER_MM

    # Map our millimetre, y-down space onto PDF's point, y-up space.
    scale = _num(_PT_PER_MM, 8)
    content = [f"q\n{scale} 0 0 -{scale} 0 {_num(height_pt, 6)} cm"]
    tags = [f"L{i}" for i in range(len(layers))]
    for layer, tag in zip(layers, tags):
        content.append(_layer_ops(layer, tag, stroke_mm, precision))
    content.append("Q")
    stream = "\n".join(content).encode("ascii")
    if compress:
        stream_data = zlib.compress(stream, 9)
        stream_dict = f"<< /Length {len(stream_data)} /Filter /FlateDecode >>"
    else:
        stream_data = stream
        stream_dict = f"<< /Length {len(stream_data)} >>"

    # Object numbers: 1 catalog, 2 pages, 3 page, 4 contents, 5 info, 6.. layers.
    first_ocg = 6
    ocg_refs = " ".join(f"{first_ocg + i} 0 R" for i in range(len(layers)))
    properties = " ".join(f"/{tag} {first_ocg + i} 0 R" for i, tag in enumerate(tags))

    objects: list[bytes] = []
    catalog = "<< /Type /Catalog /Pages 2 0 R"
    if layers:
        catalog += (
            f" /OCProperties << /OCGs [{ocg_refs}]"
            f" /D << /Order [{ocg_refs}] /ON [{ocg_refs}] >> >>"
        )
    catalog += " >>"
    objects.append(catalog.encode("ascii"))
    objects.append(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
    resources = f"<< /Properties << {properties} >> >>" if layers else "<< >>"
    objects.append(
        (
            f"<< /Type /Page /Parent 2 0 R "
            f"/MediaBox [0 0 {_num(width_pt, 6)} {_num(height_pt, 6)}] "
            f"/Contents 4 0 R /Resources {resources} >>"
        ).encode("ascii")
    )
    objects.append(stream_dict.encode("ascii") + b"\nstream\n" + stream_data + b"\nendstream")
    info = b"<< /Producer " + _text_string(f"{APP_NAME} {__version__}")
    if doc.title:
        info += b" /Title " + _text_string(doc.title)
    objects.append(info + b" >>")
    for layer in layers:
        objects.append(b"<< /Type /OCG /Name " + _text_string(layer.name) + b" >>")

    out = bytearray(b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode("ascii")
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode("ascii")
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info 5 0 R >>\n"
        f"startxref\n{xref_at}\n%%EOF\n"
    ).encode("ascii")
    return bytes(out)


def write_pdf(
    doc: Document,
    path: str | os.PathLike,
    *,
    stroke_mm: float = 0.1,
    precision: int = 3,
    compress: bool = True,
    distinct_colors: bool = True,
) -> Path:
    return atomic_write_bytes(
        path,
        pdf_bytes(
            doc,
            stroke_mm=stroke_mm,
            precision=precision,
            compress=compress,
            distinct_colors=distinct_colors,
        ),
    )
