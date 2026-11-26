"""SVG export.

The file must import at the right physical size and split into layers by
colour in laser software, so it is deliberately plain:

* Root: ``<svg xmlns="http://www.w3.org/2000/svg" width="{W}mm" height="{H}mm"
  viewBox="0 0 {W} {H}">`` so one user unit is one millimetre. Also declares
  the inkscape namespace. No CSS, no <style>, no transforms, no <defs>, no
  <use>, no clip paths: presentation attributes only.
* One ``<g>`` per non-empty layer, in document order, with
  ``id="layer-{n}"`` (n from 1), ``inkscape:groupmode="layer"`` and
  ``inkscape:label="{layer name}"`` (XML-escaped), plus a ``<title>`` child
  holding the layer name.
* A fill layer is ONE ``<path>`` holding every closed subpath, with
  ``fill-rule="evenodd"``. According to ``fill_style``:
    "fill":    fill="#rrggbb" stroke="none"
    "outline": fill="none" stroke="#rrggbb" stroke-width="{stroke_mm}"
    "both":    fill="#rrggbb" stroke="#rrggbb" stroke-width="{stroke_mm}"
  Open subpaths in a fill layer are skipped.
* A line layer is ONE ``<path>`` with fill="none" stroke="#rrggbb"
  stroke-width="{stroke_mm}" stroke-linecap="round" stroke-linejoin="round".
* Path data uses absolute M, L, C and Z only. A Bezier segment whose control
  points lie on the chord (a straight line) is written as L.
* Colours are lower-case #rrggbb. Output is deterministic and UTF-8 with an
  XML declaration.
"""

from __future__ import annotations

import os
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import numpy as np

from ..fileio import atomic_write_text
from ..model import Document, Layer, Subpath
from ..units import format_mm

_FILL_STYLES = ("fill", "outline", "both")
# A control point this close (mm) to the chord counts as on it.
_STRAIGHT_TOL = 1e-9


def _clean(text: str) -> str:
    """Replace characters XML 1.0 cannot carry (control codes, lone surrogates)."""
    def ok(ch: str) -> bool:
        code = ord(ch)
        if code in (9, 10, 13):
            return True
        return code >= 0x20 and not 0xD800 <= code <= 0xDFFF and code not in (0xFFFE, 0xFFFF)

    return "".join(ch if ok(ch) else " " for ch in text)


def _hex(color) -> str:
    return "#{:02x}{:02x}{:02x}".format(*color)


def _is_straight(p0, p1, p2, p3) -> bool:
    d = p3 - p0
    length = float(np.hypot(d[0], d[1]))
    if length < _STRAIGHT_TOL:
        # Degenerate chord: straight only if every control point coincides.
        return bool(
            np.hypot(*(p1 - p0)) < _STRAIGHT_TOL and np.hypot(*(p2 - p0)) < _STRAIGHT_TOL
        )
    for q in (p1, p2):
        v = q - p0
        cross = abs(d[0] * v[1] - d[1] * v[0]) / length
        along = (d[0] * v[0] + d[1] * v[1]) / length
        if cross > _STRAIGHT_TOL or along < -_STRAIGHT_TOL or along > length + _STRAIGHT_TOL:
            return False
    return True


def _path_data(subs: list[Subpath], precision: int) -> str:
    def f(v: float) -> str:
        return format_mm(float(v), precision)

    parts: list[str] = []
    for sub in subs:
        pts = sub.points
        parts.append(f"M{f(pts[0, 0])} {f(pts[0, 1])}")
        if sub.curved:
            for i in range(0, len(pts) - 1, 3):
                p0, p1, p2, p3 = pts[i : i + 4]
                if _is_straight(p0, p1, p2, p3):
                    parts.append(f"L{f(p3[0])} {f(p3[1])}")
                else:
                    parts.append(
                        f"C{f(p1[0])} {f(p1[1])} {f(p2[0])} {f(p2[1])} {f(p3[0])} {f(p3[1])}"
                    )
        else:
            for x, y in pts[1:]:
                parts.append(f"L{f(x)} {f(y)}")
        if sub.closed:
            parts.append("Z")
    return "".join(parts)


def _layer_xml(n: int, layer: Layer, stroke_mm: float, precision: int, fill_style: str) -> str:
    colour = _hex(layer.color)
    sw = format_mm(stroke_mm, 6)
    if layer.mode == "fill":
        subs = [s for s in layer.subpaths if s.closed]
        if fill_style == "fill":
            paint = f'fill="{colour}" stroke="none"'
        elif fill_style == "outline":
            paint = f'fill="none" stroke="{colour}" stroke-width="{sw}"'
        else:
            paint = f'fill="{colour}" stroke="{colour}" stroke-width="{sw}"'
        paint += ' fill-rule="evenodd"'
    else:
        subs = list(layer.subpaths)
        paint = (
            f'fill="none" stroke="{colour}" stroke-width="{sw}" '
            'stroke-linecap="round" stroke-linejoin="round"'
        )
    lines = [
        f'  <g id="layer-{n}" inkscape:groupmode="layer" '
        f"inkscape:label={quoteattr(_clean(layer.name))}>",
        f"    <title>{escape(_clean(layer.name))}</title>",
    ]
    if subs:
        lines.append(f'    <path {paint} d="{_path_data(subs, precision)}"/>')
    lines.append("  </g>")
    return "\n".join(lines)


def svg_text(
    doc: Document,
    *,
    stroke_mm: float = 0.1,
    precision: int = 3,
    fill_style: str = "fill",
    distinct_colors: bool = True,
) -> str:
    """The document as SVG text. Raises ValueError listing
    ``doc.problems(distinct_colors=distinct_colors)`` if there are any."""
    if fill_style not in _FILL_STYLES:
        raise ValueError(f"fill_style must be one of {_FILL_STYLES}, got {fill_style!r}")
    if not stroke_mm > 0:
        raise ValueError(f"stroke_mm must be positive, got {stroke_mm}")
    if precision < 0:
        raise ValueError(f"precision must not be negative, got {precision}")
    problems = doc.problems(distinct_colors=distinct_colors)
    if problems:
        raise ValueError("cannot export: " + "; ".join(problems))

    w = format_mm(doc.width_mm, precision)
    h = format_mm(doc.height_mm, precision)
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg" '
        'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
        f'width="{w}mm" height="{h}mm" viewBox="0 0 {w} {h}">',
    ]
    if doc.title:
        out.append(f"  <title>{escape(_clean(doc.title))}</title>")
    for n, layer in enumerate(doc.non_empty_layers(), start=1):
        out.append(_layer_xml(n, layer, stroke_mm, precision, fill_style))
    out.append("</svg>")
    return "\n".join(out) + "\n"


def write_svg(
    doc: Document,
    path: str | os.PathLike,
    *,
    stroke_mm: float = 0.1,
    precision: int = 3,
    fill_style: str = "fill",
    distinct_colors: bool = True,
) -> Path:
    """Write atomically (fileio.atomic_write_text) and return the path."""
    text = svg_text(
        doc,
        stroke_mm=stroke_mm,
        precision=precision,
        fill_style=fill_style,
        distinct_colors=distinct_colors,
    )
    return atomic_write_text(path, text)
