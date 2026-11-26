"""SVG import as geometry (through svgelements).

Reads the drawable shapes of an SVG into a Document in millimetres:

* Physical size comes from the root width/height with units (px at 96 per
  inch); when they are missing or percentages, from the viewBox as px; when
  there is neither, from the bounding box of the geometry.
* Every shape (rect, circle, ellipse, line, polyline, polygon, path, and
  shapes reached through <use>) is converted with all transforms applied.
  Lines stay lines; quadratic curves and elliptical arcs become cubic Beziers;
  cubics stay exact. A subpath that mixes lines and curves becomes one curved
  Subpath (lines expressed as straight cubics); one with only lines becomes a
  polyline Subpath.
* Grouping into layers is by paint, because that is how laser software
  separates work: every shape with a stroke goes to the "line" layer of its
  stroke colour; a shape with a fill and no stroke goes to the "fill" layer of
  its fill colour; a shape with both goes to the line layer of its stroke
  colour. Shapes with neither are skipped. Colours given by CSS style blocks
  or the style attribute count, as do inherited ones. Layers are named
  "#rrggbb stroke" / "#rrggbb fill" and ordered by first appearance.
* Text, embedded images, gradient paints and anything else not listed are not
  converted; their count is recorded in Document.meta["skipped"] as a dict
  such as {"text": 2, "image": 1}. Document.meta["source"] = "svg".

Fills follow the SVG rule that an open subpath is filled as if closed, so a
filled open subpath becomes a closed one in the fill layer.
"""

from __future__ import annotations

import io
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ..model import Document, Layer, Subpath
from ..units import CSS_DPI, MM_PER_INCH, LengthError, parse_length_mm
from . import VectorReadError

_PX_MM = MM_PER_INCH / CSS_DPI
_CLOSE_TOL = 1e-6  # px


def _rgb(color):
    """(r, g, b) of an svgelements Color, or None when it paints nothing."""
    if color is None or getattr(color, "value", None) is None:
        return None
    if getattr(color, "alpha", 255) == 0:
        return None
    return (int(color.red), int(color.green), int(color.blue))


def _is_url_paint(shape, key: str) -> bool:
    raw = shape.values.get(key)
    return isinstance(raw, str) and raw.strip().lower().startswith("url(")


def _xy(p) -> np.ndarray:
    return np.array([float(p.x), float(p.y)], dtype=np.float64)


def _shape_subpaths(shape, close_open: bool) -> list[Subpath]:
    """Subpaths of a shape, in px, transforms applied."""
    from svgelements import Arc, Close, CubicBezier, Line, Move, QuadraticBezier

    try:
        segments = list(shape.segments(transformed=True))
    except TypeError:
        segments = list(shape.segments())

    out: list[Subpath] = []
    state = {"start": None, "ops": []}

    def flush(closed: bool) -> None:
        ops, start = state["ops"], state["start"]
        state["ops"] = []
        if not ops:
            return
        if close_open:
            closed = True
        curved = any(op[0] == "C" for op in ops)
        pts = [start]
        for op in ops:
            if op[0] == "C":
                pts.extend([op[1], op[2], op[3]])
            elif curved:
                a = pts[-1]
                pts.extend([a + (op[1] - a) / 3.0, a + (op[1] - a) * (2.0 / 3.0), op[1]])
            else:
                pts.append(op[1])
        arr = np.array(pts)
        gap = float(np.hypot(*(arr[-1] - arr[0])))
        if curved:
            if closed:
                if gap > _CLOSE_TOL:  # the implicit closing line, as a cubic
                    a = arr[-1]
                    arr = np.vstack(
                        [arr, a + (arr[0] - a) / 3.0, a + (arr[0] - a) * (2.0 / 3.0), arr[0]]
                    )
                else:
                    arr[-1] = arr[0]
            out.append(Subpath(arr, closed=closed, curved=True))
        else:
            if closed and gap <= _CLOSE_TOL and len(arr) > 1:
                arr = arr[:-1]
            if len(arr) < 2:
                return
            if closed and len(arr) < 3:
                closed = False
            out.append(Subpath(arr, closed=closed, curved=False))

    for seg in segments:
        if isinstance(seg, Move):
            flush(False)
            continue
        if isinstance(seg, Close):
            flush(True)
            continue
        if not state["ops"]:
            state["start"] = _xy(seg.start)
        if isinstance(seg, Line):
            state["ops"].append(("L", _xy(seg.end)))
        elif isinstance(seg, CubicBezier):
            state["ops"].append(("C", _xy(seg.control1), _xy(seg.control2), _xy(seg.end)))
        elif isinstance(seg, QuadraticBezier):
            a, q, b = _xy(seg.start), _xy(seg.control), _xy(seg.end)
            state["ops"].append(("C", a + (q - a) * (2.0 / 3.0), b + (q - b) * (2.0 / 3.0), b))
        elif isinstance(seg, Arc):
            pieces = max(1, int(np.ceil(abs(float(seg.sweep)) / (np.pi / 4.0) - 1e-9)))
            for cub in seg.as_cubic_curves(arc_required=pieces):
                state["ops"].append(
                    ("C", _xy(cub.control1), _xy(cub.control2), _xy(cub.end))
                )
        else:  # unknown segment kind: draw straight to its end
            state["ops"].append(("L", _xy(seg.end)))
    flush(False)
    return out


def _root_size_mm(root: ET.Element):
    """(width, height) in mm if both root attributes are absolute lengths."""
    sizes = []
    for key in ("width", "height"):
        text = root.get(key)
        if text is None or "%" in text:
            return None
        try:
            value = parse_length_mm(text, default_unit="px")
        except LengthError:
            return None
        if not value > 0:
            return None
        sizes.append(value)
    return sizes[0], sizes[1]


def read_svg(path: str | os.PathLike) -> Document:
    """Read an SVG file. Raises importers.VectorReadError for a missing file,
    malformed XML, or a file with no convertible geometry."""
    from svgelements import SVG, Image, Shape, Text

    source = Path(path)
    if not source.is_file():
        raise VectorReadError(f"SVG file not found: {source}")
    try:
        data = source.read_bytes()
    except OSError as exc:
        raise VectorReadError(f"cannot read {source.name}: {exc}") from exc
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise VectorReadError(f"{source.name} is not well-formed XML: {exc}") from exc
    if not root.tag.lower().endswith("svg"):
        raise VectorReadError(f"{source.name} is not an SVG file (root element <{root.tag}>)")
    try:
        svg = SVG.parse(io.BytesIO(data), ppi=CSS_DPI)
    except Exception as exc:
        raise VectorReadError(f"cannot read {source.name} as SVG: {exc}") from exc

    skipped: dict[str, int] = {}

    def skip(kind: str) -> None:
        skipped[kind] = skipped.get(kind, 0) + 1

    groups: dict[tuple[str, tuple], list[Subpath]] = {}
    for element in svg.elements():
        if isinstance(element, Text):
            skip("text")
            continue
        if isinstance(element, Image):
            skip("image")
            continue
        if not isinstance(element, Shape):
            continue
        values = element.values
        if str(values.get("display", "")).strip() == "none" or str(
            values.get("visibility", "")
        ).strip() in ("hidden", "collapse"):
            continue
        stroke = _rgb(element.stroke)
        width = element.stroke_width
        if stroke is not None and width is not None and float(width) == 0.0:
            stroke = None
        fill = _rgb(element.fill)
        if _is_url_paint(element, "fill"):
            fill = None
            if stroke is None:
                skip("gradient")
                continue
        if _is_url_paint(element, "stroke"):
            stroke = None
            if fill is None:
                skip("gradient")
                continue
        if stroke is not None:
            key, close_open = ("stroke", stroke), False
        elif fill is not None:
            key, close_open = ("fill", fill), True
        else:
            continue
        try:
            subs = _shape_subpaths(element, close_open)
        except Exception:
            skip(type(element).__name__.lower())
            continue
        if key[0] == "fill":
            subs = [s for s in subs if s.closed]
        if subs:
            groups.setdefault(key, []).extend(subs)

    if not groups:
        detail = f" (skipped: {skipped})" if skipped else ""
        raise VectorReadError(f"{source.name} contains no convertible geometry{detail}")

    shift = np.zeros(2)
    sized = _root_size_mm(root)
    scale = np.array([_PX_MM, _PX_MM])
    if svg.viewbox is not None or sized is not None:
        width_mm = float(svg.width) * _PX_MM
        height_mm = float(svg.height) * _PX_MM
        if sized is not None:
            # svgelements rounds its px-per-mm constant; use the exact size
            scale = np.array([sized[0] / float(svg.width), sized[1] / float(svg.height)])
            width_mm, height_mm = sized
    else:
        mins, maxs = [], []
        for subs in groups.values():
            for s in subs:
                flat = s.flatten(0.01) if s.curved else s.points
                mins.append(flat.min(axis=0))
                maxs.append(flat.max(axis=0))
        lo, hi = np.min(mins, axis=0), np.max(maxs, axis=0)
        shift = -lo
        width_mm = float(hi[0] - lo[0]) * _PX_MM
        height_mm = float(hi[1] - lo[1]) * _PX_MM
    if not (np.isfinite(width_mm) and np.isfinite(height_mm)):
        raise VectorReadError(f"{source.name} has a non-finite size")
    width_mm = width_mm if width_mm > 0 else 0.001
    height_mm = height_mm if height_mm > 0 else 0.001

    matrix = np.array(
        [
            [scale[0], 0.0, shift[0] * scale[0]],
            [0.0, scale[1], shift[1] * scale[1]],
            [0.0, 0.0, 1.0],
        ]
    )
    layers = []
    for (kind, rgb), subs in groups.items():
        layers.append(
            Layer(
                name=f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x} {kind}",
                color=rgb,
                mode="line" if kind == "stroke" else "fill",
                subpaths=[s.transformed(matrix) for s in subs],
            )
        )
    return Document(
        width_mm=width_mm,
        height_mm=height_mm,
        layers=layers,
        title=source.stem,
        meta={"source": "svg", "skipped": skipped},
    )
