"""DXF export (through ezdxf).

* DXF version R2010, header $INSUNITS = 4 (millimetres), $MEASUREMENT = 1.
* DXF is y-up: every point is written as (x, height_mm - y).
* One DXF layer per non-empty document layer. Layer names are sanitised to
  characters DXF allows (letters, digits, space, - and _; anything else
  becomes _; at most 255 characters) and made unique by appending _2, _3...
  The DXF layer carries the document layer's colour as a true colour and as
  the nearest AutoCAD colour index; entities are BYLAYER.
* With ``curves="polyline"`` every subpath is flattened to ``flatten_mm`` and
  written as an LWPOLYLINE (closed flag set for closed subpaths).
* With ``curves="spline"`` curved subpaths are written as exact SPLINE
  entities (cubic Bezier chains converted to B-splines); polyline subpaths
  are still LWPOLYLINEs.
* DXF has no dependable filled shape, so fill layers are written as their
  closed outlines; the laser software fills them.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import numpy as np

from ..model import Document, Subpath

_CURVE_MODES = ("polyline", "spline")
_NAME_BAD = re.compile(r"[^A-Za-z0-9 _-]")

_aci_table_cache: np.ndarray | None = None


def _aci_table() -> np.ndarray:
    """RGB of ACI 1..255 (index i is colour i + 1)."""
    global _aci_table_cache
    if _aci_table_cache is None:
        from ezdxf import colors

        _aci_table_cache = np.array(
            [tuple(colors.aci2rgb(i)) for i in range(1, 256)], dtype=np.int64
        )
    return _aci_table_cache


def nearest_aci(color) -> int:
    """The AutoCAD colour index (1..255) closest to an RGB colour."""
    table = _aci_table()
    d = ((table - np.asarray(color, dtype=np.int64)) ** 2).sum(axis=1)
    return int(np.argmin(d)) + 1


def _layer_names(names: list[str]) -> list[str]:
    used: set[str] = set()
    out: list[str] = []
    for raw in names:
        base = _NAME_BAD.sub("_", raw)[:255] or "_"
        name = base
        n = 2
        while name.lower() in used:  # DXF layer names are case-insensitive
            suffix = f"_{n}"
            name = base[: 255 - len(suffix)] + suffix
            n += 1
        used.add(name.lower())
        out.append(name)
    return out


def _bezier_spline(points: np.ndarray):
    from ezdxf.math import Bezier, Vec3, bezier_to_bspline

    curves = [
        Bezier([Vec3(float(x), float(y)) for x, y in points[i : i + 4]])
        for i in range(0, len(points) - 1, 3)
    ]
    return bezier_to_bspline(curves)


def _add_subpath(msp, sub: Subpath, height: float, layer: str, curves: str, flatten_mm: float):
    def flip(p: np.ndarray) -> np.ndarray:
        q = np.array(p, dtype=np.float64)
        q[:, 1] = height - q[:, 1]
        return q

    attribs = {"layer": layer}
    if sub.curved and curves == "spline":
        spline = msp.add_spline(dxfattribs=attribs)
        spline.apply_construction_tool(_bezier_spline(flip(sub.points)))
        return
    if sub.curved:
        pts = sub.flatten(flatten_mm)
    else:
        pts = sub.points
    pts = flip(pts)
    msp.add_lwpolyline(pts.tolist(), format="xy", close=sub.closed, dxfattribs=attribs)


def write_dxf(
    doc: Document,
    path: str | os.PathLike,
    *,
    curves: str = "polyline",
    flatten_mm: float = 0.02,
    distinct_colors: bool = True,
) -> Path:
    """Write the document as DXF, atomically (write to a temporary file in the
    target folder, then os.replace). Raises ValueError listing
    ``doc.problems(distinct_colors=distinct_colors)`` if there are any."""
    import ezdxf

    if curves not in _CURVE_MODES:
        raise ValueError(f"curves must be one of {_CURVE_MODES}, got {curves!r}")
    if not flatten_mm > 0:
        raise ValueError(f"flatten_mm must be positive, got {flatten_mm}")
    problems = doc.problems(distinct_colors=distinct_colors)
    if problems:
        raise ValueError("cannot export: " + "; ".join(problems))

    dxf = ezdxf.new("R2010")
    dxf.units = 4  # millimetres
    dxf.header["$MEASUREMENT"] = 1
    msp = dxf.modelspace()

    layers = doc.non_empty_layers()
    names = _layer_names([layer.name for layer in layers])
    for layer, name in zip(layers, names):
        entry = dxf.layers.add(name)
        entry.dxf.color = nearest_aci(layer.color)
        entry.rgb = tuple(layer.color)
        for sub in layer.subpaths:
            if layer.mode == "fill" and not sub.closed:
                continue
            _add_subpath(msp, sub, doc.height_mm, name, curves, flatten_mm)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    os.close(fd)
    try:
        dxf.saveas(tmp_name)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target
