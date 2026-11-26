"""DXF import (through ezdxf).

Reads modelspace geometry into a Document in millimetres:

* Units: header $INSUNITS decides (1 inches, 2 feet, 4 mm, 5 cm, 6 m ...);
  when it is 0 or absent the drawing is taken to be in ``default_unit``.
  The scale applied is recorded in Document.meta["unit"] (e.g. "in") and
  Document.meta["unit_assumed"] (True when the file did not say).
* Entities: LINE, CIRCLE, ARC, ELLIPSE, LWPOLYLINE and POLYLINE (with bulges),
  SPLINE, and HATCH boundaries, via ``ezdxf.path.make_path`` so arcs and
  splines become exact cubic Beziers. INSERT block references are expanded
  recursively with their transforms. Closed entities give closed Subpaths.
* Everything is a "line" layer: one Document layer per DXF layer, named after
  it, coloured by the DXF layer's colour (true colour if set, else its ACI
  colour; ACI 7 "white/black" is taken as black). An entity whose own colour
  is not BYLAYER goes to a layer named "{dxf layer} #rrggbb" in its colour.
* DXF is y-up. The drawing is flipped and moved so its bounding box starts at
  (0, 0): page width/height are the bounding box size. The original lower-left
  corner (in mm) is recorded in Document.meta["origin_mm"].
* TEXT, MTEXT, DIMENSION, POINT, images and 3D entities are not converted;
  their counts go in Document.meta["skipped"], e.g. {"TEXT": 3}.
  Document.meta["source"] = "dxf".
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..model import Document, Layer, Subpath
from . import VectorReadError

# $INSUNITS code -> (name, millimetres per unit)
_INSUNITS = {
    1: ("in", 25.4),
    2: ("ft", 304.8),
    3: ("mi", 1609344.0),
    4: ("mm", 1.0),
    5: ("cm", 10.0),
    6: ("m", 1000.0),
    7: ("km", 1_000_000.0),
    8: ("uin", 25.4e-6),
    9: ("mil", 0.0254),
    10: ("yd", 914.4),
    11: ("angstrom", 1e-7),
    12: ("nm", 1e-6),
    13: ("um", 1e-3),
    14: ("dm", 100.0),
    15: ("dam", 10_000.0),
    16: ("hm", 100_000.0),
}
_DEFAULT_UNITS = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, "ft": 304.8}

_MAX_DEPTH = 16
_CLOSE_TOL = 1e-7  # drawing units


def _rgb_of_aci(index: int) -> tuple[int, int, int]:
    from ezdxf import colors

    if index == 7:  # "white/black": black on paper
        return (0, 0, 0)
    c = colors.aci2rgb(index)
    return (int(c[0]), int(c[1]), int(c[2]))


def _layer_color(dxf, name: str) -> tuple[int, int, int]:
    from ezdxf import colors

    if name in dxf.layers:
        entry = dxf.layers.get(name)
        if entry.dxf.hasattr("true_color"):
            c = colors.int2rgb(entry.dxf.true_color)
            return (int(c[0]), int(c[1]), int(c[2]))
        aci = abs(int(entry.dxf.get("color", 7)))
        if 1 <= aci <= 255:
            return _rgb_of_aci(aci)
    return (0, 0, 0)


def _own_color(entity, inherited):
    """Colour an entity sets for itself: an RGB tuple, or None for BYLAYER.
    ``inherited`` is what a BYBLOCK entity takes from its INSERT."""
    from ezdxf import colors

    d = entity.dxf
    if d.hasattr("true_color"):
        c = colors.int2rgb(d.true_color)
        return (int(c[0]), int(c[1]), int(c[2]))
    aci = int(d.get("color", 256))
    if aci == 0:
        return inherited
    if 1 <= aci <= 255:
        return _rgb_of_aci(aci)
    return None


def _xy(v) -> np.ndarray:
    return np.array([v.x, v.y], dtype=np.float64)


def _path_to_subpaths(path, closed_rule: str) -> list[Subpath]:
    """Convert an ezdxf Path to Subpaths (drawing units, y still up).

    ``closed_rule`` is "never" (an open entity such as LINE or ARC) or "path"
    (closed when the path ends where it began).
    """
    out: list[Subpath] = []
    for sp in path.sub_paths():
        cmds = list(sp)
        if not cmds:
            continue
        start = _xy(sp.start)
        curved = any(type(c).__name__ != "LineTo" for c in cmds)
        pts = [start]
        cur = start
        for cmd in cmds:
            kind = type(cmd).__name__
            end = _xy(cmd.end)
            if kind == "LineTo":
                if curved:  # a straight segment written as a cubic
                    pts.extend([cur + (end - cur) / 3.0, cur + (end - cur) * (2.0 / 3.0)])
            elif kind == "Curve3To":  # quadratic -> cubic (degree elevation)
                ctrl = _xy(cmd.ctrl)
                pts.extend([cur + (ctrl - cur) * (2.0 / 3.0), end + (ctrl - end) * (2.0 / 3.0)])
            elif kind == "Curve4To":
                pts.extend([_xy(cmd.ctrl1), _xy(cmd.ctrl2)])
            else:
                continue
            pts.append(end)
            cur = end
        arr = np.array(pts)
        gap = float(np.hypot(*(arr[-1] - arr[0])))
        closed = closed_rule != "never" and gap <= _CLOSE_TOL
        if curved:
            if closed:
                arr[-1] = arr[0]
            out.append(Subpath(arr, closed=closed, curved=True))
            continue
        if closed and len(arr) >= 3:
            arr = arr[:-1]
        else:
            closed = False
        if len(arr) == 2 and gap == 0.0:
            continue  # a zero-length line draws nothing
        out.append(Subpath(arr, closed=closed, curved=False))
    return out


def _spline_subpaths(entity) -> list[Subpath]:
    """A clamped non-rational cubic spline is exactly a chain of Beziers, taken
    in its own order (ezdxf's make_path traverses a closed spline backwards).
    Anything else goes through ezdxf's approximation."""
    from ezdxf import path as ezpath

    tool = entity.construction_tool()
    if tool.degree == 3 and not tool.is_rational and tool.is_clamped:
        segments = [[_xy(p) for p in seg] for seg in tool.bezier_decomposition()]
        if segments:
            pts = list(segments[0])
            for seg in segments[1:]:
                pts.extend(seg[1:])
            arr = np.array(pts)
            closed = float(np.hypot(*(arr[-1] - arr[0]))) <= _CLOSE_TOL
            if closed:
                arr[-1] = arr[0]
            return [Subpath(arr, closed=closed, curved=True)]
    return _path_to_subpaths(ezpath.make_path(entity), "path")


def _entity_subpaths(entity) -> list[Subpath]:
    """Subpaths for one entity, or raises TypeError for an unsupported kind."""
    from ezdxf import path as ezpath

    kind = entity.dxftype()
    if kind == "LINE":
        return _path_to_subpaths(ezpath.make_path(entity), "never")
    if kind == "ARC":
        # 45 degree Bezier pieces keep the radial error near 4e-6 of the radius
        sweep = (float(entity.dxf.end_angle) - float(entity.dxf.start_angle)) % 360.0
        pieces = max(1, int(np.ceil(sweep / 45.0 - 1e-9)))
        return _path_to_subpaths(ezpath.make_path(entity, segments=pieces), "never")
    if kind in ("CIRCLE", "ELLIPSE"):
        return _path_to_subpaths(ezpath.make_path(entity, segments=8), "path")
    if kind == "SPLINE":
        return _spline_subpaths(entity)
    if kind in ("LWPOLYLINE", "POLYLINE"):
        if kind == "POLYLINE" and (entity.is_polygon_mesh or entity.is_poly_face_mesh):
            raise TypeError("mesh")
        path = ezpath.make_path(entity)
        closed = bool(entity.is_closed)
        subs = _path_to_subpaths(path, "path" if closed else "never")
        return subs
    if kind == "HATCH":
        out: list[Subpath] = []
        for path in ezpath.from_hatch(entity):
            out.extend(_path_to_subpaths(path, "path"))
        return out
    raise TypeError(kind)


def read_dxf(path: str | os.PathLike, default_unit: str = "mm") -> Document:
    """Read a DXF file. ``default_unit`` is one of "mm", "cm", "m", "in", "ft".
    Raises importers.VectorReadError for a missing or unreadable file, or one
    with no convertible geometry."""
    import ezdxf
    from ezdxf import recover

    unit_key = str(default_unit).strip().lower()
    if unit_key not in _DEFAULT_UNITS:
        raise ValueError(
            f"default_unit must be one of {', '.join(_DEFAULT_UNITS)}, got {default_unit!r}"
        )

    source = Path(path)
    if not source.is_file():
        raise VectorReadError(f"DXF file not found: {source}")
    try:
        try:
            dxf = ezdxf.readfile(str(source))
        except ezdxf.DXFStructureError:
            dxf, _auditor = recover.readfile(str(source))
    except (OSError, ezdxf.DXFError) as exc:
        raise VectorReadError(f"cannot read {source.name} as DXF: {exc}") from exc
    except Exception as exc:  # malformed content ezdxf did not classify
        raise VectorReadError(f"cannot read {source.name} as DXF: {exc}") from exc

    code = int(dxf.header.get("$INSUNITS", 0) or 0)
    if code in _INSUNITS:
        unit, factor = _INSUNITS[code]
        assumed = False
    else:
        unit, factor = unit_key, _DEFAULT_UNITS[unit_key]
        assumed = True

    skipped: dict[str, int] = {}
    # (layer name, colour or None) -> subpaths, in first-appearance order
    groups: dict[tuple[str, tuple | None], list[Subpath]] = {}

    def skip(kind: str) -> None:
        skipped[kind] = skipped.get(kind, 0) + 1

    def walk(entities, ctx_layer: str, ctx_color, depth: int) -> None:
        for e in entities:
            kind = e.dxftype()
            layer = e.dxf.get("layer", "0")
            if layer == "0" and ctx_layer is not None:
                layer = ctx_layer
            color = _own_color(e, ctx_color)
            if kind == "INSERT":
                if depth >= _MAX_DEPTH:
                    skip("INSERT")
                    continue
                try:
                    children = list(e.virtual_entities())
                except Exception:
                    skip("INSERT")
                    continue
                walk(children, layer, color, depth + 1)
                continue
            try:
                subs = _entity_subpaths(e)
            except TypeError:
                skip(kind)
                continue
            except Exception:
                skip(kind)
                continue
            if subs:
                groups.setdefault((layer, color), []).extend(subs)

    walk(dxf.modelspace(), None, None, 0)

    if not groups:
        detail = f" (skipped: {skipped})" if skipped else ""
        raise VectorReadError(f"{source.name} contains no convertible geometry{detail}")

    # Bounding box in drawing units, from flattened geometry.
    mins = []
    maxs = []
    for subs in groups.values():
        for s in subs:
            flat = s.flatten(1e-3 / max(factor, 1e-12)) if s.curved else s.points
            mins.append(flat.min(axis=0))
            maxs.append(flat.max(axis=0))
    lo = np.min(mins, axis=0)
    hi = np.max(maxs, axis=0)
    if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise VectorReadError(f"{source.name} contains non-finite coordinates")

    # drawing (x, y up) -> mm page (x right, y down), bbox corner at the origin
    matrix = np.array(
        [[factor, 0.0, -lo[0] * factor], [0.0, -factor, hi[1] * factor], [0.0, 0.0, 1.0]]
    )
    width = float((hi[0] - lo[0]) * factor)
    height = float((hi[1] - lo[1]) * factor)
    width = width if width > 0 else 0.001
    height = height if height > 0 else 0.001

    layers: list[Layer] = []
    for (name, color), subs in groups.items():
        if color is None:
            layer_name = name
            rgb = _layer_color(dxf, name)
        else:
            layer_name = f"{name} #{color[0]:02x}{color[1]:02x}{color[2]:02x}"
            rgb = color
        layers.append(
            Layer(
                name=layer_name,
                color=rgb,
                mode="line",
                subpaths=[s.transformed(matrix) for s in subs],
            )
        )

    return Document(
        width_mm=width,
        height_mm=height,
        layers=layers,
        title=source.stem,
        meta={
            "source": "dxf",
            "unit": unit,
            "unit_assumed": assumed,
            "origin_mm": (float(lo[0] * factor), float(lo[1] * factor)),
            "skipped": skipped,
        },
    )
