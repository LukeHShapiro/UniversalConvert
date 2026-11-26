"""Geometry model shared by every tracer, importer and exporter.

Everything that produces vectors (tone tracing, hatching, outline tracing, the
DXF and SVG importers) builds a :class:`Document`. Everything that writes
vectors (SVG, DXF, PDF, and any future laser-software project format) reads a
:class:`Document`. Adding an output format therefore means adding one exporter
and touching nothing else.

Conventions
-----------
* Units are millimetres.
* The origin is the top-left corner of the document, x to the right and y
  DOWNWARDS (the SVG convention). Exporters whose format is y-up (DXF, PDF)
  flip on the way out; importers flip on the way in.
* A :class:`Layer` in ``fill`` mode is a set of closed subpaths interpreted
  with the EVEN-ODD rule: a point is inside the layer when it is enclosed by an
  odd number of subpaths. Holes are therefore just further subpaths, and no
  winding direction is significant.
* A :class:`Layer` in ``line`` mode is a set of strokes (open or closed).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator, Literal

import numpy as np

LayerMode = Literal["fill", "line"]
Color = tuple[int, int, int]


def _as_points(points) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"points must have shape (n, 2), got {arr.shape}")
    return arr


@dataclass
class Subpath:
    """One continuous run of geometry.

    ``points`` has two meanings, selected by ``curved``:

    * ``curved=False``: a polyline. ``points`` are its vertices, shape (n, 2),
      n >= 2. If ``closed`` the last vertex connects back to the first; the
      first vertex is NOT repeated at the end.
    * ``curved=True``: a chain of cubic Bezier segments. ``points`` has shape
      (3k + 1, 2): anchor, control, control, anchor, control, control, anchor...
      If ``closed`` the chain's last anchor must equal its first anchor.
    """

    points: np.ndarray
    closed: bool = False
    curved: bool = False

    def __post_init__(self) -> None:
        self.points = _as_points(self.points)
        n = len(self.points)
        if self.curved:
            if n < 4 or (n - 1) % 3 != 0:
                raise ValueError(
                    f"a Bezier chain needs 3k+1 points with k >= 1, got {n}"
                )
        elif n < 2:
            raise ValueError(f"a polyline needs at least 2 points, got {n}")

    # -- basic facts ---------------------------------------------------

    @property
    def segment_count(self) -> int:
        n = len(self.points)
        if self.curved:
            return (n - 1) // 3
        return n if self.closed else n - 1

    @property
    def node_count(self) -> int:
        """Number of on-curve nodes, the figure laser software chokes on."""
        n = len(self.points)
        if self.curved:
            k = (n - 1) // 3
            return k if self.closed else k + 1
        return n

    def is_finite(self) -> bool:
        return bool(np.isfinite(self.points).all())

    def bbox(self) -> tuple[float, float, float, float]:
        """(min_x, min_y, max_x, max_y).

        For a Bezier chain this is the box of the control polygon, which always
        contains the curve.
        """
        mn = self.points.min(axis=0)
        mx = self.points.max(axis=0)
        return float(mn[0]), float(mn[1]), float(mx[0]), float(mx[1])

    # -- conversions ---------------------------------------------------

    def flatten(self, tolerance: float = 0.01) -> np.ndarray:
        """Vertices of a polyline within ``tolerance`` mm of this subpath.

        For a closed subpath the first vertex is not repeated at the end.
        """
        if not self.curved:
            return self.points
        pts = self.points
        k = (len(pts) - 1) // 3
        out: list[np.ndarray] = [pts[:1]]
        for i in range(k):
            p0, p1, p2, p3 = pts[3 * i : 3 * i + 4]
            out.append(_flatten_cubic(p0, p1, p2, p3, tolerance)[1:])
        flat = np.concatenate(out, axis=0)
        if self.closed and len(flat) > 1 and np.allclose(flat[0], flat[-1]):
            flat = flat[:-1]
        return flat

    def as_polyline(self, tolerance: float = 0.01) -> "Subpath":
        if not self.curved:
            return self
        flat = self.flatten(tolerance)
        if len(flat) < 2:
            flat = np.vstack([self.points[0], self.points[-1]])
        return Subpath(flat, closed=self.closed, curved=False)

    def length(self, tolerance: float = 0.01) -> float:
        flat = self.flatten(tolerance)
        if self.closed:
            flat = np.vstack([flat, flat[:1]])
        d = np.diff(flat, axis=0)
        return float(np.hypot(d[:, 0], d[:, 1]).sum())

    def signed_area(self, tolerance: float = 0.01) -> float:
        """Shoelace area in mm^2. The sign depends on winding and carries no
        meaning under the even-odd rule; use ``abs`` for size tests."""
        flat = self.flatten(tolerance)
        if len(flat) < 3:
            return 0.0
        x = flat[:, 0]
        y = flat[:, 1]
        return float(0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    def transformed(self, matrix) -> "Subpath":
        """Apply a 2x3 or 3x3 affine matrix (row-major, acting on column
        vectors: ``[x', y'] = M[:2, :2] @ [x, y] + M[:2, 2]``)."""
        m = np.asarray(matrix, dtype=np.float64)
        if m.shape not in ((2, 3), (3, 3)):
            raise ValueError(f"matrix must be 2x3 or 3x3, got {m.shape}")
        pts = self.points @ m[:2, :2].T + m[:2, 2]
        return Subpath(pts, closed=self.closed, curved=self.curved)

    def reversed(self) -> "Subpath":
        return Subpath(self.points[::-1].copy(), closed=self.closed, curved=self.curved)


def _flatten_cubic(p0, p1, p2, p3, tolerance: float) -> np.ndarray:
    """Sample one cubic so the chord error stays under ``tolerance``.

    Uses the standard bound for a degree-3 curve split into n equal parameter
    steps: error <= (3 * 2 / 8) * M / n^2, where M is the largest second
    difference of the control points.
    """
    tolerance = max(float(tolerance), 1e-9)
    d1 = p0 - 2.0 * p1 + p2
    d2 = p1 - 2.0 * p2 + p3
    m = max(float(np.hypot(d1[0], d1[1])), float(np.hypot(d2[0], d2[1])))
    n = int(np.ceil(np.sqrt(0.75 * m / tolerance))) if m > 0 else 1
    n = max(1, min(n, 10_000))
    t = np.linspace(0.0, 1.0, n + 1)[:, None]
    mt = 1.0 - t
    return (
        mt**3 * p0
        + 3.0 * mt**2 * t * p1
        + 3.0 * mt * t**2 * p2
        + t**3 * p3
    )


@dataclass
class Layer:
    """A group of geometry that the laser software should treat as one
    operation with one speed and power.

    ``color`` is the colour written to the file. Laser software separates
    operations by colour, so it must be distinct per layer. ``meta`` carries
    facts about how the layer was made (for example ``{"tone": 0.42}``); it is
    written to sidecar files and is never needed to interpret the geometry.
    """

    name: str
    color: Color
    mode: LayerMode = "fill"
    subpaths: list[Subpath] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in ("fill", "line"):
            raise ValueError(f"mode must be 'fill' or 'line', got {self.mode!r}")
        c = tuple(int(v) for v in self.color)
        if len(c) != 3 or any(v < 0 or v > 255 for v in c):
            raise ValueError(f"color must be three integers 0-255, got {self.color!r}")
        self.color = c  # type: ignore[assignment]

    @property
    def node_count(self) -> int:
        return sum(s.node_count for s in self.subpaths)

    @property
    def is_empty(self) -> bool:
        return not self.subpaths

    def bbox(self) -> tuple[float, float, float, float] | None:
        if not self.subpaths:
            return None
        boxes = np.array([s.bbox() for s in self.subpaths])
        return (
            float(boxes[:, 0].min()),
            float(boxes[:, 1].min()),
            float(boxes[:, 2].max()),
            float(boxes[:, 3].max()),
        )

    def transformed(self, matrix) -> "Layer":
        return Layer(
            name=self.name,
            color=self.color,
            mode=self.mode,
            subpaths=[s.transformed(matrix) for s in self.subpaths],
            meta=dict(self.meta),
        )


@dataclass
class Document:
    """A page of layers with a physical size."""

    width_mm: float
    height_mm: float
    layers: list[Layer] = field(default_factory=list)
    title: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.width_mm = float(self.width_mm)
        self.height_mm = float(self.height_mm)
        if not (self.width_mm > 0 and self.height_mm > 0):
            raise ValueError(
                f"document size must be positive, got {self.width_mm} x {self.height_mm} mm"
            )
        if not (np.isfinite(self.width_mm) and np.isfinite(self.height_mm)):
            raise ValueError("document size must be finite")

    @property
    def node_count(self) -> int:
        return sum(layer.node_count for layer in self.layers)

    def non_empty_layers(self) -> list[Layer]:
        return [layer for layer in self.layers if not layer.is_empty]

    def iter_subpaths(self) -> Iterator[tuple[Layer, Subpath]]:
        for layer in self.layers:
            for sub in layer.subpaths:
                yield layer, sub

    def bbox(self) -> tuple[float, float, float, float] | None:
        boxes = [b for b in (layer.bbox() for layer in self.layers) if b is not None]
        if not boxes:
            return None
        arr = np.array(boxes)
        return (
            float(arr[:, 0].min()),
            float(arr[:, 1].min()),
            float(arr[:, 2].max()),
            float(arr[:, 3].max()),
        )

    def with_layers(self, layers: Iterable[Layer]) -> "Document":
        """A copy of this document holding a different set of layers."""
        return Document(
            width_mm=self.width_mm,
            height_mm=self.height_mm,
            layers=list(layers),
            title=self.title,
            meta=dict(self.meta),
        )

    def problems(self, distinct_colors: bool = True) -> list[str]:
        """Human-readable defects that would make an export wrong.

        An empty list means the document is safe to export. Exporters call this
        and refuse to write a file that would silently engrave the wrong thing.

        ``distinct_colors`` demands one colour per layer, which engraving output
        needs so the laser software can tell layers apart. Plain file conversion
        (a drawing imported from SVG or DXF) passes False, because a drawing may
        legitimately reuse a colour.
        """
        out: list[str] = []
        seen: dict[Color, str] = {}
        for layer in self.layers:
            if layer.is_empty:
                continue
            other = seen.get(layer.color) if distinct_colors else None
            if other is not None:
                out.append(
                    f"layers {other!r} and {layer.name!r} share colour "
                    f"#{layer.color[0]:02x}{layer.color[1]:02x}{layer.color[2]:02x}; "
                    "laser software would merge them into one operation"
                )
            else:
                seen[layer.color] = layer.name
            for i, sub in enumerate(layer.subpaths):
                if not sub.is_finite():
                    out.append(f"layer {layer.name!r} subpath {i} has non-finite coordinates")
                if layer.mode == "fill" and not sub.closed:
                    out.append(
                        f"layer {layer.name!r} subpath {i} is open but the layer is a fill"
                    )
        return out
