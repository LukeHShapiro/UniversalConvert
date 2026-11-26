"""Turn a :class:`~universalconvert.model.Document` back into pixels.

Two jobs:

* previews (what will the engraving roughly look like), and
* verification: rendering traced layers and comparing them with the image they
  were traced from. For that reason this module shares no code with the
  tracers. It implements the even-odd rule directly from its definition.

Pixel convention: pixel (row r, column c) covers the square
``[c, c+1) x [r, r+1)`` and is sampled at its centre ``(c + 0.5, r + 0.5)``.
"""

from __future__ import annotations

from typing import Iterable, Literal, Sequence

import numpy as np
from PIL import Image, ImageDraw

from .model import Document, Layer, Subpath


def raster_size(width_mm: float, height_mm: float, px_per_mm: float) -> tuple[int, int]:
    """(width_px, height_px) for a page at a resolution, never smaller than 1."""
    if not px_per_mm > 0:
        raise ValueError(f"px_per_mm must be positive, got {px_per_mm}")
    return (
        max(1, int(round(width_mm * px_per_mm))),
        max(1, int(round(height_mm * px_per_mm))),
    )


def even_odd_mask(polygons: Iterable[np.ndarray], width: int, height: int) -> np.ndarray:
    """Boolean (height, width) mask of pixel centres inside an odd number of
    the given closed polygons.

    ``polygons`` are (n, 2) arrays of x, y in PIXEL coordinates; each is closed
    implicitly. All polygons are processed together, so cost depends on the
    total boundary length, not on how many polygons there are.

    A pixel centre exactly on an edge follows the half-open rule (an edge owns
    its upper end and not its lower end; a crossing owns pixels at or to the
    right of it), so shapes that share an edge neither overlap nor leave a gap.
    """
    x0s, y0s, x1s, y1s = [], [], [], []
    for poly in polygons:
        p = np.asarray(poly, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3:
            continue
        q = np.roll(p, -1, axis=0)
        x0s.append(p[:, 0])
        y0s.append(p[:, 1])
        x1s.append(q[:, 0])
        y1s.append(q[:, 1])
    if not x0s:
        return np.zeros((height, width), dtype=bool)

    x0 = np.concatenate(x0s)
    y0 = np.concatenate(y0s)
    x1 = np.concatenate(x1s)
    y1 = np.concatenate(y1s)

    keep = (y0 != y1) & np.isfinite(x0) & np.isfinite(x1) & np.isfinite(y0) & np.isfinite(y1)
    x0, y0, x1, y1 = x0[keep], y0[keep], x1[keep], y1[keep]
    swap = y0 > y1
    x0, x1 = np.where(swap, x1, x0), np.where(swap, x0, x1)
    y0, y1 = np.where(swap, y1, y0), np.where(swap, y0, y1)

    # Rows r whose centre r + 0.5 lies in [y0, y1).
    r_start = np.clip(np.ceil(y0 - 0.5), 0, height).astype(np.int64)
    r_end = np.clip(np.ceil(y1 - 0.5), 0, height).astype(np.int64)
    counts = np.maximum(r_end - r_start, 0)
    total = int(counts.sum())
    if total == 0:
        return np.zeros((height, width), dtype=bool)

    edge = np.repeat(np.arange(len(x0)), counts)
    first = np.cumsum(counts) - counts
    rows = r_start[edge] + (np.arange(total) - first[edge])
    yc = rows + 0.5
    t = (yc - y0[edge]) / (y1[edge] - y0[edge])
    xc = x0[edge] + t * (x1[edge] - x0[edge])
    # First column whose centre c + 0.5 is at or to the right of the crossing.
    cols = np.clip(np.ceil(xc - 0.5), 0, width).astype(np.int64)

    stride = width + 1  # one spare column swallows crossings right of the image
    toggles = np.bincount(rows * stride + cols, minlength=height * stride)
    toggles = (toggles & 1).astype(np.uint8).reshape(height, stride)[:, :width]
    return np.bitwise_xor.accumulate(toggles, axis=1).astype(bool)


def _layer_polygons_px(layer: Layer, px_per_mm: float, tolerance_mm: float) -> list[np.ndarray]:
    return [sub.flatten(tolerance_mm) * px_per_mm for sub in layer.subpaths if sub.closed]


def fill_coverage(
    layer: Layer,
    width_mm: float,
    height_mm: float,
    px_per_mm: float,
    supersample: int = 1,
    tolerance_mm: float | None = None,
) -> np.ndarray:
    """Fraction of each pixel covered by a fill layer, float32 in [0, 1],
    shape (height_px, width_px).

    With ``supersample=1`` the values are exactly 0 or 1 (pixel-centre test).
    """
    if supersample < 1:
        raise ValueError("supersample must be >= 1")
    w, h = raster_size(width_mm, height_mm, px_per_mm)
    fine = px_per_mm * supersample
    if tolerance_mm is None:
        tolerance_mm = 0.1 / fine  # a tenth of a sample
    mask = even_odd_mask(
        _layer_polygons_px(layer, fine, tolerance_mm), w * supersample, h * supersample
    )
    if supersample == 1:
        return mask.astype(np.float32)
    return (
        mask.reshape(h, supersample, w, supersample).mean(axis=(1, 3)).astype(np.float32)
    )


def line_coverage(
    layer: Layer,
    width_mm: float,
    height_mm: float,
    px_per_mm: float,
    stroke_mm: float = 0.1,
    supersample: int = 2,
    tolerance_mm: float | None = None,
) -> np.ndarray:
    """Approximate coverage of a line layer drawn with a round pen
    ``stroke_mm`` wide. For previews only."""
    w, h = raster_size(width_mm, height_mm, px_per_mm)
    fine = px_per_mm * supersample
    if tolerance_mm is None:
        tolerance_mm = 0.25 / fine
    img = Image.new("L", (w * supersample, h * supersample), 0)
    draw = ImageDraw.Draw(img)
    pen = max(1, int(round(stroke_mm * fine)))
    for sub in layer.subpaths:
        pts = sub.flatten(tolerance_mm) * fine
        if sub.closed:
            pts = np.vstack([pts, pts[:1]])
        draw.line([tuple(p) for p in pts], fill=255, width=pen, joint="curve")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if supersample == 1:
        return arr
    return arr.reshape(h, supersample, w, supersample).mean(axis=(1, 3))


def render_tone(
    doc: Document,
    px_per_mm: float,
    supersample: int = 2,
    paper: float = 1.0,
    stroke_mm: float = 0.1,
    default_tone: float = 0.0,
) -> np.ndarray:
    """Simulate the engraving as a greyscale image, float32 in [0, 1]
    (0 = black, 1 = white), shape (height_px, width_px).

    Each layer is painted with ``layer.meta["tone"]`` (its intended grey value;
    ``default_tone`` when absent). Layers are painted in document order, so in
    a cumulative document, where darker layers lie on top of lighter ones, the
    darkest layer covering a point wins.
    """
    w, h = raster_size(doc.width_mm, doc.height_mm, px_per_mm)
    canvas = np.full((h, w), float(paper), dtype=np.float32)
    for layer in doc.layers:
        if layer.is_empty:
            continue
        tone = float(layer.meta.get("tone", default_tone))
        if layer.mode == "fill":
            cov = fill_coverage(layer, doc.width_mm, doc.height_mm, px_per_mm, supersample)
        else:
            cov = line_coverage(
                layer, doc.width_mm, doc.height_mm, px_per_mm, stroke_mm, max(2, supersample)
            )
        canvas = canvas * (1.0 - cov) + tone * cov
    return canvas


def render_colors(
    doc: Document,
    px_per_mm: float,
    supersample: int = 2,
    background: Sequence[int] = (255, 255, 255),
    stroke_mm: float = 0.1,
) -> np.ndarray:
    """Render each layer in its own file colour, uint8 (height_px, width_px, 3).
    Shows what the laser software will see."""
    w, h = raster_size(doc.width_mm, doc.height_mm, px_per_mm)
    canvas = np.empty((h, w, 3), dtype=np.float32)
    canvas[:] = np.asarray(background, dtype=np.float32)
    for layer in doc.layers:
        if layer.is_empty:
            continue
        if layer.mode == "fill":
            cov = fill_coverage(layer, doc.width_mm, doc.height_mm, px_per_mm, supersample)
        else:
            cov = line_coverage(
                layer, doc.width_mm, doc.height_mm, px_per_mm, stroke_mm, max(2, supersample)
            )
        color = np.asarray(layer.color, dtype=np.float32)
        canvas = canvas * (1.0 - cov[..., None]) + color * cov[..., None]
    return np.clip(np.rint(canvas), 0, 255).astype(np.uint8)


def to_image(array: np.ndarray, mode: Literal["auto", "L", "RGB"] = "auto") -> Image.Image:
    """Wrap a rendered array as a Pillow image. Float arrays are taken as
    [0, 1] greyscale."""
    arr = np.asarray(array)
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr.astype(np.float64) * 255.0), 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return Image.fromarray(arr, "L") if mode in ("auto", "L") else Image.fromarray(arr, "L").convert(mode)
    return Image.fromarray(arr, "RGB")
