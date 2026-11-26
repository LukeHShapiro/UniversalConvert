"""Parallel hatch lines clipped to a region.

Exact scanline geometry (not rasterisation). Every contour vertex is rotated
once into a frame where the hatch lines are horizontal, each edge is
intersected with the scanlines it spans under a half-open rule
(``v_min <= v_row < v_max``), the crossings of each scanline are sorted and
paired even-odd. Because the rule is half-open and every vertex is rotated
exactly once, a scanline through a vertex counts that vertex once or not at
all (consistently for both edges meeting there) and an edge lying on a scanline
contributes nothing, so no stray or missing segments appear.

Angle convention: ``angle_deg`` is the visual anticlockwise angle from +x as
seen on a page whose y axis points down, so the line direction in page
coordinates is ``(cos a, -sin a)``. Rows lie at ``v = k * spacing`` where
``v`` is the coordinate along the unit normal ``(sin a, cos a)``; ``k = 0``
passes through the page origin.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .model import Subpath


_MIN_LENGTH_MM = 1e-9


def _unit_direction(angle_deg: float) -> tuple[float, float]:
    """(cos, sin) with exact values at multiples of 90 degrees, so axis-aligned
    hatching has no rounding noise."""
    a = float(angle_deg) % 360.0
    for k, (c, s) in enumerate(((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))):
        if a == 90.0 * k:
            return c, s
    r = math.radians(a)
    return math.cos(r), math.sin(r)


def hatch_region(
    contours: Sequence[Subpath],
    spacing_mm: float,
    angle_deg: float = 0.0,
    *,
    inset_mm: float = 0.0,
    min_segment_mm: float = 0.0,
    flatten_mm: float = 0.02,
) -> list[Subpath]:
    """Hatch the region bounded by ``contours`` under the even-odd rule.

    ``contours`` are closed Subpaths in millimetres (curved ones are flattened
    to ``flatten_mm``); open subpaths are ignored. Lines run at ``angle_deg``
    (anticlockwise from +x, in the y-down page frame used by model.py) and
    are ``spacing_mm`` apart, measured perpendicular to the lines. Line
    positions are anchored to the page origin, not to the region, so regions
    hatched separately with the same spacing and angle line up with each other.

    Returns open two-point Subpaths. ``inset_mm`` shortens each segment by that
    much at both ends; segments then shorter than ``min_segment_mm`` (or of
    non-positive length) are dropped. Segments are ordered row by row with
    alternating direction (boustrophedon) to keep idle travel low.
    """
    spacing = float(spacing_mm)
    if not (spacing > 0.0 and math.isfinite(spacing)):
        raise ValueError(f"spacing_mm must be positive and finite, got {spacing_mm!r}")

    polys = []
    for sub in contours:
        if not sub.closed:
            continue
        pts = sub.flatten(flatten_mm)
        if len(pts) >= 3 and np.isfinite(pts).all():
            polys.append(np.asarray(pts, dtype=np.float64))
    if not polys:
        return []

    c, s = _unit_direction(angle_deg)
    # direction d = (c, -s), normal n = (s, c); p = u d + v n
    u0_parts, v0_parts, u1_parts, v1_parts = [], [], [], []
    for p in polys:
        u = p[:, 0] * c - p[:, 1] * s
        v = p[:, 0] * s + p[:, 1] * c
        u0_parts.append(u)
        v0_parts.append(v)
        u1_parts.append(np.roll(u, -1))
        v1_parts.append(np.roll(v, -1))
    eu0 = np.concatenate(u0_parts)
    ev0 = np.concatenate(v0_parts)
    eu1 = np.concatenate(u1_parts)
    ev1 = np.concatenate(v1_parts)

    vlo = np.minimum(ev0, ev1)
    vhi = np.maximum(ev0, ev1)
    # rows k with vlo <= k*spacing < vhi
    k_first = np.ceil(vlo / spacing)
    k_last = np.ceil(vhi / spacing) - 1.0  # inclusive
    counts = (k_last - k_first + 1.0).clip(min=0.0)
    counts[ev0 == ev1] = 0.0
    total = int(counts.sum())
    if total == 0:
        return []

    cnt = counts.astype(np.int64)
    edge_idx = np.repeat(np.arange(len(cnt)), cnt)
    start = np.cumsum(cnt) - cnt
    within = np.arange(total, dtype=np.int64) - np.repeat(start, cnt)
    rows = k_first[edge_idx].astype(np.int64) + within
    vrow = rows * spacing
    a0 = eu0[edge_idx]
    b0 = ev0[edge_idx]
    dv = ev1[edge_idx] - b0
    ucross = a0 + (vrow - b0) * ((eu1[edge_idx] - a0) / dv)

    order = np.lexsort((ucross, rows))
    rows = rows[order]
    ucross = ucross[order]
    # pair consecutive crossings; every row has an even number of them
    n_even = len(rows) - (len(rows) % 2)
    ua = ucross[0:n_even:2]
    ub = ucross[1:n_even:2]
    row_of = rows[0:n_even:2]
    if len(rows) % 2 or not np.array_equal(row_of, rows[1:n_even:2]):
        # an odd count in some row (float disagreement); drop unpaired tail
        # rows safely by pairing within each row separately
        ua, ub, row_of = _pair_per_row(rows, ucross)

    inset = max(float(inset_mm), 0.0)
    ua = ua + inset
    ub = ub - inset
    length = ub - ua
    # Crossings that coincide up to rounding (a zero-area contour, or the
    # touching vertex of a diamond) are not segments.
    keep = length > _MIN_LENGTH_MM
    if min_segment_mm > 0.0:
        keep &= length >= min_segment_mm
    ua, ub, row_of = ua[keep], ub[keep], row_of[keep]
    if len(ua) == 0:
        return []

    # boustrophedon: alternate by rank of the emitted row
    new_row = np.concatenate(([True], row_of[1:] != row_of[:-1]))
    rank = np.cumsum(new_row) - 1
    flip = (rank % 2).astype(bool)
    ustart = np.where(flip, ub, ua)
    uend = np.where(flip, ua, ub)
    if flip.any():
        # within a flipped row the segments must also run right to left
        idx = np.arange(len(ua))
        row_start_idx = np.flatnonzero(new_row)
        row_end_idx = np.append(row_start_idx[1:], len(ua))
        perm = idx.copy()
        for r0, r1 in zip(row_start_idx, row_end_idx):
            if flip[r0]:
                perm[r0:r1] = idx[r0:r1][::-1]
        ustart, uend = ustart[perm], uend[perm]
        row_of = row_of[perm]

    vv = row_of * spacing
    x0 = ustart * c + vv * s
    y0 = -ustart * s + vv * c
    x1 = uend * c + vv * s
    y1 = -uend * s + vv * c
    return [
        Subpath(np.array([[a, b], [cc, d]]), closed=False)
        for a, b, cc, d in zip(x0.tolist(), y0.tolist(), x1.tolist(), y1.tolist())
    ]


def _pair_per_row(rows: np.ndarray, ucross: np.ndarray):
    ua, ub, rr = [], [], []
    for r in np.unique(rows):
        u = ucross[rows == r]
        n = len(u) - (len(u) % 2)
        ua.extend(u[0:n:2])
        ub.extend(u[1:n:2])
        rr.extend([r] * (n // 2))
    return np.array(ua), np.array(ub), np.array(rr, dtype=np.int64)


def hatch_length_mm(segments: Sequence[Subpath]) -> float:
    """Total drawn length of hatch segments."""
    return float(sum(sub.length() for sub in segments))


def travel_length_mm(segments: Sequence[Subpath]) -> float:
    """Total pen-up travel between consecutive segments, in their given order."""
    if len(segments) < 2:
        return 0.0
    ends = np.array([sub.points[-1] for sub in segments[:-1]])
    starts = np.array([sub.points[0] for sub in segments[1:]])
    d = starts - ends
    return float(np.hypot(d[:, 0], d[:, 1]).sum())
