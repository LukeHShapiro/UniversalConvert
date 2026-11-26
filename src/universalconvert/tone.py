"""Split a greyscale image into tone bands and trace their boundaries.

Method. Thresholds t_1 < t_2 < ... < t_{N-1} (grey values, 0 = black) split
the image into N bands: band 0 (darkest) is grey < t_1, band k is
t_k <= grey < t_{k+1}, band N-1 (lightest) is grey >= t_{N-1} and is bare
material, never engraved.

For each threshold t, trace the boundary of the region {smoothed grey < t} as
closed contours: iso-contours of the Gaussian-smoothed image (contourpy), with
the image padded by a white border first so that every contour closes,
including regions touching the page edge. Each threshold's contours are
computed, cleaned and simplified exactly ONCE and reused, so two neighbouring
bands share identical boundary geometry and cannot gap or overlap.

Under the even-odd rule (see model.py):
  separate stacking:   band k = contours(t_{k+1}) together with contours(t_k)
                       (band 0 = contours(t_1) alone)
  cumulative stacking: layer k = contours(t_{k+1}) alone, i.e. everything at
                       least as dark as band k

Implementation notes. The image is smoothed with edge replication, then padded
by two pixels: first a copy of the edge pixels, then white. A dark region that
touches the page edge therefore continues one pixel beyond the page, and its
iso-line falls outside the page, where clipping to the page puts it exactly on
the edge. Contours of different thresholds that run along the edge clip to the
same line.
"""

from __future__ import annotations

from typing import Sequence

import contourpy
import numpy as np
from scipy import ndimage

from .curves import fit_bezier, polygon_area, simplify
from .model import Color, Document, Layer, Subpath
from .prep import Prepared
from .settings import BandSettings, ToneSettings

_MIN_GAP = 0.01 + 1e-9
#: With curves, polylines are first reduced by this share of simplify_mm and the
#: Bezier fit gets the rest, so the two together stay inside simplify_mm.
_POLY_SHARE = 0.3
#: Share of simplify_mm actually used (see _contours).
_BUDGET = 0.5


def compute_thresholds(grey: np.ndarray, settings: BandSettings) -> list[float]:
    """The ``levels - 1`` ascending thresholds, each strictly between 0 and 1.

    "even": k / levels for k = 1..levels-1.
    "balanced": quantiles of the image at k / levels, nudged so they stay
    strictly ascending and at least 0.01 apart even on a flat image.
    A list: returned as given.
    """
    n = settings.levels
    spec = settings.thresholds
    if not isinstance(spec, str):
        return [float(v) for v in spec]
    if spec == "even":
        return [k / n for k in range(1, n)]
    if spec != "balanced":
        raise ValueError(f"unknown threshold mode {spec!r}")
    q = np.quantile(np.asarray(grey, dtype=np.float64), [k / n for k in range(1, n)])
    t = [float(v) for v in q]
    t[0] = max(t[0], _MIN_GAP)
    for i in range(1, len(t)):
        t[i] = max(t[i], t[i - 1] + _MIN_GAP)
    t[-1] = min(t[-1], 1.0 - _MIN_GAP)
    for i in range(len(t) - 2, -1, -1):
        t[i] = min(t[i], t[i + 1] - _MIN_GAP)
    return t


def band_tones(thresholds: Sequence[float]) -> list[float]:
    """Representative grey value of each ENGRAVED band, darkest first:
    band 0 -> t_1 / 2, band k -> (t_k + t_{k+1}) / 2. Length len(thresholds)."""
    t = [float(v) for v in thresholds]
    if not t:
        return []
    return [t[0] / 2.0] + [(a + b) / 2.0 for a, b in zip(t[:-1], t[1:])]


def _smoothed_padded(prepared: Prepared, sigma_px: float) -> np.ndarray:
    grey = np.asarray(prepared.grey, dtype=np.float32)
    if sigma_px > 0:
        grey = ndimage.gaussian_filter(grey, sigma_px, mode="nearest")
    grey = np.pad(grey, 1, mode="edge")
    return np.pad(grey, 1, mode="constant", constant_values=1.0)


def _clean_loop(loop: np.ndarray, ppm: float, width_mm: float, height_mm: float):
    """Padded-pixel contour (closing vertex repeated) -> page millimetres,
    clipped, with repeated vertices removed. Returns None if degenerate."""
    p = loop[:-1] if np.array_equal(loop[0], loop[-1]) else loop
    p = (p - 1.5) / ppm
    np.clip(p[:, 0], 0.0, width_mm, out=p[:, 0])
    np.clip(p[:, 1], 0.0, height_mm, out=p[:, 1])
    if len(p) > 1:
        keep = np.ones(len(p), dtype=bool)
        keep[1:] = np.any(p[1:] != p[:-1], axis=1)
        p = p[keep]
        if len(p) > 1 and np.array_equal(p[0], p[-1]):
            p = p[:-1]
    return p if len(p) >= 3 else None


def _contours(
    prepared: Prepared, thresholds: Sequence[float], settings: BandSettings, curves: bool
) -> list[list[Subpath]]:
    ppm = prepared.px_per_mm
    z = _smoothed_padded(prepared, settings.smooth_mm * ppm)
    gen = contourpy.contour_generator(z=z, line_type=contourpy.LineType.Separate)
    # Spend only part of the allowance: the tolerance is a ceiling on any single
    # edge's movement, and thin bands (two edges close together) are sensitive
    # to the average error, so stay well inside it.
    tol = settings.simplify_mm * _BUDGET
    curves = curves and tol > 0
    poly_tol = tol * _POLY_SHARE if curves else tol
    fit_tol = tol - poly_tol
    out: list[list[Subpath]] = []
    for t in thresholds:
        subs: list[Subpath] = []
        for loop in gen.lines(float(t)):
            p = _clean_loop(np.asarray(loop, dtype=np.float64), ppm, prepared.width_mm, prepared.height_mm)
            if p is None:
                continue
            area = polygon_area(p)
            if area < settings.min_area_mm2 or area <= 0.0:
                continue
            p = simplify(p, poly_tol, closed=True)
            if len(p) < 3:
                continue
            if curves:
                sub = fit_bezier(p, max(fit_tol, 1e-6), closed=True)
                np.clip(sub.points[:, 0], 0.0, prepared.width_mm, out=sub.points[:, 0])
                np.clip(sub.points[:, 1], 0.0, prepared.height_mm, out=sub.points[:, 1])
                subs.append(sub)
            else:
                subs.append(Subpath(p, closed=True, curved=False))
        out.append(subs)
    return out


def threshold_contours(prepared: Prepared, thresholds: Sequence[float], settings: BandSettings) -> list[list[Subpath]]:
    """For each threshold, the closed polyline Subpaths (millimetres, page
    coordinates) bounding {smoothed grey < threshold}.

    Smoothing is a Gaussian of sigma ``settings.smooth_mm``. Contours whose
    enclosed area is below ``settings.min_area_mm2`` are dropped (this removes
    specks and pinholes alike, since a hole is just another contour). Each
    contour is simplified to within ``settings.simplify_mm`` and must keep at
    least 3 vertices. Coordinates are clipped to the page.
    """
    return _contours(prepared, thresholds, settings, curves=False)


def band_regions(contours: Sequence[Sequence[Subpath]], stacking: str) -> list[list[Subpath]]:
    """Combine per-threshold contours into per-band subpath lists, darkest
    band first, following the module docstring. Length len(contours)."""
    if stacking not in ("separate", "cumulative"):
        raise ValueError(f"stacking must be 'separate' or 'cumulative', got {stacking!r}")
    out: list[list[Subpath]] = []
    for k, subs in enumerate(contours):
        if stacking == "separate" and k > 0:
            out.append(_xor_cancel(list(subs), list(contours[k - 1])))
        else:
            out.append(list(subs))
    return out


def _loop_key(sub: Subpath) -> bytes:
    pts = sub.points
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    return pts[order].tobytes()


def _xor_cancel(upper: list[Subpath], lower: list[Subpath]) -> list[Subpath]:
    """Concatenate two contour lists, dropping a loop that appears in both: two
    identical loops cancel under the even-odd rule, and would otherwise be
    exported as a pair of overlapping outlines. This only happens when a whole
    region fills the page (every threshold traces the same page rectangle)."""
    seen: dict[bytes, int] = {}
    for i, s in enumerate(lower):
        seen.setdefault(_loop_key(s), i)
    drop_lower: set[int] = set()
    kept_upper: list[Subpath] = []
    for s in upper:
        i = seen.pop(_loop_key(s), None)
        if i is None:
            kept_upper.append(s)
        else:
            drop_lower.add(i)
    return kept_upper + [s for i, s in enumerate(lower) if i not in drop_lower]


def trace_tones(prepared: Prepared, settings: ToneSettings, colors: Sequence[Color]) -> Document:
    """Tone-layer document: one "fill" Layer per engraved band.

    Layers are ordered LIGHTEST band first, darkest last, and ``colors`` is
    given in that same order (see palette.layer_colors). Bands with no
    geometry still get an (empty) layer, so layer k always means band k.
    When ``settings.curves`` is true each contour is converted with
    curves.fit_bezier, fitted once per threshold so shared boundaries stay
    identical.

    Each layer: name "Tone {i} of {n} - {p}% dark" (i = 1 for the lightest
    engraved band), meta {"kind": "tone", "band": band index (0 = darkest),
    "tone": representative grey value, "stacking": ...}.
    Document.meta: {"mode": "tone", "thresholds": [...], "levels": N}.
    """
    thresholds = compute_thresholds(prepared.grey, settings)
    n = len(thresholds)
    if len(colors) < n:
        raise ValueError(f"{n} layers need {n} colours, got {len(colors)}")
    contours = _contours(prepared, thresholds, settings, curves=bool(settings.curves))
    regions = band_regions(contours, settings.stacking)
    tones = band_tones(thresholds)
    layers: list[Layer] = []
    for i in range(1, n + 1):  # i = 1 is the lightest engraved band
        band = n - i
        tone = tones[band]
        layers.append(
            Layer(
                name=f"Tone {i} of {n} - {int(round((1.0 - tone) * 100))}% dark",
                color=colors[i - 1],
                mode="fill",
                subpaths=regions[band],
                meta={"kind": "tone", "band": band, "tone": tone, "stacking": settings.stacking},
            )
        )
    return Document(
        width_mm=prepared.width_mm,
        height_mm=prepared.height_mm,
        layers=layers,
        meta={"mode": "tone", "thresholds": list(thresholds), "levels": n + 1},
    )
