"""Clean lines: the main subject only, as its outline, the outlines of its
features and its main lines. No shading. This is the default trace.

What it does:

1. Subject. ``subject.subject_mask(rgb)`` when ``settings.subject_only`` and
   the subject finder is available; otherwise the whole page counts as the
   subject and Document.meta["subject_note"] says why in a plain sentence.
   If the finder returns an empty mask, also fall back to the whole page with
   a note.
2. Outline (``settings.outline``): the subject mask's boundary as smooth
   closed curves (tone.threshold_contours on the mask with a 0.35 mm blur,
   then curves.fit_beziers_fast). Pieces under 20 mm2 are ignored. When the
   whole page is the subject there is no outline. If a subject was found but
   no piece of its outline is big enough to draw, it is treated as not found:
   the whole picture is traced and the note says "The main subject found was
   too small to draw, so the whole picture was traced." (A result is only
   empty for a blank picture.)
3. Features (``settings.features``). Candidates are the areas inside the
   subject (2 px in from its edge) whose lightly smoothed grey (Gaussian sigma
   0.8 px) is darker than ``settings.feature_darkness``. A candidate is
   drawn only if it is a distinct, crisp-edged thing (a window, an eye, a
   button), not a soft shadow, fur, a wrinkle or food texture:
   * at least ``settings.min_feature_mm2`` in area;
   * contrast: the mean grey of a ring around it (its outline grown by
     0.6 mm, at least 3 px, minus its outline grown by 1 px, limited to the
     subject) is at least 0.22 above the mean grey inside it;
   * sharp edge: on at least half of its boundary pixels the grey changes by
     at least 0.08 per pixel (Sobel, grey smoothed with sigma 1 px);
   * solid: its area is at least 0.45 of its convex hull's area.
   If the candidates together cover more than 40 % of the subject, the subject
   is simply dark: a threshold a little darker than the subject's own (median)
   grey is used instead (never above ``settings.feature_darkness``) and the
   candidates are formed again, once. At most 40 features, largest first. They are drawn as smooth
   closed curves. PLUS small closed shapes the line finder drew well inside
   the subject (a stroke whose ends meet within 0.8 mm, 3 to 14 mm long, at
   least 90 % inside the subject eroded by 3 px): portholes, vents. One is
   kept only if its inside differs from a ring around it by at least 0.12 in
   mean grey (darker or lighter) and its area is at least 0.7 of its convex
   hull's area; at most 30, largest first. With ``settings.fill_features`` the
   layer is a "fill" layer, otherwise a "line" layer.
4. Main lines (``settings.detail`` > 0): strokes from
   linedraw.trace_line_drawing, keeping those at least 70 % inside the
   subject dilated by 3 px, and of those only the parts on the subject (a
   stroke that follows the subject's edge and then runs off along a horizon
   is cut where it leaves; a stray of under 1 mm outside is left alone, and
   a cut piece shorter than half ``settings.min_length_mm`` is dropped);
   then, longest first, dropping any stroke of which
   60 % or more lies within ``settings.merge_doubles_mm`` of strokes already
   kept; then tidying: a stroke straying less than ``settings.straighten_mm``
   from its chord becomes a straight two-point line, any other is smoothed
   along its length and fitted with curves.fit_bezier to
   ``settings.simplify_mm``. Strokes are ordered to keep idle travel low.

If nothing at all would be drawn (no outline, no feature, no main line) the
line finder is asked again for fainter and then shorter lines (detail at least
0.6, then 1.0, then 1.0 with half the minimum length), so that a picture with
content is not returned blank.

Speed: when a subject is found, the line finder (for both the small closed
shapes and the main lines) only looks at the part of the picture around the
subject: its bounding box grown by 3 mm on each side, clipped to the page. The
strokes are moved back to page coordinates. The neural edge map is cached by
the line finder on the picture's pixels, so the two runs share one reading of
the cropped picture. With no subject the whole page is used.

Four things beyond the prototype this was ported from, each found by looking
at real output or by a test:

* A main line that only retraces the drawn outline or a drawn feature is
  dropped (the line finder always draws the subject's silhouette and its
  windows too, which would be drawn twice), and a small closed shape the line
  finder found on top of a dark feature that is already drawn is not drawn
  again.
* A stroke that is both sides of a thin line (a closed sliver, or one that
  runs down one side and back up the other, as the line finder draws a rail
  or cable) becomes the line down its middle (unless merge_doubles_mm is 0).
* The chord test for "straight" also requires the stroke not to double back;
  the prototype turned such a stroke into a short wrong line.
* Smoothing a closed shape keeps its length: plain smoothing shrinks a small
  porthole by a third.

Document: layers in this order, each present only when it has geometry or its
option is on: "Main lines" (line), "Features" (line or fill), "Outline"
(line), coloured with the three ``colors`` given (in that order). Layer meta
{"kind": "clean", "part": "lines" | "features" | "outline"}; a filled
features layer also has "tone": 0.08. Document.meta {"mode": "clean",
"subject": "found" | "whole page", "strokes": count of main lines,
"features": count}, plus "subject_note" and the line finder's "engine" /
"engine_note" when present.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.draw import polygon
from skimage.morphology import convex_hull_image, disk

from . import curves, subject, tone
from .linedraw import _order, trace_line_drawing
from .model import Color, Document, Layer, Subpath
from .prep import Prepared
from .settings import BandSettings, CleanSettings, LineSettings

# Outline: blur of the subject mask, smallest piece, and curve tolerance.
_OUTLINE_BLUR_MM = 0.35
_OUTLINE_MIN_AREA_MM2 = 20.0
_OUTLINE_TOL_MM = 0.1
# Features: blur of the dark-area mask and curve tolerance.
_FEATURE_BLUR_MM = 0.2
_FEATURE_TOL_MM = 0.08
_FEATURE_SIGMA_PX = 0.8
_FEATURE_EDGE_PX = 2
# Small closed shapes from the line finder (portholes, vents).
_SMALL_DETAIL = 0.5
_SMALL_MIN_LENGTH_MM = 3.0
_SMALL_MAX_LENGTH_MM = 14.0
_SMALL_CLOSE_MM = 0.8
_SMALL_INSIDE = 0.9
_SMALL_CORE_PX = 3
# Main lines.
_NEAR_PX = 3
_NEAR_INSIDE = 0.7
_DOUBLE_SHARE = 0.6
_STEP_MM = 0.25
#: A main line may stray outside the subject for this long without being cut.
_OUTSIDE_GAP_MM = 1.0
#: A thin line's centre line stops this far short of each end of the bar.
_CAP_MM = 0.5
#: Gap used against the drawn outline and features when merge_doubles_mm is 0.
_RETRACE_GAP_MM = 0.6
#: How much a filled features layer burns (0 = black).
_FILL_TONE = 0.08
#: The line finder only looks at the subject's box grown by this much.
_BOX_GROW_MM = 3.0
_TOO_SMALL_NOTE = "The main subject found was too small to draw, so the whole picture was traced."
# Which dark areas are worth drawing as features (see the module docstring).
_RING_MM = 0.6               # ring around an area (at least 3 px) its surroundings are measured in
_EDGE_SIGMA_PX = 1.0         # smoothing before measuring how sharp an edge is
_EDGE_REACH_PX = 2           # the slope is the steepest within this many pixels of the boundary
_MIN_CONTRAST = 0.22         # ring grey minus inside grey
_MIN_GRADIENT = 0.08         # grey levels per pixel at the boundary ...
_SHARP_SHARE_OF_STEP = 0.25     # ... or this share of the area's own contrast, if that is less
_MIN_SHARP_SHARE = 0.5       # ... on at least this share of it
_MIN_SOLID = 0.45            # area / convex-hull area
_DARK_SUBJECT_SHARE = 0.4    # candidates covering more of the subject than this: it is a dark subject
_MAX_FEATURES = 40
_SMALL_CONTRAST = 0.12       # small closed shapes: inside vs ring, darker or lighter
_SMALL_SOLID = 0.7
_MAX_SMALL = 30


# ----------------------------------------------------------------- geometry


def _length(p: np.ndarray, closed: bool = False) -> float:
    q = np.vstack([p, p[:1]]) if closed else p
    return float(np.hypot(*np.diff(q, axis=0).T).sum())


def _resample(p: np.ndarray, step: float, closed: bool = False) -> np.ndarray:
    """Points ``step`` apart along the path (a closed ring comes back without
    its repeated first point)."""
    q = np.vstack([p, p[:1]]) if closed else p
    seg = np.hypot(*np.diff(q, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total <= 0.0:
        return p[:1] if closed else p[[0, -1]]
    n = max(int(total / step) + 1, 3 if closed else 2)
    grid = np.linspace(0.0, total, n + 1 if closed else n)
    out = np.column_stack([np.interp(grid, s, q[:, 0]), np.interp(grid, s, q[:, 1])])
    return out[:-1] if closed else out


def _inside(p: np.ndarray, mask: np.ndarray, ppm: float) -> float:
    """Share of the points of ``p`` (mm) that fall on True pixels of ``mask``."""
    h, w = mask.shape
    x = np.clip((p[:, 0] * ppm).astype(int), 0, w - 1)
    y = np.clip((p[:, 1] * ppm).astype(int), 0, h - 1)
    return float(mask[y, x].mean())


def _cut_to_subject(p: np.ndarray, closed: bool, near: np.ndarray, ppm: float,
                    min_length_mm: float) -> list[tuple[np.ndarray, bool]]:
    """The parts of a stroke that lie on the subject (``near``: the subject a
    little dilated). A stroke wholly on it comes back unchanged. Otherwise it
    is cut wherever it leaves the subject for more than ``_OUTSIDE_GAP_MM``,
    and each remaining piece at least ``min_length_mm`` long comes back as an
    open line."""
    q = _resample(p, _STEP_MM, closed)
    h, w = near.shape
    on = near[np.clip((q[:, 1] * ppm).astype(int), 0, h - 1), np.clip((q[:, 0] * ppm).astype(int), 0, w - 1)]
    if on.all():
        return [(p, closed)]
    if not on.any():
        return []
    if closed:  # start the ring at a point off the subject, then treat it as an open line
        start = int(np.argmin(on))
        q, on = np.roll(q, -start, axis=0), np.roll(on, -start)
    # runs of samples on / off the subject
    edges = np.flatnonzero(np.diff(on.astype(np.int8))) + 1
    starts = np.concatenate([[0], edges])
    ends = np.concatenate([edges, [len(on)]])
    gap = _OUTSIDE_GAP_MM / _STEP_MM
    keep = on.copy()
    for a, b in zip(starts, ends):
        # a short stray off the subject, with the subject on both sides, stays
        if not on[a] and a > 0 and b < len(on) and (b - a) <= gap:
            keep[a:b] = True
    edges = np.flatnonzero(np.diff(keep.astype(np.int8))) + 1
    starts = np.concatenate([[0], edges])
    ends = np.concatenate([edges, [len(keep)]])
    pieces = []
    for a, b in zip(starts, ends):
        if keep[a] and b - a >= 2 and _length(q[a:b]) >= min_length_mm:
            pieces.append((q[a:b].copy(), False))
    return pieces


def _clip(sub: Subpath, w_mm: float, h_mm: float) -> Subpath:
    np.clip(sub.points[:, 0], 0.0, w_mm, out=sub.points[:, 0])
    np.clip(sub.points[:, 1], 0.0, h_mm, out=sub.points[:, 1])
    return sub


def _shapes(mask: np.ndarray, prepared: Prepared, blur_mm: float, min_area_mm2: float, tol: float) -> list[Subpath]:
    """Smooth closed curves around the True areas of ``mask``."""
    if not mask.any():
        return []
    bands = BandSettings(
        levels=2, thresholds=[0.5], smoothing="blur", smooth_mm=blur_mm, min_feature_mm=0.0,
        min_area_mm2=min_area_mm2, simplify_mm=tol,
    )
    grey = np.where(mask, 0.0, 1.0).astype(np.float32)
    flat = Prepared(grey, prepared.width_mm, prepared.height_mm, prepared.px_per_mm)
    polys = tone.threshold_contours(flat, [0.5], bands)[0]
    if not polys:
        return []
    subs = curves.fit_beziers_fast([p.points for p in polys], tol, closed=True)
    return [_clip(s, prepared.width_mm, prepared.height_mm) for s in subs]


def _drop_doubles(strokes: list[tuple[np.ndarray, bool]], gap_mm: float, seed: list[np.ndarray]):
    """Longest first; a stroke with 60 % or more of its length within
    ``gap_mm`` of what is already kept (or of ``seed``) is dropped."""
    pts = [_resample(q, _STEP_MM) for q in seed]
    tree = cKDTree(np.vstack(pts)) if pts else None
    kept: list[tuple[np.ndarray, bool]] = []
    for p, closed in sorted(strokes, key=lambda s: _length(s[0], s[1]), reverse=True):
        q = _resample(p, _STEP_MM, closed)
        if tree is not None and (tree.query(q, k=1)[0] < gap_mm).mean() >= _DOUBLE_SHARE:
            continue
        kept.append((p, closed))
        pts.append(q)
        tree = cKDTree(np.vstack(pts))
    return kept


def _smooth_ring(p: np.ndarray, step_mm: float, sigma_samples: float) -> np.ndarray:
    """A closed path resampled every ``step_mm`` and smoothed along its length.
    Smoothing pulls a ring in towards its middle (a small one by a third), so
    it is scaled back about its centre to the length it had."""
    ring = _resample(p, step_mm, closed=True)
    smooth = ndimage.gaussian_filter1d(ring, sigma_samples, axis=0, mode="wrap")
    before, after = _length(ring, True), _length(smooth, True)
    if after > 1e-9:
        centre = smooth.mean(axis=0)
        smooth = centre + (smooth - centre) * (before / after)
    return smooth


def _thin_centre_line(p: np.ndarray, closed: bool, gap_mm: float) -> np.ndarray | None:
    """When a stroke is both sides of a thin bar (a closed sliver, or a stroke
    that runs down one side of a line and back up the other, as the line
    finder draws a rail or a cable), the line down its middle; otherwise None.
    Thin means the sliver is narrower than ``gap_mm`` and the stroke is at
    least 1.6 times as long as the bar it covers."""
    q = _resample(p, _STEP_MM, closed)
    if len(q) < 8:
        return None
    centre = q.mean(axis=0)
    axis = np.linalg.svd(q - centre, full_matrices=False)[2][0]
    perp = np.array([-axis[1], axis[0]])
    t = (q - centre) @ axis
    extent = float(t.max() - t.min())
    if extent < 4 * _STEP_MM or _length(q, closed) < 1.6 * extent:
        return None
    if curves.polygon_area(q) / extent >= gap_mm:
        return None
    i, j = sorted((int(np.argmin(t)), int(np.argmax(t))))
    if closed:
        sides = [q[i : j + 1], np.vstack([q[j:], q[: i + 1]])]
    else:
        # a hairpin: one side runs between the ends of the bar, the other continues from there
        k = int(np.argmin(t)) if int(np.argmax(t)) < int(np.argmin(t)) else int(np.argmax(t))
        sides = [q[: k + 1], q[k:]]
    crosses = []
    for side in sides:
        walk = (side - centre) @ axis
        order = np.argsort(walk)
        ts, cs = walk[order], ((side - centre) @ perp)[order]
        # each side must run one way along the bar, or it is not a straight bar
        if len(ts) < 3 or float(np.abs(np.diff(walk)).sum()) > 1.3 * float(ts[-1] - ts[0]):
            return None
        # leave out the end of the bar, where the two sides join round the cap
        inner = (ts > ts[0] + _CAP_MM) & (ts < ts[-1] - _CAP_MM)
        if inner.sum() < 3:
            return None
        crosses.append((ts[inner], cs[inner]))
    grid = np.linspace(min(ts[0] for ts, _ in crosses), max(ts[-1] for ts, _ in crosses), max(int(extent / _STEP_MM), 2))
    mid = np.mean([np.interp(grid, ts, cs) for ts, cs in crosses], axis=0)
    return centre + np.outer(grid, axis) + np.outer(mid, perp)


def _tidy(p: np.ndarray, closed: bool, straighten_mm: float, tol: float, w_mm: float, h_mm: float) -> Subpath:
    """A straight two-point line when the stroke strays less than
    ``straighten_mm`` from its chord (and does not double back on itself),
    otherwise smoothed along its length and fitted with curves."""
    if not closed and straighten_mm > 0:
        a, b = p[0], p[-1]
        chord = b - a
        n = float(np.hypot(*chord))
        if n > 1e-6 and _length(p) < n + 2.0 * straighten_mm:
            dev = np.abs((p[:, 0] - a[0]) * chord[1] - (p[:, 1] - a[1]) * chord[0]) / n
            if float(dev.max()) < straighten_mm:
                return _clip(Subpath(np.array([a, b], dtype=np.float64), closed=False), w_mm, h_mm)
    if closed:
        ring = _smooth_ring(p, 0.2, 4.0)
        fitted = curves.fit_bezier(curves.simplify(ring, tol * 0.4, closed=True), tol, closed=True)
    else:
        sm = ndimage.gaussian_filter1d(_resample(p, 0.2), 4.0, axis=0, mode="nearest")
        sm[0], sm[-1] = p[0], p[-1]
        fitted = curves.fit_bezier(curves.simplify(sm, tol * 0.4, closed=False), tol, closed=False)
    return _clip(fitted, w_mm, h_mm)


def _flat(sub: Subpath) -> np.ndarray:
    return np.asarray(sub.flatten(0.05), dtype=np.float64)


# ------------------------------------------------------------------- stages


def _find_subject(settings: CleanSettings, rgb: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray | None, str | None]:
    """(mask or None for the whole page, plain sentence saying why not)."""
    if not settings.subject_only:
        return None, "The whole picture was traced because 'main subject only' is switched off."
    if rgb.ndim != 3 or rgb.shape[:2] != shape or rgb.dtype != np.uint8:
        return None, "The colour picture does not match the greyscale one, so the whole picture was traced."
    reason = subject.unavailable_reason()
    if reason is not None:
        return None, reason + " The whole picture was traced."
    try:
        mask = subject.subject_mask(rgb)
    except RuntimeError as exc:
        return None, f"{exc} The whole picture was traced."
    if not mask.any():
        return None, "The subject finder found no main subject, so the whole picture was traced."
    return mask, None


def _subject_box(mask: np.ndarray, ppm: float) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) in pixels, x1 and y1 exclusive: the bounding box of the
    True pixels of ``mask`` grown by ``_BOX_GROW_MM`` on each side and clipped
    to the picture."""
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    h, w = mask.shape
    g = int(np.ceil(_BOX_GROW_MM * ppm))
    return (max(int(cols[0]) - g, 0), max(int(rows[0]) - g, 0),
            min(int(cols[-1]) + 1 + g, w), min(int(rows[-1]) + 1 + g, h))


def _line_strokes(prepared: Prepared, rgb: np.ndarray | None, settings: CleanSettings, detail: float,
                  min_length_mm: float, box: tuple[int, int, int, int] | None = None,
                  ) -> tuple[list[tuple[np.ndarray, bool]], dict]:
    """The line finder's strokes as (polyline in mm on the page, closed) and
    its meta. With ``box`` (pixels, see _subject_box) the line finder only
    looks at that part of the picture; its strokes are moved back to page
    coordinates."""
    line = LineSettings(
        engine="auto", detail=detail, min_length_mm=min_length_mm, two_layers=False, curves=False,
        resolution=settings.resolution,
    )
    shift = np.zeros(2)
    if box is not None:
        x0, y0, x1, y1 = box
        ppm = float(prepared.px_per_mm)
        prepared = Prepared(np.ascontiguousarray(prepared.grey[y0:y1, x0:x1]), (x1 - x0) / ppm, (y1 - y0) / ppm, ppm)
        if rgb is not None:
            rgb = np.ascontiguousarray(rgb[y0:y1, x0:x1])
        shift = np.array([x0 / ppm, y0 / ppm])
    doc = trace_line_drawing(prepared, line, rgb=rgb)
    out = []
    for layer in doc.layers:
        for sub in layer.subpaths:
            out.append((_flat(sub) + shift, bool(sub.closed)))
    return out, doc.meta


def _gradient(grey: np.ndarray) -> np.ndarray:
    """Size of the grey-level slope in levels per pixel (Sobel on the picture
    smoothed with sigma 1 px)."""
    g = ndimage.gaussian_filter(grey, _EDGE_SIGMA_PX)
    grad = np.hypot(ndimage.sobel(g, axis=1), ndimage.sobel(g, axis=0)) / 8.0
    # a dark area's boundary sits where the grey has nearly come back to its
    # surroundings, so take the steepest slope within 2 px of each pixel
    return ndimage.maximum_filter(grad, size=2 * _EDGE_REACH_PX + 1)


def _hull_share(local: np.ndarray) -> float:
    """Area of a True shape divided by the area of its convex hull."""
    try:
        hull = int(convex_hull_image(local).sum())
    except Exception:  # noqa: BLE001 - a degenerate shape (a line, a point)
        return 0.0
    return float(local.sum()) / hull if hull else 0.0


def _ring_around(local: np.ndarray, room: np.ndarray, ring_px: int) -> np.ndarray:
    """The ring just outside the True shape ``local``: its dilation by
    ``ring_px`` minus its dilation by 1 px, limited to ``room``."""
    ring = ndimage.binary_dilation(local, structure=disk(ring_px)) & ~ndimage.binary_dilation(local, structure=disk(1))
    return ring & room


def _worth_drawing(cand: np.ndarray, grey: np.ndarray, grad: np.ndarray, area: np.ndarray, ppm: float,
                   min_area_px: float) -> np.ndarray:
    """The dark areas of ``cand`` that are distinct, crisp-edged things (see
    the module docstring, rule 3): clearly darker than a ring around them,
    with a sharp edge, and solid. At most ``_MAX_FEATURES``, largest first."""
    lab, n = ndimage.label(cand)
    keep = np.zeros_like(cand)
    if n == 0:
        return keep
    ring_px = max(3, int(round(_RING_MM * ppm)))
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    h, w = cand.shape
    good: list[tuple[int, int]] = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None or sizes[i] < min_area_px:
            continue
        pad = ring_px + 2
        win = (slice(max(sl[0].start - pad, 0), min(sl[0].stop + pad, h)),
               slice(max(sl[1].start - pad, 0), min(sl[1].stop + pad, w)))
        local = lab[win] == i
        ring = _ring_around(local, area[win], ring_px)
        if not ring.any():
            continue
        contrast = float(grey[win][ring].mean()) - float(grey[win][local].mean())
        if contrast < _MIN_CONTRAST:
            continue
        edge = local & ~ndimage.binary_erosion(local)
        # a perfectly crisp step only reaches about 0.4 of its height per pixel
        # once smoothed, so an area that only just passes the contrast rule
        # cannot be asked for the full slope
        need = min(_MIN_GRADIENT, _SHARP_SHARE_OF_STEP * contrast)
        if float((grad[win][edge] >= need).mean()) < _MIN_SHARP_SHARE:
            continue
        if _hull_share(local) < _MIN_SOLID:
            continue
        good.append((int(sizes[i]), i))
    good.sort(reverse=True)
    for _, i in good[:_MAX_FEATURES]:
        keep |= lab == i
    return keep


def _dark_features(grey: np.ndarray, area: np.ndarray, settings: CleanSettings, ppm: float) -> np.ndarray:
    """Mask of the dark areas inside ``area`` worth drawing. When the
    candidates cover more than 40 % of ``area`` it is simply a dark subject:
    the candidates are formed again, once, with a threshold a little darker
    than the subject's own (median) grey (never above
    ``settings.feature_darkness``)."""
    sharp = ndimage.gaussian_filter(grey, _FEATURE_SIGMA_PX)
    inner = ndimage.binary_erosion(area, structure=disk(_FEATURE_EDGE_PX), border_value=1)
    grad = _gradient(grey)
    min_px = settings.min_feature_mm2 * ppm * ppm

    def candidates(level: float) -> np.ndarray:
        return ndimage.binary_opening((sharp < level) & inner, structure=disk(1))

    cand = candidates(settings.feature_darkness)
    if area.any() and cand.sum() > _DARK_SUBJECT_SHARE * area.sum():
        # the subject's own grey is the middle one; only things clearly darker
        # than it are features (a percentile would land on the subject itself,
        # or inside the features, depending on how much of it they cover)
        body = float(np.median(sharp[area]))
        level = min(body - _MIN_CONTRAST / 2, settings.feature_darkness)
        cand = candidates(level)
    return _worth_drawing(cand, grey, grad, area, ppm, min_px)


def _small_closed_shapes(strokes, core: np.ndarray, dark: np.ndarray, grey: np.ndarray, area: np.ndarray,
                         ppm: float) -> list[Subpath]:
    """Portholes and vents: small closed strokes well inside the subject that
    are not already drawn as a dark feature, whose inside differs from a ring
    around it by at least ``_SMALL_CONTRAST`` in grey (darker or lighter) and
    that are solid. At most ``_MAX_SMALL``, largest first."""
    near_dark = ndimage.binary_dilation(dark, structure=disk(_NEAR_PX)) if dark.any() else dark
    ring_px = max(3, int(round(_RING_MM * ppm)))
    h, w = grey.shape
    found: list[tuple[float, np.ndarray]] = []
    for p, closed in strokes:
        if len(p) < 3:
            continue
        if not closed and float(np.hypot(*(p[0] - p[-1]))) >= _SMALL_CLOSE_MM:
            continue
        length = _length(p, closed=True)
        if not (_SMALL_MIN_LENGTH_MM <= length <= _SMALL_MAX_LENGTH_MM):
            continue
        if _inside(p, core, ppm) <= _SMALL_INSIDE or _inside(p, near_dark, ppm) >= 0.5:
            continue
        ring = _smooth_ring(p, 0.15, 3.0)
        if len(ring) < 4:
            continue
        # where it is: the pixels inside the shape, and the ring around them
        px = ring * ppm
        pad = ring_px + 2
        x0, y0 = max(int(px[:, 0].min()) - pad, 0), max(int(px[:, 1].min()) - pad, 0)
        x1, y1 = min(int(px[:, 0].max()) + 1 + pad, w), min(int(px[:, 1].max()) + 1 + pad, h)
        local = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        rr, cc = polygon(px[:, 1] - y0, px[:, 0] - x0, local.shape)
        local[rr, cc] = True
        if not local.any():
            continue
        around = _ring_around(local, area[y0:y1, x0:x1], ring_px)
        if not around.any():
            continue
        g = grey[y0:y1, x0:x1]
        if abs(float(g[around].mean()) - float(g[local].mean())) < _SMALL_CONTRAST:
            continue
        if _hull_share(local) < _SMALL_SOLID:
            continue
        found.append((float(local.sum()), ring))
    found.sort(key=lambda f: f[0], reverse=True)
    return [curves.fit_bezier(curves.simplify(ring, 0.03, closed=True), _FEATURE_TOL_MM, closed=True)
            for _, ring in found[:_MAX_SMALL]]


def trace_clean(
    prepared: Prepared,
    settings: CleanSettings,
    rgb: np.ndarray,
    colors: Sequence[Color] = ((0, 160, 255), (0, 0, 255), (0, 0, 0)),
) -> Document:
    """Clean-lines document for a prepared picture. ``rgb`` is the same
    picture in colour, uint8 (h, w, 3), aligned with ``prepared.grey``
    (prep.prepare_rgb)."""
    if len(colors) < 3:
        raise ValueError(f"clean lines need three colours, got {len(colors)}")
    grey = np.asarray(prepared.grey, dtype=np.float32)
    h, w = grey.shape
    ppm = float(prepared.px_per_mm)
    wmm, hmm = prepared.width_mm, prepared.height_mm
    rgb = np.asarray(rgb)
    aligned = rgb.ndim == 3 and rgb.shape[:2] == (h, w) and rgb.dtype == np.uint8

    mask, note = _find_subject(settings, rgb, (h, w))
    # Outline (always worked out when a subject is found: a subject too small
    # to draw is no subject)
    outline: list[Subpath] = []
    if mask is not None:
        outline = _shapes(mask, prepared, _OUTLINE_BLUR_MM, _OUTLINE_MIN_AREA_MM2, _OUTLINE_TOL_MM)
        if not outline:
            mask, note = None, _TOO_SMALL_NOTE
    found = mask is not None
    whole = np.ones((h, w), dtype=bool)
    area = mask if found else whole
    meta: dict = {"mode": "clean", "subject": "found" if found else "whole page"}
    if note:
        meta["subject_note"] = note
    if not settings.outline:
        outline = []
    box = _subject_box(mask, ppm) if found else None

    # Dark features
    features: list[Subpath] = []
    small_strokes: list[tuple[np.ndarray, bool]] = []
    engine_meta: dict = {}
    dark = np.zeros((h, w), dtype=bool)
    if settings.features:
        dark = _dark_features(grey, area, settings, ppm)
        features = _shapes(dark, prepared, _FEATURE_BLUR_MM, settings.min_feature_mm2, _FEATURE_TOL_MM)
        features = sorted(features, key=lambda s: curves.polygon_area(_flat(s)), reverse=True)[:_MAX_FEATURES]
        small_strokes, engine_meta = _line_strokes(
            prepared, rgb if aligned else None, settings, _SMALL_DETAIL, _SMALL_MIN_LENGTH_MM, box
        )
        core = ndimage.binary_erosion(area, structure=disk(_SMALL_CORE_PX), border_value=1)
        features += _small_closed_shapes(small_strokes, core, dark, grey, area, ppm)

    # Main lines
    lines: list[Subpath] = []
    if settings.detail > 0:
        near = ndimage.binary_dilation(area, structure=disk(_NEAR_PX)) if found else whole
        seed = [_flat(s) for s in outline + features]

        def main_lines(raw: list[tuple[np.ndarray, bool]]) -> list[Subpath]:
            kept = [(p, c) for p, c in raw if len(p) >= 2 and _inside(p, near, ppm) >= _NEAR_INSIDE]
            if found:  # a line that runs off the subject keeps only the part on it
                kept = [piece for p, c in kept
                        for piece in _cut_to_subject(p, c, near, ppm, settings.min_length_mm / 2)]
            if settings.merge_doubles_mm > 0:
                # both sides of a thin line, drawn as one stroke, become one line
                thin = [_thin_centre_line(p, c, settings.merge_doubles_mm) for p, c in kept]
                kept = [(t, False) if t is not None else k for t, k in zip(thin, kept)]
            if settings.merge_doubles_mm > 0:
                singles = _drop_doubles(kept, settings.merge_doubles_mm, seed)
            elif seed:  # keep both of a pair, but never redraw the outline or a feature
                singles = [(p, c) for p, c in kept if not _retraces(p, seed, _RETRACE_GAP_MM)]
            else:
                singles = kept
            return _order([_tidy(p, c, settings.straighten_mm, settings.simplify_mm, wmm, hmm) for p, c in singles])

        raw, engine_meta = _line_strokes(
            prepared, rgb if aligned else None, settings, settings.detail, settings.min_length_mm, box
        )
        lines = main_lines(raw)
        if not (lines or features or outline):
            # nothing at all would be drawn: ask the line finder for fainter and shorter lines
            for detail, min_length in ((max(settings.detail, 0.6), settings.min_length_mm),
                                       (1.0, settings.min_length_mm), (1.0, settings.min_length_mm / 2)):
                raw, engine_meta = _line_strokes(prepared, rgb if aligned else None, settings, detail, min_length, box)
                lines = main_lines(raw)
                if lines:
                    break

    layers: list[Layer] = []
    if lines or settings.detail > 0:
        layers.append(Layer("Main lines", tuple(colors[0]), "line", lines, {"kind": "clean", "part": "lines"}))
    if features or settings.features:
        fmeta = {"kind": "clean", "part": "features"}
        if settings.fill_features:
            fmeta["tone"] = _FILL_TONE
        layers.append(Layer("Features", tuple(colors[1]), "fill" if settings.fill_features else "line",
                            features, fmeta))
    if outline or (found and settings.outline):
        layers.append(Layer("Outline", tuple(colors[2]), "line", outline, {"kind": "clean", "part": "outline"}))

    meta["strokes"] = len(lines)
    meta["features"] = len(features)
    for key in ("engine", "engine_note"):
        if key in engine_meta:
            meta[key] = engine_meta[key]
    return Document(width_mm=wmm, height_mm=hmm, layers=layers, meta=meta)


def _retraces(p: np.ndarray, seed: list[np.ndarray], gap_mm: float) -> bool:
    """True when 60 % or more of ``p`` lies within ``gap_mm`` of ``seed``."""
    tree = cKDTree(np.vstack([_resample(q, _STEP_MM) for q in seed]))
    return bool((tree.query(_resample(p, _STEP_MM), k=1)[0] < gap_mm).mean() >= _DOUBLE_SHARE)
