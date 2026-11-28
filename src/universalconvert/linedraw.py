"""Line drawing: the edges in a photograph as single-line strokes.

CONTRACT (signatures are fixed, helpers may be added)

Two engines find where the lines are; one shared finishing pipeline turns
what they find into strokes.

Classic engine. Find edges (scikit-image's Canny detector, which already
thins them to one pixel) and link the edge pixels into paths. Unlike outline
tracing, which draws the border of everything darker than one grey value,
this draws where the picture changes, so it works on photographs.

Neural engine. A pretrained network (see neural.py) says how much each pixel
belongs to an outline; it draws object edges and mostly ignores texture. The
ridge crests of that map are kept where they are strong (hysteresis), thinned
to one pixel and linked into paths the same way.

Finishing, for both. Each path is moved to the true crest of the edge
(sub-pixel), resampled evenly and smoothed along its length, strokes whose
ends nearly meet and continue each other are joined, short ones dropped, and
the rest simplified and fitted with curves.

How the staircase is removed. A one-pixel edge is a chain of whole pixels, so
a slanted edge is off its true position by up to half a pixel in a saw-tooth.
Smoothing along the chain alone cannot fix that without also rounding real
corners, so each chain point is first moved to the true ridge (parabola
through the strength sampled across the edge: the usual sub-pixel edge
refinement), after which only a light smoothing along the stroke is needed.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import neural
from .centerline import trace_centerlines
from .curves import fit_beziers_fast, simplify
from .model import Color, Document, Layer, Subpath
from .prep import Prepared
from .settings import BandSettings, LineSettings
from .tone import threshold_contours

# Gradients weaker than this fraction of the strongest one are treated as
# texture floor when the picture's own gradient quantiles are taken.
_FLOOR = 0.02
# Below this the picture is flat (grey values are 0..1).
_FLAT_GRADIENT = 1e-4
# detail -> high threshold quantile of the gradient strengths above the floor.
_Q_HIGH_AT_0 = 0.90
_Q_HIGH_AT_1 = 0.35
# The weak (extension) threshold relative to the strong one.
_LOW_RATIO = 0.45
# Light smoothing along a stroke after sub-pixel refinement, in pixels.
_ALONG_SIGMA_PX = 1.5
# The polyline simplification takes this share of the tolerance when curves
# are fitted afterwards; the fit gets the rest.
_POLY_SHARE = 0.4

# Neural engine: detail -> strong threshold on the edge-strength map (0..1);
# the weak one is a fixed share of it. detail 0.5 gives about 0.375 / 0.16.
_N_HIGH_AT_0 = 0.55
_N_HIGH_SLOPE = 0.35
_N_LOW_RATIO = 0.42
# Neural engine: smoothing used to find the ridge crests, in map pixels.
_N_PRESMOOTH_PX = 0.8
_N_CREST_SIGMA_PX = 1.2

# Joining: stroke ends this close (mm) that continue each other, within this
# turn (degrees), are one stroke. The direction of an end is taken over this
# length (mm) of the stroke.
_JOIN_REACH_MM = 0.7
_JOIN_MAX_TURN_DEG = 50.0
_JOIN_SPAN_MM = 0.3
_JOIN_ROUNDS = 6

#: Second colour for the fine-detail layer.
_FINE_COLOR: Color = (0, 160, 255)


def _gradient(smoothed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sobel gradient of an already smoothed image, in grey values per pixel:
    (d/dx, d/dy, magnitude)."""
    gx = ndimage.sobel(smoothed, axis=1, mode="nearest") / 8.0
    gy = ndimage.sobel(smoothed, axis=0, mode="nearest") / 8.0
    return gx, gy, np.hypot(gx, gy)


def _smooth(grey: np.ndarray, sigma_px: float) -> np.ndarray:
    grey = np.asarray(grey, dtype=np.float64)
    if sigma_px > 0:
        return ndimage.gaussian_filter(grey, sigma_px, mode="nearest")
    return grey


def _thresholds(magnitude: np.ndarray, detail: float) -> tuple[float, float] | None:
    """(low, high) hysteresis thresholds in grey values per pixel, or None for
    a picture with no gradient at all."""
    gmax = float(magnitude.max()) if magnitude.size else 0.0
    if not gmax > _FLAT_GRADIENT:
        return None
    pool = magnitude[magnitude > _FLOOR * gmax]
    q = _Q_HIGH_AT_0 + (_Q_HIGH_AT_1 - _Q_HIGH_AT_0) * detail
    high = float(np.quantile(pool, q))
    return _LOW_RATIO * high, high


def edge_map(grey: np.ndarray, sigma_px: float, detail: float) -> np.ndarray:
    """Boolean (height, width) map of one-pixel-wide edges.

    ``sigma_px`` is the smoothing applied before looking for edges.
    ``detail`` in [0, 1] sets how weak an edge may be and still count: the
    hysteresis thresholds are taken from the picture's own gradient
    strengths (quantiles), so the same ``detail`` gives a comparable amount
    of drawing on a flat and on a contrasty picture. More ``detail`` never
    gives fewer edge pixels. A constant image gives no edges.
    """
    from skimage.feature import canny

    grey = np.asarray(grey, dtype=np.float64)
    if grey.ndim != 2:
        raise ValueError(f"grey must be 2-D, got shape {grey.shape}")
    detail = float(min(max(detail, 0.0), 1.0))
    empty = np.zeros(grey.shape, dtype=bool)
    if grey.shape[0] < 3 or grey.shape[1] < 3:
        return empty
    smoothed = _smooth(grey, float(sigma_px))
    _, _, magnitude = _gradient(smoothed)
    t = _thresholds(magnitude, detail)
    if t is None:
        return empty
    low, high = t
    # canny() takes thresholds in units of its own Sobel magnitude (8x the
    # gradient) and smooths by itself, so hand it the smoothed picture with no
    # further smoothing.
    edges = canny(
        smoothed,
        sigma=0.0,
        low_threshold=low * 8.0,
        high_threshold=high * 8.0,
        mode="nearest",
    )
    return np.asarray(edges, dtype=bool)


# ------------------------------------------------------------------ geometry


def _sample(image: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Bilinear sample at (x, y) pixel-index coordinates."""
    return ndimage.map_coordinates(image, [xy[:, 1], xy[:, 0]], order=1, mode="nearest")


def _refine(xy: np.ndarray, gx: np.ndarray, gy: np.ndarray, mag: np.ndarray) -> np.ndarray:
    """Move each point (x, y in pixel-index coordinates) to the ridge of the
    gradient strength along the local gradient direction, by at most a pixel."""
    ux = _sample(gx, xy)
    uy = _sample(gy, xy)
    norm = np.hypot(ux, uy)
    ok = norm > 1e-12
    n = np.zeros_like(xy)
    n[ok, 0] = ux[ok] / norm[ok]
    n[ok, 1] = uy[ok] / norm[ok]
    return _slide_to_crest(xy, n, mag, ok)


def _slide_to_crest(xy: np.ndarray, n: np.ndarray, strength: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Parabola through the strength at -1, 0, +1 along the unit across-edge
    direction ``n``; move each point to its top, by at most a pixel."""
    m0 = _sample(strength, xy)
    mm = _sample(strength, xy - n)
    mp = _sample(strength, xy + n)
    denom = mm - 2.0 * m0 + mp
    good = ok & (denom < -1e-12)
    d = np.zeros(len(xy))
    d[good] = 0.5 * (mm[good] - mp[good]) / denom[good]
    d = np.clip(d, -1.0, 1.0)
    return xy + n * d[:, None]


def _resample(xy: np.ndarray, closed: bool, step: float = 1.0) -> np.ndarray:
    """Points spaced ``step`` apart along the path (a closed path is returned
    without its repeated first point)."""
    pts = np.vstack([xy, xy[:1]]) if closed else xy
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total <= 0.0:
        return xy[:1] if closed else xy[[0, -1]]
    n = max(int(round(total / step)), 2 if closed else 1)
    grid = np.linspace(0.0, total, n + 1)
    out = np.column_stack([np.interp(grid, s, pts[:, 0]), np.interp(grid, s, pts[:, 1])])
    return out[:-1] if closed else out


def _smooth_along(pts: np.ndarray, closed: bool, sigma: float) -> np.ndarray:
    """Gaussian smoothing along a uniformly spaced path. A closed path wraps
    round; an open path is extended by point reflection about its ends, so
    its ends stay exactly where they are and a straight run stays straight."""
    n = len(pts)
    if sigma <= 0 or n < 3:
        return pts
    reach = int(np.ceil(4 * sigma))
    if closed:
        k = min(reach, n)
        padded = np.vstack([pts[-k:], pts, pts[:k]]) if k < n else np.tile(pts, (3, 1))
        pad = k if k < n else n
    else:
        k = min(reach, n - 1)
        head = 2.0 * pts[0] - pts[1 : k + 1][::-1]
        tail = 2.0 * pts[-1] - pts[-k - 1 : -1][::-1]
        padded = np.vstack([head, pts, tail])
        pad = k
    sm = ndimage.gaussian_filter1d(padded, sigma, axis=0, mode="nearest", truncate=4.0)
    return sm[pad : pad + n]


def _length(pts: np.ndarray, closed: bool) -> float:
    p = np.vstack([pts, pts[:1]]) if closed else pts
    d = np.diff(p, axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


# A raw stroke on its way to the page: points in page millimetres, closed
# flag, and strength (how strongly the picture marks it; for the bold/fine
# split and for averaging when strokes are joined).
_Raw = tuple[np.ndarray, bool, float]


def _smoothed_mm(px: np.ndarray, closed: bool, ppm: float, width_mm: float, height_mm: float) -> np.ndarray | None:
    """Refined pixel-index points -> evenly spaced, de-staircased points in
    page millimetres, kept on the page."""
    if len(px) < 2:
        return None
    px = _resample(px, closed)
    if len(px) < 2:
        return None
    px = _smooth_along(px, closed, _ALONG_SIGMA_PX)
    mm = (px + 0.5) / ppm
    mm[:, 0] = np.clip(mm[:, 0], 0.0, width_mm)
    mm[:, 1] = np.clip(mm[:, 1], 0.0, height_mm)
    return mm


# ------------------------------------------------------------------- engines


def _classic_strokes(prepared: Prepared, settings: LineSettings) -> list[_Raw]:
    """Canny edges, linked, refined and smoothed. Strength is the mean
    gradient magnitude along the stroke."""
    ppm = float(prepared.px_per_mm)
    grey = np.asarray(prepared.grey, dtype=np.float64)
    sigma_px = float(settings.smooth_mm) * ppm
    edges = edge_map(grey, sigma_px, settings.detail)
    if not edges.any():
        return []
    # Spurs shorter than half the minimum stroke are noise, not drawing.
    chains = trace_centerlines(edges, ppm, min_length_mm=0.5 * settings.min_length_mm, simplify_mm=0.0)
    if not chains:
        return []
    smoothed = _smooth(grey, sigma_px)
    gx, gy, mag = _gradient(smoothed)
    out: list[_Raw] = []
    for chain in chains:
        closed = bool(chain.closed)
        px = chain.points * ppm - 0.5  # mm -> pixel-index coordinates
        if len(px) < 2:
            continue
        px = _refine(px, gx, gy, mag)
        strength = float(_sample(mag, px).mean())
        mm = _smoothed_mm(px, closed, ppm, prepared.width_mm, prepared.height_mm)
        if mm is not None:
            out.append((mm, closed, strength))
    return out


def _hessian_normal(p: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit vector across the ridge at every pixel (the direction of strongest
    downward curvature) and that curvature."""
    hxx = ndimage.gaussian_filter(p, sigma, order=(0, 2))
    hyy = ndimage.gaussian_filter(p, sigma, order=(2, 0))
    hxy = ndimage.gaussian_filter(p, sigma, order=(1, 1))
    # eigenvector of [[hxx, hxy], [hxy, hyy]] with the most negative eigenvalue
    half_tr = 0.5 * (hxx + hyy)
    root = np.sqrt(0.25 * (hxx - hyy) ** 2 + hxy**2)
    lam = half_tr - root
    nx = hxy
    ny = lam - hxx
    flat = (np.abs(nx) + np.abs(ny)) < 1e-12
    nx = np.where(flat, 1.0, nx)
    ny = np.where(flat, 0.0, ny)
    norm = np.hypot(nx, ny)
    return nx / norm, ny / norm, lam


def _crest_mask(prob: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(crest pixels, smoothed strength, normal x, normal y): the pixels that
    are the local maximum across the ridge."""
    p = ndimage.gaussian_filter(prob.astype(np.float64), _N_PRESMOOTH_PX)
    nx, ny, lam = _hessian_normal(p, _N_CREST_SIGMA_PX)
    yy, xx = np.mgrid[0 : p.shape[0], 0 : p.shape[1]].astype(np.float64)
    ahead = ndimage.map_coordinates(p, [yy + ny, xx + nx], order=1, mode="nearest")
    behind = ndimage.map_coordinates(p, [yy - ny, xx - nx], order=1, mode="nearest")
    crest = (p >= ahead) & (p >= behind) & (lam < 0)
    return crest, p, nx, ny


def neural_thresholds(detail: float) -> tuple[float, float]:
    """(low, high) hysteresis thresholds on the neural edge-strength map for a
    ``detail`` in [0, 1]. detail 0.5 -> about (0.16, 0.375); 1 -> (0.084, 0.20)."""
    detail = float(min(max(detail, 0.0), 1.0))
    high = _N_HIGH_AT_0 - _N_HIGH_SLOPE * detail
    return _N_LOW_RATIO * high, high


def _neural_strokes(prob: np.ndarray, prepared: Prepared, settings: LineSettings) -> list[_Raw]:
    """Strokes along the ridges of an edge-strength map. Strength is the mean
    map value along the stroke."""
    from skimage.filters import apply_hysteresis_threshold
    from skimage.morphology import skeletonize

    ppm = float(prepared.px_per_mm)
    low, high = neural_thresholds(settings.detail)
    crest, p, nx, ny = _crest_mask(prob)
    keep = apply_hysteresis_threshold(np.where(crest, p, 0.0), low, high)
    if not keep.any():
        return []
    thin = skeletonize(keep)
    chains = trace_centerlines(thin, ppm, min_length_mm=0.5 * settings.min_length_mm, simplify_mm=0.0)
    out: list[_Raw] = []
    for chain in chains:
        closed = bool(chain.closed)
        px = chain.points * ppm - 0.5
        if len(px) < 2:
            continue
        across = np.column_stack([_sample(nx, px), _sample(ny, px)])
        px = _slide_to_crest(px, across, p, np.ones(len(px), dtype=bool))
        strength = float(_sample(p, px).mean())
        mm = _smoothed_mm(px, closed, ppm, prepared.width_mm, prepared.height_mm)
        if mm is not None:
            out.append((mm, closed, strength))
    return out


# ------------------------------------------------------------------- joining


def _end_direction(pts: np.ndarray, span: float) -> np.ndarray:
    """Unit vector pointing outward from the first point of ``pts``, taken
    over about ``span`` of path length."""
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.cumsum(seg)
    k = int(np.searchsorted(cum, span)) + 1
    k = min(k, len(pts) - 1)
    d = pts[0] - pts[k]
    n = float(np.hypot(*d))
    return d / n if n > 0 else np.zeros(2)


def _join_ends(
    items: list[_Raw],
    reach: float = _JOIN_REACH_MM,
    max_turn_deg: float = _JOIN_MAX_TURN_DEG,
    span: float = _JOIN_SPAN_MM,
) -> list[_Raw]:
    """Join strokes whose ends are within ``reach`` of each other and continue
    each other (the outward directions of the two ends oppose within
    ``max_turn_deg``). Closed strokes have no ends. Nearest pairs go first;
    a joined stroke can join again in the next round. Strength becomes the
    length-weighted mean. Lengths and units are the points' own (mm)."""
    items = [(p, c, s) for p, c, s in items]
    cos_limit = float(np.cos(np.radians(max_turn_deg)))
    for _ in range(_JOIN_ROUNDS):
        tips: list[np.ndarray] = []
        dirs: list[np.ndarray] = []
        owner: list[tuple[int, int]] = []
        for i, (p, closed, _) in enumerate(items):
            if closed or len(p) < 2:
                continue
            tips.append(p[0])
            dirs.append(_end_direction(p, span))
            owner.append((i, 0))
            tips.append(p[-1])
            dirs.append(_end_direction(p[::-1], span))
            owner.append((i, 1))
        if len(tips) < 2:
            break
        tip_arr = np.asarray(tips)
        pairs = cKDTree(tip_arr).query_pairs(reach, output_type="ndarray")
        if len(pairs) == 0:
            break
        dist = np.hypot(*(tip_arr[pairs[:, 0]] - tip_arr[pairs[:, 1]]).T)
        used: set[int] = set()
        merged: dict[int, _Raw] = {}
        for k in np.argsort(dist, kind="stable"):
            a, b = int(pairs[k, 0]), int(pairs[k, 1])
            ia, wa = owner[a]
            ib, wb = owner[b]
            if ia == ib or ia in used or ib in used:
                continue
            if float(np.dot(dirs[a], -dirs[b])) < cos_limit:
                continue
            pa, pb = items[ia][0], items[ib][0]
            pa = pa if wa == 1 else pa[::-1]  # a ends at its tip
            pb = pb if wb == 0 else pb[::-1]  # b starts at its tip
            la, lb = _length(pa, False), _length(pb, False)
            total = la + lb
            strength = (items[ia][2] * la + items[ib][2] * lb) / total if total > 0 else items[ia][2]
            merged[ia] = (np.vstack([pa, pb]), False, strength)
            used.update((ia, ib))
        if not merged:
            break
        items = [merged.get(i, it) for i, it in enumerate(items) if i not in used or i in merged]
    return items


# ----------------------------------------------------------------- finishing


def _simplified(mm: np.ndarray, closed: bool, simplify_mm: float, curves: bool, min_length_mm: float) -> np.ndarray | None:
    """Smoothed points -> simplified polyline; None when the stroke is shorter
    than the minimum or degenerates."""
    if len(mm) < 2 or _length(mm, closed) < min_length_mm:
        return None
    tol = float(simplify_mm)
    poly_tol = tol * _POLY_SHARE if (curves and tol > 0) else tol
    if tol > 0 and len(mm) >= 3:
        mm = simplify(mm, poly_tol, closed)
    if (closed and len(mm) < 3) or len(mm) < 2:
        return None
    return mm


def _fit(polys: list[np.ndarray], closed: bool, simplify_mm: float, curves: bool, width_mm: float, height_mm: float) -> list[Subpath]:
    """Polylines (all open or all closed) -> strokes: curve-fitted when asked
    (all at once with curves.fit_beziers_fast, within the share of the
    tolerance that simplifying did not use), kept on the page."""
    if not polys:
        return []
    tol = float(simplify_mm)
    if not (curves and tol > 0):
        return [Subpath(p, closed=closed, curved=False) for p in polys]
    fitted = fit_beziers_fast(polys, max(tol - tol * _POLY_SHARE, 1e-6), closed)
    for sub in fitted:
        np.clip(sub.points[:, 0], 0.0, width_mm, out=sub.points[:, 0])
        np.clip(sub.points[:, 1], 0.0, height_mm, out=sub.points[:, 1])
    return fitted


def _ends(sub: Subpath) -> tuple[np.ndarray, np.ndarray]:
    if sub.closed:
        return sub.points[0], sub.points[0]
    return sub.points[0], sub.points[-1]


def _order(strokes: list[Subpath]) -> list[Subpath]:
    """Greedy nearest neighbour: start at the stroke end nearest the page
    origin, then always go to the nearest unused stroke end, flipping an open
    stroke when its far end is the nearer one."""
    n = len(strokes)
    if n < 2:
        return strokes
    starts = np.array([_ends(s)[0] for s in strokes])
    finals = np.array([_ends(s)[1] for s in strokes])
    closed = np.array([s.closed for s in strokes])
    used = np.zeros(n, dtype=bool)
    out: list[Subpath] = []
    here = np.zeros(2)
    for _ in range(n):
        d_start = np.hypot(*(starts - here).T)
        d_final = np.hypot(*(finals - here).T)
        d_final = np.where(closed, np.inf, d_final)
        d_start[used] = np.inf
        d_final[used] = np.inf
        i = int(np.argmin(d_start))
        j = int(np.argmin(d_final))
        if d_final[j] < d_start[i]:
            used[j] = True
            s = strokes[j].reversed()
            here = starts[j]
        else:
            used[i] = True
            s = strokes[i]
            here = finals[i]
        out.append(s)
    return out


def _shadow_layer(prepared: Prepared, settings: LineSettings, color: Color) -> Layer:
    bands = BandSettings(
        levels=2,
        thresholds=[float(settings.shadows)],
        smoothing="blur",
        min_feature_mm=0.0,
        smooth_mm=settings.smooth_mm,
        resolution=settings.resolution,
        min_area_mm2=0.5,
        simplify_mm=settings.simplify_mm,
    )
    loops = threshold_contours(prepared, [float(settings.shadows)], bands)[0]
    return Layer("Shadows", color, "fill", list(loops), {"kind": "shadows", "tone": 0.1})


def _choose_engine(settings: LineSettings, rgb: np.ndarray | None, grey_shape: tuple[int, int]) -> tuple[str, str | None]:
    """("classic" | "neural", why classic was used instead of what was asked,
    or None)."""
    wanted = getattr(settings, "engine", "classic")
    if wanted == "classic":
        return "classic", None
    reason = neural.unavailable_reason()
    if reason is not None:
        return "classic", reason + " The classic edge finder was used instead."
    if rgb is None:
        return "classic", "No colour picture was given, so the classic edge finder was used instead."
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[:2] != tuple(grey_shape):
        return "classic", (
            "The colour picture does not match the greyscale one, "
            "so the classic edge finder was used instead."
        )
    return "neural", None


def trace_line_drawing(
    prepared: Prepared,
    settings: LineSettings,
    color: Color = (0, 0, 0),
    shadow_color: Color = (0, 0, 255),
    rgb: np.ndarray | None = None,
    *,
    fine_color: Color = _FINE_COLOR,
) -> Document:
    """Line-drawing document.

    ``rgb`` is the same picture in colour, uint8 (height, width, 3), aligned
    pixel for pixel with ``prepared.grey`` (see prep.prepare_rgb). The neural
    engine needs it; the classic engine ignores it.

    Engine. ``settings.engine`` "classic" finds edges with Canny; "neural"
    reads the edge-strength map of neural.edge_strength(rgb,
    settings.quality) and draws its ridges (detail d gives hysteresis
    thresholds high = 0.55 - 0.35 d, low = 0.42 high; ``smooth_mm`` does not
    apply to it); "auto" is neural when the model is installed and ``rgb`` is
    given, classic otherwise. If neural was asked for but cannot run, the
    classic engine runs and Document.meta["engine_note"] says why.
    Document.meta["engine"] is the one that ran.

    Strokes. Each stroke is smoothed along its length just enough to remove
    the one-pixel staircase (a straight diagonal edge must come out straight,
    not zig-zag), without pulling corners in by more than about a pixel.
    Strokes whose ends are within 0.7 mm and continue each other (within 50
    degrees) are joined into one; then those shorter than
    ``settings.min_length_mm`` are dropped, the rest simplified to
    ``settings.simplify_mm`` and, with ``settings.curves``, fitted with
    curves.fit_beziers_fast. Strokes are ordered so that the next one starts near
    where the last one ended (greedy nearest neighbour), which keeps idle
    travel low.

    Layers. With ``settings.two_layers`` the strokes go to "Lines, fine"
    (``fine_color``) and "Lines, bold" (``color``): strokes are split at the
    median stroke strength (mean edge strength for neural, mean gradient for
    classic) and the stronger half is bold. Fine comes first. Otherwise one
    layer "Lines" in ``color``. Each has mode "line" and meta {"kind":
    "lines", "weight": "bold" | "fine" | "all"}.

    When ``settings.shadows`` > 0, a layer "Shadows" comes FIRST in the
    document: mode "fill", ``shadow_color``, the areas darker than that grey
    value, traced with tone.threshold_contours (smooth_mm, resolution and
    simplify_mm taken from ``settings``; min_area_mm2 0.5), meta {"kind":
    "shadows", "tone": 0.1}.

    Document.meta {"mode": "lines", "detail": ..., "strokes": count,
    "engine": ..., ["quality": "fast" | "best" (neural only; what "auto"
    stood for), "engine_note": ...]}.
    """
    grey = np.asarray(prepared.grey)
    engine, note = _choose_engine(settings, rgb, grey.shape)
    raw: list[_Raw] | None = None
    if engine == "neural":
        try:
            # "auto" is decided by neural from the measured speed of this
            # machine (several zoom levels only when that is quick enough).
            used_quality = neural.auto_quality() if settings.quality == "auto" else settings.quality
            prob = neural.edge_strength(np.asarray(rgb), used_quality)
            raw = _neural_strokes(prob, prepared, settings)
        except Exception as exc:  # noqa: BLE001 - the drawing must still be made
            engine, note = "classic", f"The neural edge finder failed ({exc}). The classic edge finder was used instead."
    if raw is None:
        raw = _classic_strokes(prepared, settings)

    raw = _join_ends(raw)

    kept: list[tuple[np.ndarray, bool, float]] = []
    for mm, closed, strength in raw:
        poly = _simplified(mm, closed, settings.simplify_mm, settings.curves, settings.min_length_mm)
        if poly is not None:
            kept.append((poly, closed, strength))
    strokes: list[Subpath | None] = [None] * len(kept)
    for flag in (False, True):
        ids = [i for i, k in enumerate(kept) if k[1] == flag]
        fitted = _fit(
            [kept[i][0] for i in ids], flag, settings.simplify_mm, settings.curves,
            prepared.width_mm, prepared.height_mm,
        )
        for i, sub in zip(ids, fitted):
            strokes[i] = sub
    shaped: list[tuple[Subpath, float]] = [(strokes[i], kept[i][2]) for i in range(len(kept))]

    layers: list[Layer] = []
    if settings.shadows > 0:
        layers.append(_shadow_layer(prepared, settings, shadow_color))
    if getattr(settings, "two_layers", False):
        # Rank, not value, so ties still split into two halves.
        rank = np.argsort([-s for _, s in shaped], kind="stable")
        n_bold = (len(shaped) + 1) // 2
        bold_ids = {int(i) for i in rank[:n_bold]}
        bold = [shaped[i][0] for i in range(len(shaped)) if i in bold_ids]
        fine = [shaped[i][0] for i in range(len(shaped)) if i not in bold_ids]
        layers.append(Layer("Lines, fine", fine_color, "line", _order(fine), {"kind": "lines", "weight": "fine"}))
        layers.append(Layer("Lines, bold", color, "line", _order(bold), {"kind": "lines", "weight": "bold"}))
    else:
        layers.append(Layer("Lines", color, "line", _order([s for s, _ in shaped]), {"kind": "lines", "weight": "all"}))

    meta = {
        "mode": "lines",
        "detail": float(settings.detail),
        "strokes": len(shaped),
        "engine": engine,
    }
    if engine == "neural":
        meta["quality"] = used_quality
    if note:
        meta["engine_note"] = note
    return Document(width_mm=prepared.width_mm, height_mm=prepared.height_mm, layers=layers, meta=meta)
