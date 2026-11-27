"""Picture operations that make a photograph trace better.

CONTRACT (signatures are fixed, helpers may be added)

Every function takes and returns a greyscale image as a float32 array of
shape (height, width) with values in [0, 1], 0 = black, and never changes
its input. All are deterministic.
"""

from __future__ import annotations

import heapq

import numpy as np
from scipy import ndimage
from skimage.exposure import equalize_adapthist
from skimage.restoration import denoise_tv_chambolle
from skimage.segmentation import slic


def _as_grey(grey: np.ndarray) -> np.ndarray:
    """A float32 C-contiguous copy of the input. Values are NOT clipped: noise
    added to a picture can leave [0, 1], and clipping it first would rectify
    the noise and shift flat areas. Each operation clips its own output."""
    arr = np.asarray(grey)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D greyscale array, got shape {arr.shape}")
    return np.array(arr, dtype=np.float32, order="C", copy=True)


# ---------------------------------------------------------------- smoothing

#: Total-variation weight per (px * unit of contrast). Derived from the ROF
#: model: a feature of width d and contrast c is flattened when about
#: 4 * weight / d exceeds c, i.e. when d < 4 * weight / c. Asking for features
#: up to 2 * radius_px wide with contrast edge_contrast to go gives
#: weight = edge_contrast * radius_px / 2.
_TV_WEIGHT_PER_RADIUS = 0.5


def edge_preserving_smooth(grey: np.ndarray, radius_px: float, edge_contrast: float = 0.08) -> np.ndarray:
    """Flatten texture and noise at scales up to about ``radius_px`` while
    keeping edges whose contrast exceeds roughly ``edge_contrast`` sharp and
    where they are. ``radius_px <= 0`` returns a copy of the input.

    Must hold (they are what "edge preserving" means here):
    * On a flat field with Gaussian noise of standard deviation 0.05, the
      output's standard deviation is below 0.02 at ``radius_px = 3``.
    * A straight step edge of height 0.5 with that same noise keeps a 10-90 %
      rise no wider than 2.5 px at ``radius_px = 3`` (a Gaussian blur of sigma
      3 gives about 7.7 px), and its 50 % crossing moves by less than 0.5 px.
    * Larger ``radius_px`` never makes a flat noisy field noisier.
    * 1500 x 1200 px at ``radius_px = 3`` in under about 2 seconds.

    Method: total-variation denoising (Chambolle's projection algorithm) with
    a weight proportional to radius_px * edge_contrast. Measured against a
    bilateral filter it removes far more texture for the same edge sharpness
    and its cost does not grow with the radius.
    """
    out = _as_grey(grey)
    if not radius_px > 0 or out.size == 0:
        return out
    weight = max(float(edge_contrast), 1e-4) * float(radius_px) * _TV_WEIGHT_PER_RADIUS
    smooth = denoise_tv_chambolle(out, weight=weight, eps=1e-3, max_num_iter=100)
    return np.clip(smooth, 0.0, 1.0).astype(np.float32, copy=False)


# ----------------------------------------------------------- local contrast


def local_contrast(grey: np.ndarray, amount: float, tile_px: int | None = None) -> np.ndarray:
    """Local contrast boost (contrast-limited adaptive histogram
    equalisation). ``amount`` 0 returns a copy of the input; 1 is the full
    effect; values between blend linearly. ``tile_px`` is the neighbourhood
    size (default: one eighth of the shorter side, at least 16).

    Must not invent structure in a flat image (output of a constant image is
    that same constant, within 0.02), and must raise the standard deviation
    inside a dim low-contrast region that sits beside a bright region.
    """
    out = _as_grey(grey)
    a = float(min(max(amount, 0.0), 1.0)) if amount == amount else 0.0
    if a <= 0.0 or out.size == 0:
        return out
    out = np.clip(out, 0.0, 1.0)
    # CLAHE stretches whatever range it finds, so a (nearly) constant image
    # would turn into full-range noise or a ramp. Leave such images alone.
    if float(out.max() - out.min()) < 1.0 / 255.0:
        return out
    h, w = out.shape
    tile = int(tile_px) if tile_px is not None else max(16, min(h, w) // 8)
    tile = max(2, min(tile, max(h, w)))
    eq = equalize_adapthist(out, kernel_size=tile, clip_limit=0.02, nbins=256).astype(np.float32)
    return np.clip(out + a * (eq - out), 0.0, 1.0).astype(np.float32)


# ------------------------------------------------------- natural thresholds

_HIST_BINS = 256
_MIN_GAP = 0.01


def _spread_fill(fixed: list[float], count: int) -> list[float]:
    """Add points to ``fixed`` (ascending, inside (0, 1)) until there are
    ``count``, each time at the middle of the widest gap (0 and 1 are the
    outer walls). Deterministic; gaps stay at least _MIN_GAP while count allows."""
    pts = sorted(fixed)
    while len(pts) < count:
        walls = [0.0] + pts + [1.0]
        gaps = [(walls[i + 1] - walls[i], i) for i in range(len(walls) - 1)]
        gap, i = max(gaps, key=lambda g: (g[0], -g[1]))
        pts.append((walls[i] + walls[i + 1]) / 2.0)
        pts.sort()
    return pts


def natural_thresholds(grey: np.ndarray, levels: int) -> list[float]:
    """The ``levels - 1`` ascending thresholds that best separate this
    picture's tones into ``levels`` groups: the splits minimising the summed
    within-group variance (one-dimensional k-means / Lloyd-Max on a 256-bin
    histogram, started from the quantiles so the result is deterministic).

    Each threshold lies strictly between 0 and 1 and neighbours are at least
    0.01 apart. A flat image, or one with fewer distinct tones than
    ``levels``, still returns ``levels - 1`` valid ascending thresholds
    (falling back towards even steps where there is nothing to separate).
    For an image made of ``levels`` well-separated flat tones, every
    threshold falls between two neighbouring tones.
    """
    levels = int(levels)
    if levels < 2:
        return []
    need = levels - 1
    even = [k / levels for k in range(1, levels)]
    arr = np.asarray(grey, dtype=np.float64).ravel()
    if arr.size == 0:
        return even
    arr = np.clip(arr, 0.0, 1.0)
    idx = np.minimum((arr * _HIST_BINS).astype(np.int64), _HIST_BINS - 1)
    count = np.bincount(idx, minlength=_HIST_BINS).astype(np.float64)
    total = np.bincount(idx, weights=arr, minlength=_HIST_BINS)
    occupied = np.flatnonzero(count)
    if len(occupied) < 2:
        return even

    # Per-bin mean tone (so well-separated flat tones are located exactly).
    tone = np.zeros(_HIST_BINS)
    tone[occupied] = total[occupied] / count[occupied]
    cum = np.cumsum(count)
    n_px = cum[-1]

    # Quantile start: group g holds the pixels with cumulative share in
    # (g/levels, (g+1)/levels]; its mean is the initial centre.
    group = np.minimum(((cum - count / 2.0) / n_px * levels).astype(np.int64), levels - 1)
    centres: list[float] = []
    for g in range(levels):
        m = (group == g) & (count > 0)
        if m.any():
            centres.append(float(np.sum(count[m] * tone[m]) / np.sum(count[m])))
    centres = sorted(set(centres))

    bins_tone = tone[occupied]
    bins_count = count[occupied]
    for _ in range(200):
        c = np.asarray(centres)
        if len(c) < 2:
            break
        cuts = (c[:-1] + c[1:]) / 2.0
        assign = np.searchsorted(cuts, bins_tone, side="right")
        new = []
        for k in range(len(c)):
            m = assign == k
            if m.any():
                new.append(float(np.sum(bins_count[m] * bins_tone[m]) / np.sum(bins_count[m])))
        new = sorted(set(new))
        if len(new) == len(centres) and np.allclose(new, centres, atol=1e-12, rtol=0):
            centres = new
            break
        centres = new

    cuts = [float((a + b) / 2.0) for a, b in zip(centres[:-1], centres[1:])]
    # Keep only cuts that are inside (0, 1) and at least _MIN_GAP from the
    # previous one; the rest are re-created by spreading into the widest gaps.
    kept: list[float] = []
    for t in cuts:
        if _MIN_GAP / 2.0 <= t <= 1.0 - _MIN_GAP / 2.0 and (not kept or t - kept[-1] >= _MIN_GAP + 1e-9):
            kept.append(t)
    if len(kept) > need:
        kept = kept[:need]
    if not kept:
        return even
    result = _spread_fill(kept, need)
    # Final guard: ascending, strictly inside (0, 1), >= _MIN_GAP apart.
    result = _enforce_gaps(result)
    return result


def _enforce_gaps(t: list[float]) -> list[float]:
    gap = _MIN_GAP + 1e-9
    t = sorted(float(v) for v in t)
    n = len(t)
    if n == 0:
        return t
    t[0] = max(t[0], gap)
    for i in range(1, n):
        t[i] = max(t[i], t[i - 1] + gap)
    t[-1] = min(t[-1], 1.0 - gap)
    for i in range(n - 2, -1, -1):
        t[i] = min(t[i], t[i + 1] - gap)
    return t


# ------------------------------------------------------ feature-width limit


def _disc(width_px: float) -> np.ndarray:
    """Boolean disc footprint: pixel centres closer than width_px / 2 to the middle."""
    r = width_px / 2.0
    n = int(np.ceil(r))
    y, x = np.mgrid[-n : n + 1, -n : n + 1]
    return (x * x + y * y) < r * r - 1e-9


def limit_feature_width(grey: np.ndarray, width_px: float) -> np.ndarray:
    """Remove light features and dark features narrower than ``width_px``
    (greyscale opening and closing with a disc of that diameter), so that
    thresholding the result at ANY level gives shapes with no part thinner
    than about ``width_px``. ``width_px < 1.5`` returns a copy of the input.

    Must be monotone (if a <= b everywhere then f(a) <= f(b) everywhere), so
    nested tone bands stay nested. A 2 px wide line on a plain background
    disappears at ``width_px = 4``; a 10 px wide bar keeps its width within
    1 px; neither light nor dark features are favoured.

    Implementation: the mean of open(close(x)) and close(open(x)). Each order
    is monotone, so their mean is too, and averaging the two treats light and
    dark features alike (either order alone favours one of them).
    """
    out = _as_grey(grey)
    if not width_px >= 1.5 or out.size == 0:
        return out
    fp = _disc(float(width_px))
    if fp.sum() <= 1:
        return out
    oc = ndimage.grey_opening(ndimage.grey_closing(out, footprint=fp, mode="nearest"), footprint=fp, mode="nearest")
    co = ndimage.grey_closing(ndimage.grey_opening(out, footprint=fp, mode="nearest"), footprint=fp, mode="nearest")
    return np.clip((oc + co) * 0.5, 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------- region flattening

#: SLIC compactness for tones in [0, 1]: the colour distance that costs as much
#: as one patch-width of spatial distance squared. Low enough that patch
#: boundaries snap to edges, high enough that flat areas still tile evenly.
_SLIC_COMPACTNESS = 0.1
#: Largest tone difference merged when ``merge`` = 1.
_MERGE_MAX_TONE = 0.25


def _merge_patches(labels: np.ndarray, means: np.ndarray, sizes: np.ndarray, threshold: float) -> np.ndarray:
    """Greedy hierarchical merging of neighbouring patches, always the pair
    with the closest mean tone first, until the closest pair differs by more
    than ``threshold``. The merge order does not depend on the threshold, so a
    larger threshold only ever continues the same sequence (never more patches).
    Returns an array mapping old label -> new label."""
    n = len(means)
    a = np.concatenate([labels[:, :-1].ravel(), labels[:-1, :].ravel()])
    b = np.concatenate([labels[:, 1:].ravel(), labels[1:, :].ravel()])
    diff = a != b
    lo = np.minimum(a[diff], b[diff]).astype(np.int64)
    hi = np.maximum(a[diff], b[diff]).astype(np.int64)
    pairs = np.unique(lo * n + hi)
    adj: list[set[int]] = [set() for _ in range(n)]
    for p in pairs.tolist():
        x, y = divmod(p, n)
        adj[x].add(y)
        adj[y].add(x)

    mean = means.astype(np.float64).tolist()
    size = sizes.astype(np.float64).tolist()
    version = [0] * n
    alive = [True] * n
    parent = list(range(n))
    heap: list[tuple[float, int, int, int, int]] = []
    for x in range(n):
        for y in adj[x]:
            if x < y:
                heap.append((abs(mean[x] - mean[y]), x, y, 0, 0))
    heapq.heapify(heap)

    while heap:
        cost, x, y, vx, vy = heapq.heappop(heap)
        if cost > threshold:
            break
        if not (alive[x] and alive[y]) or version[x] != vx or version[y] != vy:
            continue
        # Merge y into x.
        total = size[x] + size[y]
        mean[x] = (mean[x] * size[x] + mean[y] * size[y]) / total
        size[x] = total
        alive[y] = False
        parent[y] = x
        version[x] += 1
        for z in adj[y]:
            if z != x:
                adj[z].discard(y)
                adj[z].add(x)
                adj[x].add(z)
        adj[x].discard(y)
        adj[y] = set()
        for z in adj[x]:
            lo_, hi_ = (x, z) if x < z else (z, x)
            heapq.heappush(heap, (abs(mean[x] - mean[z]), lo_, hi_, version[lo_], version[hi_]))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    return np.array([root(i) for i in range(n)], dtype=np.int64)


def _flatten_labels(grey: np.ndarray, region_px: float, merge: float) -> tuple[np.ndarray, np.ndarray]:
    """Patch labels (0..k-1, 2-D int array) and each patch's mean tone."""
    g = _as_grey(grey)
    h, w = g.shape
    if g.size == 0 or float(g.max() - g.min()) < 1e-6 or not region_px > 0:
        return np.zeros(g.shape, dtype=np.int64), np.array([float(g.mean()) if g.size else 0.0])
    n_seg = max(1, int(round(h * w / (float(region_px) ** 2))))
    if n_seg == 1:
        labels = np.zeros(g.shape, dtype=np.int64)
    else:
        # SLIC rescales its input to [0, 1] by the image's own range, which
        # would treat a low-contrast picture's noise as strong structure. Divide
        # the compactness by that range so it keeps meaning absolute tone.
        tone_range = float(g.max() - g.min())
        labels = slic(
            g,
            n_segments=n_seg,
            compactness=_SLIC_COMPACTNESS / tone_range,
            sigma=0,
            channel_axis=None,
            start_label=0,
            enforce_connectivity=True,
        ).astype(np.int64)
        # Make labels dense.
        _, labels = np.unique(labels, return_inverse=True)
        labels = labels.reshape(g.shape).astype(np.int64)
    k = int(labels.max()) + 1
    sizes = np.bincount(labels.ravel(), minlength=k).astype(np.float64)
    means = np.bincount(labels.ravel(), weights=g.ravel().astype(np.float64), minlength=k) / np.maximum(sizes, 1)
    merge = float(min(max(merge, 0.0), 1.0))
    if merge > 0.0 and k > 1:
        mapping = _merge_patches(labels, means, sizes, merge * _MERGE_MAX_TONE)
        _, mapping = np.unique(mapping, return_inverse=True)
        labels = mapping[labels]
        k = int(labels.max()) + 1
        sizes = np.bincount(labels.ravel(), minlength=k).astype(np.float64)
        means = np.bincount(labels.ravel(), weights=g.ravel().astype(np.float64), minlength=k) / np.maximum(sizes, 1)
    return labels, means


def flatten_regions(grey: np.ndarray, region_px: float, merge: float = 0.5) -> np.ndarray:
    """Paint-by-numbers flattening: divide the picture into patches of
    typical size ``region_px`` that follow its edges (scikit-image
    segmentation), join neighbouring patches whose mean tones are similar
    (``merge`` 0 = never, 1 = readily), and return an image in which every
    patch is filled with its own mean tone.

    The result has the input's shape; its number of distinct values equals
    the number of patches; a patch boundary lies within 2 px of a strong
    straight edge in the input; larger ``merge`` never gives more patches;
    a constant image gives one patch. 1200 x 1200 px in under about 5 s.

    Method: SLIC superpixels on the tone, then greedy merging of the closest
    neighbouring pair (by mean tone) while that pair differs by no more than
    ``merge`` * 0.25.
    """
    g = _as_grey(grey)
    if g.size == 0:
        return g
    labels, means = _flatten_labels(g, region_px, merge)
    return np.clip(means[labels], 0.0, 1.0).astype(np.float32)
