"""Logos: flat artwork (a logo, a sign, clip art) on a plain background, traced
by the Tone layers style from the picture's own pixels.

A logo is not a photograph, so brightness is the wrong thing to split it by: a
pale-orange fill is as bright as a pale sky. Instead each pixel gets an ink
strength, from 0 (leave as bare material) to 1 (burn hardest), and Tone layers
splits the picture by that.

* ``is_logo(image, settings)`` decides (``ToneSettings.picture``: "logo",
  "photo", or "auto" which looks at the picture with ``looks_like_logo``).
* ``logo_ink`` is the yes/no rule: dark colours; clearly coloured greens,
  teals and blues that are not pale; pure, fully saturated colours of any hue.
  White, pale tints, greys and warm fills are not ink. When that rule cannot be
  right (it marks a dark or coloured background, or almost nothing, or almost
  everything) the ink is whatever stands out from the background instead.
* ``ink_strength`` turns the rule into a strength: 0.5 to 1 on ink (darker is
  stronger), 0 to 0.49 elsewhere (darker is stronger, and a pale fill stays
  well under 0.5), so "strength of 0.5 or more" is exactly the ink rule.
* ``trace_logo`` enlarges the picture by a whole factor, works out the strength,
  and makes an ordinary Tone layers document from it: ``levels`` greys, split
  at even steps of strength, lightest layer first and the darkest in black.
  With 2 greys that is one black layer of the ink.
* ``large_fills`` finds the letters: with more than 2 greys the pale and warm
  fills inside the outlines would be burned as light greys, so unless
  ``ToneSettings.keep_letters_empty`` is off, every pixel of a large fill area
  (a connected area that is not ink, with strength 0.06 or more, at least 30
  percent the size of the largest such area; a lone area is large by
  definition) is set to strength 0 first and stays bare material at any number
  of greys. Small light details, such as the shading inside a glass, keep
  their grey. Not used with ``prep.invert``.
* ``smooth_keeping_corners`` rounds off stair steps and wobble in each
  outline before curves are fitted, but leaves real corners sharp.

Document.meta is that of a Tone layers document plus {"subject": "logo"}.
"""

from __future__ import annotations

import contourpy
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.filters import threshold_otsu

from . import curves, tone
from .model import Document, Layer, Subpath
from .palette import layer_colors
from .prep import _PRESHRINK_MODES, Prepared, _orient, _rgba_array, page_size_mm
from .settings import BandSettings, PrepSettings, ToneSettings


#: looks_like_logo works on a copy no larger than this (pixels, longer side).
_LOGO_CHECK_SIDE = 400
_LOGO_FRAME = 0.02           # the outer frame, as a share of each side
_LOGO_FRAME_SPREAD = 0.06    # frame pixels this close to the frame's median colour are plain background
_LOGO_FRAME_SHARE = 0.90     # ... and this share of the frame must be
_LOGO_SMOOTH_SPREAD = 0.012  # a pixel is smooth when the luma spread in its 3 x 3 neighbourhood is under this
_LOGO_SMOOTH_SHARE = 0.40    # ... and this share of the picture must be (a thin-lined logo shrunk to 400 px is only about half smooth)
_LOGO_FLAT_SPREAD = 0.004    # a pixel is flat when the luma spread in its 3 x 3 neighbourhood, at full size, is under this (a camera's noise is not)
_LOGO_FLAT_SHARE = 0.40      # ... and this share of the full-size picture must be (a JPEG of a thin-lined logo measures 0.6)
_LOGO_FLAT_WHOLE_PX = 1_500_000   # a picture up to this many pixels is measured whole, a larger one on a grid of patches
_LOGO_FLAT_PATCH = 64        # patch side (pixels) and
_LOGO_FLAT_GRID = 8          # patches per side
_FLAT_BAND_ROWS = 256        # rows converted at a time by _flat_rgb
_LOGO_COLOURS = 12           # the most common colours (16 steps per channel) ...
_LOGO_COLOUR_SHARE = 0.55    # ... must cover this share
_LOGO_MIN_CONTRAST = 0.30    # and the luma of its 2nd to 98th percentile pixel must span at least this (a dull picture is not artwork)
# The ink rule (see logo_ink).
_INK_DARK = 0.40
_INK_COOL_SAT = 0.25
_INK_COOL_HUE = (65.0, 220.0)
_INK_COOL_LUMA = 0.88
_INK_PURE_MIN = 0.12
_INK_PURE_SAT = 0.85
_INK_FRAME_MAX = 0.5         # more of the frame than this marked: the background is dark or coloured
_INK_MIN_SHARE = 0.015
_INK_MAX_SHARE = 0.70
_INK_NO_CONTRAST = 0.02      # a picture whose luma varies less than this has no ink
# Tracing.
_LOGO_TARGET_PX = 6000
_LOGO_MAX_UP = 4
_LOGO_BLUR_PX = 0.45         # of a source pixel
_LOGO_MIN_SHAPE_PX = 2.0     # of source pixels, each way
_LOGO_TOL_PX = 0.15         # curve fit tolerance, of a source pixel (a looser fit bows straight edges)
_LOGO_CORNER_DEG = 35.0      # a turn sharper than this stays a corner in the fitted curves
_FILL_MIN_STRENGTH = 0.06    # a pixel that is not ink is a fill from this strength up (white and near-white tints are not)
_LARGE_FILL_SHARE = 0.30     # a fill area this share of the largest one (or more) is a large fill, a letter (tuned: the narrowest letter of the test logo is 44 %, the shot glass 17 %)
_LEVEL_NUDGE = 2e-4         # a flat area exactly on a split goes to the stronger band
# Smoothing (see smooth_keeping_corners); all lengths in source pixels.
_STEP_PX = 0.5
_CORNER_REACH_PX = 1.5
_CORNER_TURN_DEG = 40.0
_CORNER_OVER_TYPICAL_DEG = 10.0   # a corner also turns this much more than the loop's median turn (a small circle turns the same everywhere: it has no corner)
_CORNER_NEIGHBOURHOOD_PX = 2.0
_CORNER_SEEN_SIGMA_PX = 0.6
_CORNER_REFINE_PX = 1.0
_SMOOTH_SIGMA_PX = 1.2
_MAX_MOVE_PX = 1.5
_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def _flat_rgb(image: Image.Image, background=(255, 255, 255)) -> np.ndarray:
    """The picture as uint8 (h, w, 3), transparency composited onto ``background``."""
    if image.mode in ("I;16", "I;16L", "I;16B", "I;16N", "I", "F"):
        from .prep import to_grey

        g = np.rint(to_grey(image, background) * 255.0).astype(np.uint8)
        return np.repeat(g[..., None], 3, axis=2)
    bg = np.asarray(background, dtype=np.float64).reshape(1, 1, 3) / 255.0
    out = np.empty((image.height, image.width, 3), dtype=np.uint8)
    # a band of rows at a time: the float64 working copy of a whole large picture is gigabytes
    for y in range(0, image.height, _FLAT_BAND_ROWS):
        y1 = min(y + _FLAT_BAND_ROWS, image.height)
        rgba = _rgba_array(image.crop((0, y, image.width, y1)))
        alpha = rgba[..., 3:4]
        rgb = rgba[..., :3] * alpha + bg * (1.0 - alpha)
        out[y:y1] = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
    return out


def _frame_mask(h: int, w: int) -> np.ndarray:
    """True on the outer 2 percent frame (at least one pixel wide)."""
    fy, fx = max(1, int(round(h * _LOGO_FRAME))), max(1, int(round(w * _LOGO_FRAME)))
    m = np.zeros((h, w), dtype=bool)
    m[:fy], m[-fy:], m[:, :fx], m[:, -fx:] = True, True, True, True
    return m


def _logo_measures(rgb: np.ndarray) -> tuple[float, float, float]:
    """(share of the frame that is plain background, share of smooth pixels,
    share covered by the most common colours) of a picture."""
    img = Image.fromarray(rgb)
    longer = max(img.size)
    if longer > _LOGO_CHECK_SIDE:
        s = _LOGO_CHECK_SIDE / longer
        img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BOX)
    a = np.asarray(img, dtype=np.float32) / 255.0
    h, w = a.shape[:2]
    frame = _frame_mask(h, w)
    px = a[frame]
    plain = float((np.abs(px - np.median(px, axis=0)).max(axis=1) <= _LOGO_FRAME_SPREAD).mean())
    luma = a @ _LUMA
    mean = ndimage.uniform_filter(luma, 3, mode="nearest")
    var = np.maximum(ndimage.uniform_filter(luma * luma, 3, mode="nearest") - mean * mean, 0.0)
    smooth = float((np.sqrt(var) < _LOGO_SMOOTH_SPREAD).mean())
    q = np.minimum((a * 16.0).astype(np.int32), 15)
    codes = (q[..., 0] * 16 + q[..., 1]) * 16 + q[..., 2]
    top = np.sort(np.bincount(codes.ravel(), minlength=4096))[::-1][:_LOGO_COLOURS]
    return plain, smooth, float(top.sum()) / codes.size


def _flat_share(rgb: np.ndarray) -> float:
    """Share of pixels whose 3 x 3 luma spread is under _LOGO_FLAT_SPREAD."""
    luma = (rgb.astype(np.float32) / 255.0) @ _LUMA
    mean = ndimage.uniform_filter(luma, 3, mode="nearest")
    var = np.maximum(ndimage.uniform_filter(luma * luma, 3, mode="nearest") - mean * mean, 0.0)
    return float((np.sqrt(var) < _LOGO_FLAT_SPREAD).mean())


def _native_flat(image: Image.Image) -> float:
    """How flat the picture is at its own full size, where a camera's noise
    still shows (shrinking averages it away): the share of flat pixels over
    the whole picture, or over a grid of patches when it is large."""
    w, h = image.size
    if w * h <= _LOGO_FLAT_WHOLE_PX:
        return _flat_share(_flat_rgb(image))
    pw, ph = min(_LOGO_FLAT_PATCH, w), min(_LOGO_FLAT_PATCH, h)
    flat = total = 0.0
    for y in np.linspace(0, h - ph, _LOGO_FLAT_GRID).round().astype(int):
        for x in np.linspace(0, w - pw, _LOGO_FLAT_GRID).round().astype(int):
            flat += _flat_share(_flat_rgb(image.crop((x, y, x + pw, y + ph)))) * pw * ph
            total += pw * ph
    return flat / total


def _judge_logo(small: np.ndarray, native_flat: float) -> bool:
    if small.ndim != 3 or small.shape[2] != 3 or small.shape[0] < 3 or small.shape[1] < 3:
        return False
    if native_flat < _LOGO_FLAT_SHARE:
        return False
    small = small.astype(np.uint8, copy=False)
    plain, smooth, colours = _logo_measures(small)
    if not (plain >= _LOGO_FRAME_SHARE and smooth >= _LOGO_SMOOTH_SHARE and colours >= _LOGO_COLOUR_SHARE):
        return False
    # artwork has ink that stands out from its ground; a dull, narrow range of
    # tones (a photograph of the moon's surface) is not artwork however smooth
    lo, hi = np.percentile((small.astype(np.float32) / 255.0) @ _LUMA, (2, 98))
    return float(hi - lo) >= _LOGO_MIN_CONTRAST


def looks_like_logo(rgb: np.ndarray) -> bool:
    """Flat artwork on a plain background, not a photograph: the outer frame is
    (90 % or more) one plain colour, at least 40 % of the picture is smooth,
    its 12 most common colours cover at least 55 % of it, and at its full size
    at least 40 % of it is flat (no noise: a clean studio shot or a star field
    passes the other three), and its tones span a wide range (the 2nd to 98th
    percentile luma at least 0.30 apart). ``rgb`` is uint8 (h, w, 3); the first three are
    judged on a copy of at most 400 px."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] < 3 or rgb.shape[1] < 3:
        return False
    return _judge_logo(rgb, _native_flat(Image.fromarray(rgb.astype(np.uint8, copy=False))))


def _logo_check_copy(image: Image.Image) -> Image.Image:
    """``image`` reduced by a whole factor to at most twice _LOGO_CHECK_SIDE
    (like prep._preshrink), so that nothing here converts a large picture at
    full size."""
    if image.mode not in _PRESHRINK_MODES and image.mode not in ("I;16", "I;16L", "I;16B", "I;16N", "I", "F"):
        image = image.convert("RGBA")
    factor = max(image.size) // (2 * _LOGO_CHECK_SIDE)
    if factor >= 2 and image.mode in _PRESHRINK_MODES:
        image = image.reduce(factor)
    return image


def _primary_ink(rgb: np.ndarray) -> np.ndarray:
    a = rgb.astype(np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    d = np.maximum(mx - mn, 1e-6)
    hue = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
    luma = a @ _LUMA
    dark = luma <= _INK_DARK
    cool = (sat >= _INK_COOL_SAT) & (hue >= _INK_COOL_HUE[0]) & (hue <= _INK_COOL_HUE[1]) & (luma <= _INK_COOL_LUMA)
    pure = (mn <= _INK_PURE_MIN) & (sat >= _INK_PURE_SAT)
    return dark | cool | pure


def _ink_rule(rgb: np.ndarray) -> tuple[np.ndarray, bool]:
    """(ink, light_is_ink): the mask of :func:`logo_ink`, and whether the
    fallback chose the light side as ink (a dark background)."""
    rgb = np.asarray(rgb, dtype=np.uint8)
    ink = _primary_ink(rgb)
    h, w = ink.shape
    frame = _frame_mask(h, w)
    share = float(ink.mean())
    if ink[frame].mean() <= _INK_FRAME_MAX and _INK_MIN_SHARE <= share <= _INK_MAX_SHARE:
        return ink, False
    luma = rgb.astype(np.float32) @ _LUMA / 255.0
    if float(luma.max() - luma.min()) < _INK_NO_CONTRAST:
        return np.zeros((h, w), dtype=bool), False
    level = float(threshold_otsu(luma))
    background_is_dark = float(np.median(luma[frame])) <= level
    return (luma > level if background_is_dark else luma <= level), background_is_dark


def logo_ink(rgb: np.ndarray) -> np.ndarray:
    """True (h, w) where the laser should burn a logo. Dark (luma 0.40 or
    less), or clearly coloured green to blue (saturation 0.25 or more, hue 65
    to 220 degrees, luma 0.88 or less), or a pure strong colour of any hue
    (weakest channel 0.12 or less and saturation 0.85 or more). When that
    marks more than half of the outer 2 percent frame (a dark or coloured
    background), or under 1.5 percent or over 70 percent of the picture, it
    cannot be right, and the ink is the foreground against the background
    instead: the side of Otsu's threshold on luma that the frame's median luma
    is not on. A picture with no contrast gives no ink."""
    return _ink_rule(rgb)[0]


def ink_strength(rgb: np.ndarray) -> np.ndarray:
    """How strongly each pixel should burn, float32 (h, w) in [0, 1]. With
    ``ink`` = :func:`logo_ink` and ``luma`` the 0.2126 R + 0.7152 G + 0.0722 B
    brightness on a 0 to 1 scale: ink pixels are 0.5 + 0.5 * (1 - luma) (0.5 to
    1, darker burns harder); other pixels are 0.5 * min(0.98, (1 - luma) / 0.6)
    (0 to 0.49, so a pale fill stays well clear of 0.5). When the ink is the
    light side (a dark background), luma stands where the formulas say
    (1 - luma). A strength of 0.5 or more is exactly the ink rule."""
    rgb = np.asarray(rgb, dtype=np.uint8)
    ink, light = _ink_rule(rgb)
    luma = (rgb.astype(np.float32) / 255.0) @ _LUMA
    dark = luma if light else 1.0 - luma
    strength = np.where(ink, 0.5 + 0.5 * dark, 0.5 * np.minimum(0.98, dark / 0.6))
    return np.clip(strength, 0.0, 1.0).astype(np.float32)


def fill_areas(strength: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(labels, sizes) of the fill areas of an ink strength picture. A fill
    pixel is not ink (strength under 0.5) and has a strength of at least 0.06,
    so the white ground and near-white tints are not fills. Areas are the
    connected sets of fill pixels, touching sideways or up and down. ``labels``
    is an int array (0 = not a fill, 1 .. n = the areas) and ``sizes[k]`` is
    the pixel count of area k (``sizes[0]`` is not used and is 0)."""
    s = np.asarray(strength)
    fill = (s >= _FILL_MIN_STRENGTH) & (s < 0.5)
    labels, n = ndimage.label(fill)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    sizes[0] = 0
    return labels, sizes


def large_fills(strength: np.ndarray) -> np.ndarray:
    """True (h, w) on the large fills of an ink strength picture: the pixels of
    every fill area (see :func:`fill_areas`) whose size is at least 30 percent
    of the largest fill area's size, which is how the letters of a logo are told
    from the small light details (the shading inside a glass). The largest area
    is therefore always large: a logo with a single fill area has that one
    large, and one with no fill areas has no large fill at all. Going by size
    can pick the wrong area now and then."""
    labels, sizes = fill_areas(strength)
    if sizes.size < 2 or int(sizes.max()) == 0:
        return np.zeros(labels.shape, dtype=bool)
    large = sizes >= _LARGE_FILL_SHARE * int(sizes.max())
    large[0] = False
    return large[labels]


def is_logo(image: Image.Image, settings: ToneSettings) -> bool:
    """Whether ``image`` is traced as a logo: ``settings.picture`` "logo" is
    yes, "photo" is no, "auto" looks at the picture (``looks_like_logo``;
    transparency is composited onto white first)."""
    if settings.picture == "logo":
        return True
    if settings.picture == "photo":
        return False
    return _judge_logo(_flat_rgb(_logo_check_copy(image)), _native_flat(image))


# ---------------------------------------------------------------- smoothing


def _resample_closed(p: np.ndarray, step: float) -> np.ndarray:
    """A closed polyline re-sampled at equal arc length close to ``step``
    (at least 8 points); the closing vertex is not repeated."""
    q = np.vstack([p, p[:1]])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
    total = float(s[-1])
    n = max(int(round(total / step)), 8)
    t = np.arange(n) * (total / n)
    return np.column_stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])])


def _turns(q: np.ndarray, k: int) -> np.ndarray:
    """Per point of a closed polyline, the turn in degrees between the
    direction over the ``k`` points before and the ``k`` points after."""
    a = q - np.roll(q, k, axis=0)
    b = np.roll(q, -k, axis=0) - q
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    dot = (a * b).sum(axis=1)
    return np.degrees(np.abs(np.arctan2(cross, dot)))


def _find_corners(q: np.ndarray, step: float) -> list[int]:
    """Indices of the corners of a closed polyline sampled every ``step``
    source pixels, ascending: where the direction of travel measured over 1.5
    px before and after turns by more than 40 degrees, the sharpest only within
    2 px. The turn is measured on a copy blurred by 0.6 px, so that a wobble
    that is no corner does not count as one."""
    n = len(q)
    seen = ndimage.gaussian_filter1d(q, _CORNER_SEEN_SIGMA_PX / step, axis=0, mode="wrap")
    k = max(1, int(round(_CORNER_REACH_PX / step)))
    if n <= 2 * k + 1:
        return []
    turn = _turns(seen, k)
    least = max(_CORNER_TURN_DEG, float(np.median(turn)) + _CORNER_OVER_TYPICAL_DEG)
    near = max(1, int(round(_CORNER_NEIGHBOURHOOD_PX / step)))
    taken: list[int] = []
    for i in np.argsort(-turn, kind="stable"):
        if turn[i] <= least:
            break
        if all(min((i - j) % n, (j - i) % n) >= near for j in taken):
            taken.append(int(i))
    return sorted(taken)


def _smooth_run(run: np.ndarray, sigma: float) -> np.ndarray:
    """A run of points (both ends held fixed) smoothed along its length by a
    Gaussian of ``sigma`` samples. The straight line between the ends is taken
    off first and the rest is mirrored upside-down beyond each end, so the ends
    stay where they are and a straight run stays straight."""
    m = len(run) - 1
    if m < 3:
        return run
    t = (np.arange(m + 1) / m)[:, None]
    chord = run[:1] + t * (run[-1:] - run[:1])
    rest = run - chord
    pad = int(np.ceil(3.0 * sigma)) + 1
    ext = np.pad(rest, ((pad, pad), (0, 0)), mode="reflect", reflect_type="odd")
    ext = ndimage.gaussian_filter1d(ext, sigma, axis=0, mode="constant", truncate=3.0)
    out = chord + ext[pad : pad + m + 1]
    out[0], out[-1] = run[0], run[-1]
    return out


def _fit_line(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = pts.mean(axis=0)
    d = np.linalg.svd(pts - c, full_matrices=False)[2][0]
    return c, d


def _sharpen_corner(out: np.ndarray, ci: int, before: int, after: int, step: float) -> None:
    """Put the corner point ``ci`` of ``out`` where the lines through the
    smoothed points on either side of it meet (they are straight there, so the
    meeting point is the real corner even when resampling cut it a little).
    ``before`` and ``after`` are the numbers of samples to the neighbouring
    corners. Done only for a corner whose sides are long enough to give a line
    and which would move by at most 1 px."""
    n = len(out)
    lo, hi = int(round(0.6 / step)), int(round(min(2.5, 0.5 * step * min(before, after)) / step))
    if hi - lo < 2:
        return
    left = out[[(ci - j) % n for j in range(lo, hi + 1)]]
    right = out[[(ci + j) % n for j in range(lo, hi + 1)]]
    c1, d1 = _fit_line(left)
    c2, d2 = _fit_line(right)
    det = d1[0] * (-d2[1]) - d1[1] * (-d2[0])
    if abs(det) < 0.4:          # under about 24 degrees between the sides: no sharp corner
        return
    rhs = c2 - c1
    t1 = (rhs[0] * (-d2[1]) - rhs[1] * (-d2[0])) / det
    x = c1 + t1 * d1
    if float(np.hypot(*(x - out[ci]))) <= _CORNER_REFINE_PX:
        out[ci] = x


def smooth_keeping_corners(points: np.ndarray, px: float) -> np.ndarray:
    """Smooth a closed outline, keeping its real corners sharp.

    ``points`` is a closed polyline in millimetres (the closing vertex is not
    repeated) and ``px`` is the size of one SOURCE pixel in millimetres. The
    line is re-sampled every 0.5 source pixels. A corner is where the direction
    of travel, measured over 1.5 source pixels before and after, turns by more
    than 40 degrees and by 10 degrees more than at a typical point of the loop
    (a small circle turns as much everywhere, so it has no corner). The
    sharpest point within 2 source pixels is the corner; two corners exactly 2
    pixels apart, as at the end of a 2 pixel stroke, are both kept.
    Between neighbouring corners x and y are smoothed along the line with a
    Gaussian of sigma 1.2 source pixels, the two corner ends held fixed; a
    corner is then set where the straight sides next to it meet. A loop with no
    corner is smoothed all the way round and scaled back about its centre so
    that its area is kept. No point moves more than 1.5 source pixels. Returns
    the new closed polyline in millimetres (more points than the input)."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2) / px
    if len(p) < 3:
        return np.asarray(points, dtype=np.float64)
    q = _resample_closed(p, _STEP_PX)
    n = len(q)
    step = float(np.hypot(*(q[1] - q[0]))) if n > 1 else _STEP_PX
    step = max(step, 1e-9)
    sigma = _SMOOTH_SIGMA_PX / step
    corners = _find_corners(q, step)
    if not corners:
        out = ndimage.gaussian_filter1d(q, sigma, axis=0, mode="wrap")
        a0, a1 = curves.polygon_area(q), curves.polygon_area(out)
        if a0 > 0 and a1 > 0:
            c = out.mean(axis=0)
            out = c + (out - c) * np.sqrt(a0 / a1)
    else:
        out = q.copy()
        gaps = []
        for j, c in enumerate(corners):
            nxt = corners[(j + 1) % len(corners)]
            m = (nxt - c) % n or n
            gaps.append(m)
            idx = (c + np.arange(m + 1)) % n
            run = _smooth_run(q[idx], sigma)
            out[idx[:-1]] = run[:-1]
        for j, c in enumerate(corners):
            _sharpen_corner(out, c, gaps[j - 1], gaps[j], step)
    move = out - q
    dist = np.hypot(move[:, 0], move[:, 1])
    far = dist > _MAX_MOVE_PX
    if far.any():
        out[far] = q[far] + move[far] * (_MAX_MOVE_PX / dist[far])[:, None]
    return out * px


# ------------------------------------------------------------------ tracing


def _snap_to_page(out: np.ndarray, src: np.ndarray, width_mm: float, height_mm: float, px: float) -> np.ndarray:
    """``out``, a smoothed copy of the closed outline ``src``, with the points
    that belong to a stretch of ``src`` lying on a page side put back exactly
    on that side. Smoothing moves such points a little off the side near a page
    corner, and a stroke that is not exactly on the edge is not recognised as
    the picture's border. A point of ``out`` belongs to the side when it is
    within half a source pixel of it and within 1.5 source pixels of a point of
    ``src`` that is on the side."""
    out = out.copy()
    for axis, value in ((0, 0.0), (0, width_mm), (1, 0.0), (1, height_mm)):
        on = src[np.abs(src[:, axis] - value) < 1e-6]
        if not len(on):
            continue
        near_side = np.abs(out[:, axis] - value) <= 0.5 * px
        if not near_side.any():
            continue
        d, _ = cKDTree(on).query(out[near_side])
        idx = np.flatnonzero(near_side)[d <= _MAX_MOVE_PX * px]
        out[idx, axis] = value
    return out


def trace_logo(image: Image.Image, prep: PrepSettings, settings: ToneSettings) -> Document:
    """A logo as a Tone layers document, worked out from the picture's own
    pixels (a logo is often small, and every pixel counts).

    Crop, rotation and flips of ``prep`` are applied and its page size used;
    transparency goes onto ``prep.background``; the picture is enlarged by a
    whole factor (6000 px over its longer side, 1 to 4, Lanczos); the ink
    strength (:func:`ink_strength`) is worked out on the enlarged picture, with
    more than 2 greys and ``settings.keep_letters_empty`` the large fills set to
    0 (:func:`large_fills`; not when ``prep.invert``),
    turned round (1 - strength) when ``prep.invert``, and blurred by 0.45
    source pixels. When both page sizes are given the picture is centred on
    that page and the rest is bare material. The tonal settings of ``prep`` are
    not used.

    The picture is then split into ``settings.levels`` greys at even steps of
    strength (k / levels, k = 1 .. levels - 1; ``settings.thresholds`` is not
    used) and made into bands and layers as :func:`tone.trace_tones` does:
    ``settings.stacking`` and ``settings.outline`` as for a photograph, the same
    layer names, colours and "tone" figures, lightest layer first and the
    darkest in black. Nothing else is smoothed and there is no minimum feature
    width; shapes under 2 x 2 source pixels are dropped. Every outline goes
    through :func:`smooth_keeping_corners` and is then fitted with curves
    (corners over 35 degrees kept, tolerance 0.15 source pixels). With 2 greys
    the result is one black layer. Document.meta also has "subject": "logo"."""
    wmm, hmm = page_size_mm(image.width, image.height, prep)
    pic = _flat_rgb(_orient(image, prep), prep.background)
    ph, pw = pic.shape[:2]
    up = int(min(max(round(_LOGO_TARGET_PX / max(pw, ph)), 1), _LOGO_MAX_UP))
    if up > 1:
        pic = np.asarray(Image.fromarray(pic).resize((pw * up, ph * up), Image.LANCZOS))
    strength = ink_strength(pic)
    if settings.keep_letters_empty and settings.levels > 2 and not prep.invert:
        strength[large_fills(strength)] = 0.0
    if prep.invert:
        strength = 1.0 - strength
    ih, iw = strength.shape
    if prep.width_mm is not None and prep.height_mm is not None:
        # a forced page: the picture keeps its shape, centred, with bare material around it
        s = min(wmm / iw, hmm / ih)
        canvas_w, canvas_h = max(iw, int(round(wmm / s))), max(ih, int(round(hmm / s)))
        padded = np.zeros((canvas_h, canvas_w), dtype=np.float32)
        y0, x0 = (canvas_h - ih) // 2, (canvas_w - iw) // 2
        padded[y0 : y0 + ih, x0 : x0 + iw] = strength
        strength = padded
    h, w = strength.shape
    ppm = w / wmm
    hmm_page = h / ppm
    px = up / ppm                       # one source pixel, in millimetres
    grey = (1.0 - ndimage.gaussian_filter(strength, _LOGO_BLUR_PX * up)).astype(np.float32)
    prepared = Prepared(grey, wmm, hmm_page, ppm)

    levels = settings.levels
    splits = [k / levels for k in range(1, levels)]          # of grey, which is 1 - strength
    z = np.pad(np.pad(grey, 1, mode="edge"), 1, mode="constant", constant_values=1.0)
    gen = contourpy.contour_generator(z=z, line_type=contourpy.LineType.Separate)
    min_area = (_LOGO_MIN_SHAPE_PX * px) ** 2
    contours: list[list[Subpath]] = []
    polylines: list[list[Subpath]] = []
    for t in splits:
        # a flat area of exactly this strength counts as the stronger band
        polys: list[np.ndarray] = []
        for loop in gen.lines(float(t) + _LEVEL_NUDGE):
            p = tone._clean_loop(np.asarray(loop, dtype=np.float64), ppm, wmm, hmm_page)
            if p is None or curves.polygon_area(p) < min_area:
                continue
            polys.append(_snap_to_page(smooth_keeping_corners(p, px), p, wmm, hmm_page, px))
        if settings.curves:
            subs = curves.fit_beziers_fast(polys, _LOGO_TOL_PX * px, closed=True, corner_angle_deg=_LOGO_CORNER_DEG)
        else:
            subs = [Subpath(curves.simplify(p, _LOGO_TOL_PX * px, closed=True), closed=True, curved=False)
                    for p in polys]
        # (the fitted points are not clipped to the page: a curve's control points
        # lie outside the curve, and moving them would bend it)
        contours.append(subs)
        polylines.append([Subpath(p, closed=True, curved=False) for p in polys])

    n = levels - 1
    colors = layer_colors(n)
    regions = tone.band_regions(contours, settings.stacking)
    tones = tone.band_tones(splits)
    layers: list[Layer] = []
    for i in range(1, n + 1):  # i = 1 is the lightest engraved band
        band = n - i
        grey_tone = tones[band]
        layers.append(Layer(
            name=f"Tone {i} of {n} - {int(round((1.0 - grey_tone) * 100))}% dark",
            color=colors[i - 1], mode="fill", subpaths=regions[band],
            meta={"kind": "tone", "band": band, "tone": grey_tone, "stacking": settings.stacking},
        ))
    meta = {"mode": "tone", "thresholds": list(splits), "levels": levels, "subject": "logo"}
    if settings.outline:
        outline = BandSettings(simplify_mm=px)      # outline_layer fits to 0.35 x this
        outline.curves = settings.curves
        layers.append(tone.outline_layer(polylines, prepared, outline, tone.outline_color([l.color for l in layers])))
        meta["outline"] = True
    return Document(width_mm=wmm, height_mm=hmm_page, layers=layers, meta=meta)
