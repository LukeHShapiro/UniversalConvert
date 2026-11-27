"""Tests for universalconvert.filters.

Every check is against an independent fact: an analytic image with a known
answer, a brute-force optimum, a property that must hold for any input
(monotonicity, duality), or a real photograph. None of them re-derives a value
from the code under test.
"""

from __future__ import annotations

import itertools
import time

import numpy as np
import pytest
import skimage.data as skdata
from PIL import Image
from scipy import ndimage

from universalconvert import filters
from universalconvert.filters import (
    edge_preserving_smooth,
    flatten_regions,
    limit_feature_width,
    local_contrast,
    natural_thresholds,
)


# ----------------------------------------------------------------- helpers


def _photo(name: str, width: int) -> np.ndarray:
    raw = skdata.camera() if name == "camera" else skdata.astronaut()
    im = Image.fromarray(raw)
    height = round(im.height * width / im.width)
    im = im.resize((width, height), Image.LANCZOS).convert("L")
    return np.asarray(im, dtype=np.float32) / 255.0


def _crossing(profile: np.ndarray, level: float) -> float:
    """First sub-pixel position where a rising profile reaches ``level``."""
    idx = np.where((profile[:-1] < level) & (profile[1:] >= level))[0]
    assert len(idx) > 0, "profile never crosses the level"
    i = int(idx[len(idx) // 2])
    return i + (level - profile[i]) / (profile[i + 1] - profile[i])


def _rise_and_crossing(profile: np.ndarray, height: float) -> tuple[float, float]:
    p = profile / height
    return _crossing(p, 0.9) - _crossing(p, 0.1), _crossing(p, 0.5)


def _noisy_step(h: int = 300, w: int = 400, sigma: float = 0.05, seed: int = 5):
    rng = np.random.default_rng(seed)
    step = np.zeros((h, w), np.float32)
    step[:, w // 2 :] = 0.5
    return step + rng.normal(0, sigma, (h, w)).astype(np.float32)


def _noisy_flat(h: int = 300, w: int = 400, sigma: float = 0.05, seed: int = 4):
    rng = np.random.default_rng(seed)
    return (0.5 + rng.normal(0, sigma, (h, w))).astype(np.float32)


def _n_regions(grey: np.ndarray, levels: int = 5) -> int:
    """Connected components across the bands of an even-level threshold."""
    bands = np.minimum((grey * levels).astype(int), levels - 1)
    return sum(ndimage.label(bands == k)[1] for k in range(levels))


def _within_group_ss(grey: np.ndarray, thresholds) -> float:
    """Sum of squared deviations from each group's own mean tone."""
    v = np.asarray(grey, dtype=np.float64).ravel()
    group = np.searchsorted(np.asarray(thresholds), v, side="right")
    ss = 0.0
    for k in np.unique(group):
        x = v[group == k]
        ss += float(((x - x.mean()) ** 2).sum())
    return ss


def _is_valid_threshold_list(t, levels: int) -> bool:
    if len(t) != levels - 1:
        return False
    if not all(0.0 < v < 1.0 for v in t):
        return False
    return all(b - a >= 0.01 for a, b in zip(t[:-1], t[1:]))


# ------------------------------------------------- edge_preserving_smooth


def test_smooth_radius_zero_is_a_copy():
    g = _photo("camera", 120)
    out = edge_preserving_smooth(g, 0)
    assert out is not g
    assert out.dtype == np.float32 and out.shape == g.shape
    assert np.array_equal(out, g)
    assert np.array_equal(edge_preserving_smooth(g, -2), g)


def test_smooth_never_modifies_input_and_is_deterministic():
    g = _noisy_step(80, 100)
    before = g.copy()
    a = edge_preserving_smooth(g, 3)
    b = edge_preserving_smooth(g, 3)
    assert np.array_equal(g, before)
    assert np.array_equal(a, b)
    assert a.dtype == np.float32 and a.min() >= 0.0 and a.max() <= 1.0


def test_smooth_flat_noise_is_flattened():
    out = edge_preserving_smooth(_noisy_flat(), 3)
    interior = out[10:-10, 10:-10]
    assert interior.std() < 0.02
    assert abs(float(out.mean()) - 0.5) < 0.01  # level preserved


def test_smooth_more_radius_is_never_noisier():
    flat = _noisy_flat(200, 200)
    stds = [float(edge_preserving_smooth(flat, r).std()) for r in (0.5, 1, 2, 3, 5, 8)]
    assert stds[0] < flat.std()
    for a, b in zip(stds[:-1], stds[1:]):
        assert b <= a + 1e-4, stds


def test_smooth_keeps_noisy_step_edge_sharp_and_in_place():
    step = _noisy_step()
    w = step.shape[1]
    out = edge_preserving_smooth(step, 3)
    centre = w // 2 - 0.5  # the true edge, in pixel-centre coordinates
    # Column-averaged profile, and the same measurement row by row.
    rise, cross = _rise_and_crossing(out.mean(axis=0)[w // 2 - 20 : w // 2 + 20], 0.5)
    assert rise <= 2.5
    assert abs(cross + w // 2 - 20 - centre) < 0.5
    rows = []
    for r in range(10, step.shape[0] - 10, 10):
        rr, cc = _rise_and_crossing(out[r, w // 2 - 20 : w // 2 + 20], 0.5)
        rows.append((rr, cc + w // 2 - 20 - centre))
    rows = np.array(rows)
    assert np.median(rows[:, 0]) <= 2.5
    assert np.abs(rows[:, 1]).max() < 0.5
    # The Gaussian that gives the same noise reduction is far wider.
    blurred = ndimage.gaussian_filter(step, 3)
    g_rise, _ = _rise_and_crossing(blurred.mean(axis=0)[w // 2 - 20 : w // 2 + 20], 0.5)
    assert g_rise > 3 * rise


def test_smooth_edge_contrast_decides_what_is_kept():
    # A 0.1-high square of 9 px: kept when edge_contrast is below its height,
    # erased when edge_contrast is well above it.
    g = np.full((60, 60), 0.4, np.float32)
    g[25:34, 25:34] = 0.5
    keep = edge_preserving_smooth(g, 3, edge_contrast=0.02)
    lose = edge_preserving_smooth(g, 3, edge_contrast=0.4)
    # (The solver stops early for speed, so an "erased" feature keeps a faint
    # residue: here about a quarter of its height, against nearly all of it kept.)
    assert keep[29, 29] - keep[5, 5] > 0.08
    assert lose[29, 29] - lose[5, 5] < 0.04


def test_smooth_speed_on_a_large_image():
    big = _noisy_flat(1200, 1500)
    start = time.perf_counter()
    edge_preserving_smooth(big, 3)
    elapsed = time.perf_counter() - start
    assert elapsed < 4.0  # contract: about 2 s; the margin is for a busy machine


@pytest.mark.parametrize("name", ["camera", "astronaut"])
def test_smooth_beats_gaussian_blur_on_photographs(name):
    g = _photo(name, 800)
    gauss = ndimage.gaussian_filter(g, 2.5)
    smooth = edge_preserving_smooth(g, 2.5)
    # Edge sharpness: mean gradient magnitude along the strongest edges of the
    # ORIGINAL picture. The Gaussian flattens them; the smoother must not.
    gy, gx = np.gradient(ndimage.gaussian_filter(g, 1.5))
    mag = np.hypot(gx, gy)
    strong = mag > np.quantile(mag, 0.98)

    def edge_strength(img):
        iy, ix = np.gradient(img)
        return float(np.hypot(ix, iy)[strong].mean())

    assert edge_strength(smooth) > 1.3 * edge_strength(gauss)
    # Texture is still reduced: fewer separate tone regions than the original.
    assert _n_regions(smooth) < 0.6 * _n_regions(g)
    # And it is a genuine smoothing, not a no-op.
    assert np.abs(smooth - g).mean() > 0.002
    assert 0.0 <= smooth.min() and smooth.max() <= 1.0


# ---------------------------------------------------------- local_contrast


def test_local_contrast_amount_zero_is_a_copy():
    g = _photo("astronaut", 200)
    out = local_contrast(g, 0.0)
    assert out is not g and out.dtype == np.float32
    assert np.array_equal(out, g)


def test_local_contrast_constant_image_stays_constant():
    for v in (0.0, 0.3, 0.77, 1.0):
        out = local_contrast(np.full((90, 120), v, np.float32), 1.0)
        assert np.abs(out - v).max() < 0.02


def test_local_contrast_blends_linearly_and_leaves_input_alone():
    g = _photo("camera", 160)
    before = g.copy()
    full = local_contrast(g, 1.0)
    half = local_contrast(g, 0.5)
    assert np.array_equal(g, before)
    assert np.abs(full - g).max() > 0.05  # it really does something
    assert np.allclose(half, 0.5 * (g + full), atol=2e-6)
    assert np.array_equal(full, local_contrast(g, 1.0))


def test_local_contrast_raises_detail_in_a_dim_region_beside_a_bright_one():
    rng = np.random.default_rng(2)
    g = np.empty((240, 320), np.float32)
    g[:, :160] = 0.85 + rng.normal(0, 0.05, (240, 160))  # bright, textured
    g[:, 160:] = 0.15 + rng.normal(0, 0.01, (240, 160))  # dim, nearly flat
    g = np.clip(g, 0, 1).astype(np.float32)
    out = local_contrast(g, 1.0)
    region = (slice(40, 200), slice(200, 300))
    assert out[region].std() > 2.0 * g[region].std()
    # A smaller neighbourhood is allowed too.
    assert local_contrast(g, 1.0, tile_px=30)[region].std() > 2.0 * g[region].std()


def test_local_contrast_on_a_photo_lifts_the_shadows_detail():
    g = _photo("camera", 512)
    out = local_contrast(g, 1.0)
    coat = (slice(200, 380), slice(0, 70))  # dark jacket: nearly black in the original
    assert out[coat].std() > g[coat].std()
    assert out.dtype == np.float32 and 0.0 <= out.min() and out.max() <= 1.0


# ------------------------------------------------------ natural_thresholds


@pytest.mark.parametrize("tones", [[0.1, 0.4], [0.05, 0.5, 0.9], [0.1, 0.3, 0.55, 0.9], [0.0, 0.2, 0.5, 0.7, 1.0]])
def test_thresholds_fall_between_well_separated_tones(tones):
    img = np.repeat(np.array(tones, np.float32), 40)[None, :].repeat(8, 0)
    t = natural_thresholds(img, len(tones))
    assert _is_valid_threshold_list(t, len(tones))
    for k, v in enumerate(t):
        assert tones[k] < v < tones[k + 1], (tones, t)


def test_thresholds_follow_tone_populations_not_just_range():
    # 90 % of the pixels are in a narrow dark cluster; a few are bright.
    rng = np.random.default_rng(0)
    dark = np.clip(rng.normal(0.2, 0.01, 9000), 0, 1)
    bright = np.clip(rng.normal(0.9, 0.01, 1000), 0, 1)
    img = np.concatenate([dark, bright]).astype(np.float32).reshape(100, 100)
    (t,) = natural_thresholds(img, 2)
    assert 0.3 < t < 0.8  # between the clusters, i.e. nowhere near the dark cluster's tail


def test_thresholds_degenerate_inputs_still_valid():
    for img in (
        np.full((30, 30), 0.5, np.float32),
        np.zeros((30, 30), np.float32),
        np.ones((30, 30), np.float32),
        np.repeat(np.array([0.2, 0.8], np.float32), 450).reshape(30, 30),  # 2 tones, 6 levels
    ):
        for levels in (2, 3, 6, 9):
            t = natural_thresholds(img, levels)
            assert _is_valid_threshold_list(t, levels), (levels, t)
    assert natural_thresholds(np.full((9, 9), 0.5, np.float32), 1) == []


def test_thresholds_with_fewer_tones_than_levels_still_separate_the_tones():
    img = np.repeat(np.array([0.2, 0.8], np.float32), 450).reshape(30, 30)
    t = natural_thresholds(img, 5)
    assert _is_valid_threshold_list(t, 5)
    assert any(0.2 < v < 0.8 for v in t)


def test_thresholds_match_brute_force_optimum_on_a_trimodal_histogram():
    rng = np.random.default_rng(9)
    v = np.concatenate(
        [rng.normal(0.15, 0.03, 4000), rng.normal(0.5, 0.05, 3000), rng.normal(0.85, 0.04, 2000)]
    ).clip(0, 1)
    img = v.astype(np.float32).reshape(90, 100)
    t = natural_thresholds(img, 3)
    # Exhaustive search over every pair of 256-bin cut points.
    cuts = np.arange(1, 256) / 256.0
    best = min(_within_group_ss(img, c) for c in itertools.combinations(cuts[::2], 2))
    ours = _within_group_ss(img, t)
    assert ours <= best * 1.02


@pytest.mark.parametrize("name", ["camera", "astronaut"])
def test_thresholds_beat_even_and_quantile_splits_on_photographs(name):
    g = _photo(name, 256)
    levels = 5
    t = natural_thresholds(g, levels)
    assert _is_valid_threshold_list(t, levels)
    even = [k / levels for k in range(1, levels)]
    quant = list(np.quantile(g, [k / levels for k in range(1, levels)]))
    assert _within_group_ss(g, t) < _within_group_ss(g, even)
    assert _within_group_ss(g, t) < _within_group_ss(g, quant)
    assert t == natural_thresholds(g.copy(), levels)  # deterministic


# --------------------------------------------------- limit_feature_width


def test_limit_width_small_widths_are_a_copy():
    g = _photo("camera", 100)
    for w in (0, 1, 1.49):
        out = limit_feature_width(g, w)
        assert out is not g and np.array_equal(out, g)


def test_limit_width_removes_thin_lines_of_either_polarity():
    dark_line = np.ones((60, 60), np.float32)
    dark_line[:, 29:31] = 0.0  # 2 px dark line on white
    light_line = np.zeros((60, 60), np.float32)
    light_line[29:31, :] = 1.0  # 2 px light line on black
    out_d = limit_feature_width(dark_line, 4)
    out_l = limit_feature_width(light_line, 4)
    assert np.abs(out_d - 1.0).max() < 1e-6
    assert np.abs(out_l - 0.0).max() < 1e-6
    # ...and a wider width keeps them (the width really is the knob).
    assert limit_feature_width(dark_line, 1.5).min() == 0.0


def test_limit_width_keeps_wide_bars_within_one_pixel():
    g = np.ones((80, 80), np.float32)
    g[:, 30:40] = 0.0  # 10 px dark bar
    g[10:20, 50:75] = 0.5  # 10 px tall mid-tone bar
    for w in (4, 6):
        out = limit_feature_width(g, w)
        dark_width = int((out[40, :] < 0.5).sum())
        assert abs(dark_width - 10) <= 1
        mid_height = int((np.abs(out[:, 62] - 0.5) < 0.25).sum())
        assert abs(mid_height - 10) <= 1
    inv = limit_feature_width(1.0 - g, 6)  # light bar on dark
    assert abs(int((inv[40, :] > 0.5).sum()) - 10) <= 1


def test_limit_width_is_monotone():
    rng = np.random.default_rng(11)
    a = ndimage.gaussian_filter(rng.random((70, 90)).astype(np.float32), 1.0)
    for w in (3, 5, 7):
        for _ in range(3):
            b = np.clip(a + rng.random(a.shape).astype(np.float32) * 0.3, 0, 1)
            lo, hi = limit_feature_width(a, w), limit_feature_width(b, w)
            assert (hi - lo).min() >= -1e-6, w


def test_limit_width_treats_light_and_dark_alike():
    g = _photo("astronaut", 160)
    f = limit_feature_width(g, 5)
    f_inverted = limit_feature_width(1.0 - g, 5)
    assert np.abs((1.0 - f) - f_inverted).max() < 1e-6


def test_limit_width_thresholded_shapes_have_no_thin_parts():
    g = _photo("camera", 400)
    w = 6
    out = limit_feature_width(g, w)
    probe = filters._disc(0.6 * w)  # a disc a good deal smaller than w
    for level in (0.2, 0.4, 0.6, 0.8):
        for mask, base in ((out > level, g > level), (out <= level, g <= level)):
            changed = ndimage.binary_opening(mask, structure=probe) != mask
            changed_base = ndimage.binary_opening(base, structure=probe) != base
            assert changed.mean() < 0.005, (level, changed.mean())
            assert changed.sum() < changed_base.sum() + 1
    # And the picture is still recognisably the same one.
    assert np.abs(out - g).mean() < 0.03


# ----------------------------------------------------------- flatten_regions


def _labelled(g, region_px, merge):
    labels, means = filters._flatten_labels(g, region_px, merge)
    return labels, means


def test_flatten_constant_image_is_one_patch():
    g = np.full((70, 90), 0.42, np.float32)
    for merge in (0.0, 0.5, 1.0):
        out = flatten_regions(g, 10, merge)
        assert out.shape == g.shape and out.dtype == np.float32
        assert np.unique(out).size == 1 and abs(float(out[0, 0]) - 0.42) < 1e-6
        assert len(_labelled(g, 10, merge)[1]) == 1


def test_flatten_fills_each_patch_with_its_mean_and_counts_patches():
    g = _photo("astronaut", 300)
    before = g.copy()
    labels, means = _labelled(g, 12, 0.4)
    out = flatten_regions(g, 12, 0.4)
    assert np.array_equal(g, before)
    assert out.shape == g.shape and out.dtype == np.float32
    n = int(labels.max()) + 1
    assert len(means) == n
    assert np.unique(out).size == n  # one distinct value per patch
    # The fill really is each patch's own mean (independent recomputation).
    for k in (0, n // 3, n - 1):
        sel = labels == k
        assert abs(float(out[sel][0]) - float(g[sel].mean())) < 1e-5
        assert np.ptp(out[sel]) == 0
    # Patches are contiguous: no label appears in two separate pieces.
    for k in np.random.default_rng(0).choice(n, size=min(n, 25), replace=False):
        assert ndimage.label(labels == k)[1] == 1
    assert abs(float(out.mean()) - float(g.mean())) < 0.01  # overall tone preserved
    assert np.array_equal(out, flatten_regions(g, 12, 0.4))  # deterministic


def test_flatten_patch_size_roughly_follows_region_px():
    g = _noisy_flat(400, 400, sigma=0.02)
    labels, _ = _labelled(g, 20, 0.0)
    n = int(labels.max()) + 1
    expected = 400 * 400 / 20**2
    assert 0.5 * expected < n < 2.0 * expected


def test_flatten_larger_merge_never_gives_more_patches():
    g = _photo("camera", 300)
    counts = [len(_labelled(g, 10, m)[1]) for m in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)]
    assert all(b <= a for a, b in zip(counts[:-1], counts[1:])), counts
    assert counts[0] > 5 * counts[-1]  # and the knob has a real range


def test_flatten_boundaries_sit_on_strong_straight_edges():
    h, w = 240, 240
    vertical = np.zeros((h, w), np.float32)
    vertical[:, 97:] = 0.5
    yy, xx = np.mgrid[:h, :w]
    diagonal = ((yy + xx) > 240).astype(np.float32) * 0.6
    for img, side in ((vertical, lambda y, x: x >= 97), (diagonal, lambda y, x: (y + x) > 240)):
        for region in (10, 25):
            labels, _ = _labelled(img, region, 0.0)
            inside = side(yy, xx)
            # No patch straddles the edge by more than 2 px: patches containing
            # pixels from both sides can only touch the edge band.
            both = set(labels[inside].tolist()) & set(labels[~inside].tolist())
            assert not both, (region, both)
            out = flatten_regions(img, region, 0.0)
            # Output tone steps exactly where the input does (within the rasters' 2 px).
            row = out[120]
            jump = np.flatnonzero(np.abs(np.diff(row)) > 0.2)
            assert len(jump) == 1
            true_x = 96 if img is vertical else 240 - 120 - 1
            assert abs(int(jump[0]) - true_x) <= 2


def test_flatten_never_merges_across_a_strong_edge():
    # Two flat halves 0.5 apart: even at merge = 1 (readily) they stay apart,
    # because the tones differ by more than the largest merge tolerance.
    g = np.zeros((100, 100), np.float32)
    g[:, 50:] = 0.5
    out = flatten_regions(g, 12, 1.0)
    assert np.unique(out).size == 2
    assert np.allclose(out[:, :50], 0.0) and np.allclose(out[:, 50:], 0.5)


def test_flatten_speed_on_a_large_picture():
    g = _photo("astronaut", 1200)
    start = time.perf_counter()
    out = flatten_regions(g, 12, 0.5)
    elapsed = time.perf_counter() - start
    assert out.shape == g.shape
    assert elapsed < 8.0  # contract: about 5 s


def test_flatten_reduces_region_count_on_a_photograph():
    g = _photo("astronaut", 600)
    flat = flatten_regions(g, 14, 0.4)
    assert _n_regions(flat) < 0.25 * _n_regions(g)
    # It is still the same picture: mean absolute error well under one band (0.2).
    assert np.abs(flat - g).mean() < 0.08
