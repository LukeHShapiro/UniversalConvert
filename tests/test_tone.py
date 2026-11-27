"""Tests for universalconvert.tone.

Traced documents are checked by rendering them with universalconvert.rasterize
(which shares no code with the tracer) and comparing with analytic shapes or
with direct thresholding of the smoothed image.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage
from skimage import data

from universalconvert import filters, tone as tone_module
from universalconvert.curves import polygon_area
from universalconvert.model import Document, Subpath
from universalconvert.palette import layer_colors
from universalconvert.rasterize import fill_coverage, render_tone
from universalconvert.settings import BandSettings, ToneSettings
from universalconvert.tone import (
    band_regions,
    band_tones,
    compute_thresholds,
    smooth_grey,
    threshold_contours,
    trace_tones,
)
from universalconvert.prep import Prepared


def prepared(grey: np.ndarray, ppm: float = 10.0) -> Prepared:
    g = np.asarray(grey, dtype=np.float32)
    return Prepared(g, g.shape[1] / ppm, g.shape[0] / ppm, ppm)


def trace(grey, ppm=10.0, **kw) -> Document:
    s = ToneSettings(**kw)
    p = prepared(grey, ppm)
    return trace_tones(p, s, layer_colors(s.levels - 1))


def coverage(layer, doc, ppm) -> np.ndarray:
    return fill_coverage(layer, doc.width_mm, doc.height_mm, ppm) > 0.5


def layer_area(layer, doc, ppm: float = 10.0) -> float:
    """Even-odd area of a layer in mm^2, from the independent renderer at 4x
    supersampling."""
    cov = fill_coverage(layer, doc.width_mm, doc.height_mm, ppm, supersample=4)
    return float(cov.sum()) / ppm**2


def dist_to_polyline(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    a, b = poly, np.roll(poly, -1, axis=0)
    d = b - a
    l2 = np.maximum((d * d).sum(1), 1e-300)
    out = np.empty(len(points))
    for lo in range(0, len(points), 256):
        p = points[lo : lo + 256, None, :]
        t = np.clip(((p - a) * d).sum(2) / l2, 0, 1)
        out[lo : lo + 256] = np.hypot(*(p - (a + t[..., None] * d)).transpose(2, 0, 1)).min(axis=1)
    return out


def disc_image(n=200, r_px=60.0, cx=100.0, cy=100.0, inner=None) -> np.ndarray:
    yy, xx = np.mgrid[0:n, 0:n] + 0.5
    rr = np.hypot(xx - cx, yy - cy)
    img = np.ones((n, n), dtype=np.float32)
    img[rr < r_px] = 0.0
    if inner is not None:
        img[rr < inner] = 1.0
    return img


# -- thresholds and tones --------------------------------------------------


def test_even_thresholds():
    for n in (2, 3, 6, 16):
        t = compute_thresholds(np.zeros((2, 2)), BandSettings(levels=n, thresholds="even"))
        assert t == pytest.approx([k / n for k in range(1, n)])
        assert len(t) == n - 1


def test_natural_is_the_default_and_uses_filters_natural_thresholds():
    assert BandSettings().thresholds == "natural"
    cam = data.camera()[::4, ::4].astype(np.float32) / 255
    for n in (2, 4, 6):
        t = compute_thresholds(cam, BandSettings(levels=n))
        assert t == filters.natural_thresholds(cam, n)
        assert len(t) == n - 1 and all(0 < v < 1 for v in t)


def test_natural_thresholds_fall_between_flat_tones():
    # Four well-separated flat tones with very unequal areas: the thresholds sit
    # in the gaps between them, so each tone lands alone in a band.
    img = np.empty((100, 100), dtype=np.float32)
    img[:, :10], img[:, 10:30], img[:, 30:70], img[:, 70:] = 0.05, 0.3, 0.6, 0.95
    t = compute_thresholds(img, BandSettings(levels=4, thresholds="natural"))
    assert 0.05 < t[0] < 0.3 and 0.3 < t[1] < 0.6 and 0.6 < t[2] < 0.95
    doc = trace_tones(prepared(img), ToneSettings(levels=4, smooth_mm=0.0, min_feature_mm=0.0, curves=False),
                      layer_colors(3))
    # every tone lands alone in its own band: band areas are the tone areas
    # (a 100 px wide page is 10 mm, so a column of 10 px is 1 mm wide, 10 mm high)
    areas = {l.meta["band"]: layer_area(l, doc) for l in doc.layers}
    assert [round(areas[b]) for b in (0, 1, 2)] == [10, 20, 40]
    assert 3 not in areas


def test_explicit_thresholds_returned_as_given():
    t = compute_thresholds(np.zeros((2, 2)), BandSettings(levels=4, thresholds=[0.1, 0.5, 0.6]))
    assert t == [0.1, 0.5, 0.6]


def test_balanced_thresholds_are_quantiles():
    ramp = np.tile(np.linspace(0, 1, 1000), (10, 1))
    t = compute_thresholds(ramp, BandSettings(levels=5, thresholds="balanced"))
    assert t == pytest.approx([0.2, 0.4, 0.6, 0.8], abs=0.002)
    # a skewed image: quantiles follow the data
    skew = np.tile(np.linspace(0, 1, 1000) ** 3, (10, 1))
    t = compute_thresholds(skew, BandSettings(levels=4, thresholds="balanced"))
    assert t == pytest.approx([0.25**3, 0.5**3, 0.75**3], abs=0.003)


@pytest.mark.parametrize("value", [0.0, 0.3, 1.0])
@pytest.mark.parametrize("levels", [2, 6, 16])
def test_balanced_thresholds_on_flat_image_are_valid(value, levels):
    flat = np.full((20, 20), value)
    t = compute_thresholds(flat, BandSettings(levels=levels, thresholds="balanced"))
    assert len(t) == levels - 1
    assert all(0 < v < 1 for v in t)
    assert all(b - a >= 0.01 for a, b in zip(t, t[1:]))


def test_band_tones():
    assert band_tones([0.25, 0.5, 0.75]) == pytest.approx([0.125, 0.375, 0.625])
    assert band_tones([0.5]) == pytest.approx([0.25])
    assert band_tones([]) == []


# -- analytic images --------------------------------------------------------


@pytest.mark.parametrize("curves", [False, True])
def test_disc_area_and_boundary(curves):
    ppm = 10.0
    doc = trace(disc_image(), ppm, levels=2, curves=curves, smooth_mm=0.1, min_area_mm2=0.01)
    assert len(doc.layers) == 1
    layer = doc.layers[0]
    assert len(layer.subpaths) == 1 and layer.subpaths[0].closed
    assert layer.subpaths[0].curved == curves
    r = 6.0  # mm
    assert layer_area(layer, doc) == pytest.approx(np.pi * r * r, rel=0.01)
    pts = layer.subpaths[0].flatten(0.002)
    radii = np.hypot(pts[:, 0] - 10.0, pts[:, 1] - 10.0)
    assert radii.min() > r - 0.06 and radii.max() < r + 0.06
    assert np.mean(coverage(layer, doc, ppm)) * 400 == pytest.approx(np.pi * r * r, rel=0.01)


@pytest.mark.parametrize("curves", [False, True])
def test_ring_has_outer_contour_and_hole(curves):
    ppm = 10.0
    img = disc_image(r_px=80, inner=40)
    doc = trace(img, ppm, levels=2, curves=curves, smooth_mm=0.1, min_area_mm2=0.01)
    layer = doc.layers[0]
    assert len(layer.subpaths) == 2
    areas = sorted(abs(s.signed_area(0.002)) for s in layer.subpaths)
    assert areas[1] == pytest.approx(np.pi * 64, rel=0.01)
    assert areas[0] == pytest.approx(np.pi * 16, rel=0.015)
    cov = coverage(layer, doc, ppm)
    assert cov.sum() / ppm**2 == pytest.approx(np.pi * (64 - 16), rel=0.01)
    assert not cov[100, 100] and cov[100, 100 + 60]  # the hole is empty, the ring filled


def test_linear_gradient_bands_have_known_areas_and_edges():
    ppm = 10.0
    w = 400
    ramp = np.tile((np.arange(w) + 0.5) / w, (100, 1))  # grey = x / width
    doc = trace(ramp, ppm, levels=4, stacking="separate", smooth_mm=0.25, curves=False)
    page_w, page_h = 40.0, 10.0
    assert doc.meta["thresholds"] == pytest.approx([0.25, 0.5, 0.75])
    assert [l.meta["band"] for l in doc.layers] == [2, 1, 0]  # lightest first
    for layer in doc.layers:
        b = layer.meta["band"]
        x0, x1 = b * 0.25 * page_w, (b + 1) * 0.25 * page_w
        assert layer_area(layer, doc) == pytest.approx((x1 - x0) * page_h, rel=0.01)
        cols = np.flatnonzero(coverage(layer, doc, ppm).any(axis=0))
        assert cols[0] / ppm == pytest.approx(x0, abs=0.1) and (cols[-1] + 1) / ppm == pytest.approx(x1, abs=0.1)
        assert layer.bbox()[1] == 0.0 and layer.bbox()[3] == pytest.approx(page_h)
    # the darkest band touches the left page edge exactly
    darkest = doc.layers[-1]
    assert darkest.bbox()[0] == 0.0
    # cumulative layers are the full dark side
    cdoc = trace(ramp, ppm, levels=4, stacking="cumulative", smooth_mm=0.25, curves=False)
    for layer in cdoc.layers:
        b = layer.meta["band"]
        assert layer_area(layer, cdoc) == pytest.approx((b + 1) * 0.25 * page_w * page_h, rel=0.01)


def test_regions_touching_the_page_edge_are_closed_and_reach_it():
    img = np.ones((100, 200), dtype=np.float32)
    img[:, :70] = 0.0  # left third black, full height
    img[:15, 150:] = 0.0  # a block in the top-right corner
    for curves in (False, True):
        doc = trace(img, 10.0, levels=2, curves=curves, smooth_mm=0.05, min_area_mm2=0.01)
        layer = doc.layers[0]
        assert doc.problems() == []
        assert all(s.closed for s in layer.subpaths)
        assert len(layer.subpaths) == 2
        box = layer.bbox()
        assert box[0] == 0.0 and box[1] == 0.0 and box[2] == pytest.approx(20.0) and box[3] == pytest.approx(10.0)
        cov = coverage(layer, doc, 10.0)
        want = img < 0.5
        assert (cov != want).mean() < 0.005
        assert cov[50, 0] and cov[0, 199] and cov[99, 0]  # edge pixels are inside


def test_flat_images():
    ppm = 10.0
    white = trace(np.ones((80, 120)), ppm, levels=5)
    assert len(white.layers) == 4 and all(l.is_empty for l in white.layers)
    black = trace(np.zeros((80, 120)), ppm, levels=5, stacking="cumulative", curves=False)
    for layer in black.layers:  # everything is at least as dark as every band
        assert layer_area(layer, black) == pytest.approx(12.0 * 8.0)
    blacks = trace(np.zeros((80, 120)), ppm, levels=5, stacking="separate", curves=False)
    by_band = {l.meta["band"]: l for l in blacks.layers}
    assert layer_area(by_band[0], blacks) == pytest.approx(96.0)
    assert all(by_band[b].is_empty for b in (1, 2, 3))
    mid = trace(np.full((80, 120), 0.3), ppm, levels=4, stacking="separate")
    by_band = {l.meta["band"]: l for l in mid.layers}  # 0.3 lies in band 1 of 4
    assert layer_area(by_band[1], mid) == pytest.approx(96.0, rel=1e-3)
    assert by_band[0].is_empty and by_band[2].is_empty


def test_noise_does_not_crash_and_gives_valid_layers():
    rng = np.random.default_rng(0)
    noise = rng.random((150, 200)).astype(np.float32)
    for curves in (False, True):
        for stacking in ("separate", "cumulative"):
            doc = trace(noise, 10.0, levels=6, curves=curves, stacking=stacking, smooth_mm=0.1)
            assert doc.problems() == []
            assert len(doc.layers) == 5
            for layer in doc.layers:
                for s in layer.subpaths:
                    assert s.closed and s.is_finite()
                    assert abs(s.signed_area(0.01)) >= 0.0
    # min_area is honoured even on noise
    big = trace(noise, 10.0, levels=3, curves=False, smooth_mm=0.1, min_area_mm2=2.0)
    for layer in big.layers:
        for s in layer.subpaths:
            assert polygon_area(s.points) >= 2.0 - 1e-9


@pytest.mark.parametrize("levels", [2, 3, 16])
def test_level_counts_names_colours_and_meta(levels):
    cam = data.camera()[::4, ::4].astype(np.float32) / 255
    s = ToneSettings(levels=levels)
    cols = layer_colors(levels - 1)
    doc = trace_tones(prepared(cam), s, cols)
    n = levels - 1
    assert len(doc.layers) == n
    assert doc.meta["levels"] == levels and len(doc.meta["thresholds"]) == n
    assert doc.meta["mode"] == "tone"
    tones = band_tones(doc.meta["thresholds"])
    for i, layer in enumerate(doc.layers, start=1):
        assert layer.color == cols[i - 1] and layer.mode == "fill"
        assert layer.meta["kind"] == "tone" and layer.meta["band"] == n - i
        assert layer.meta["tone"] == pytest.approx(tones[n - i])
        assert layer.meta["stacking"] == "separate"
        pct = round((1 - tones[n - i]) * 100)
        assert layer.name == f"Tone {i} of {n} - {pct}% dark"
    assert doc.problems() == []
    assert (doc.width_mm, doc.height_mm) == pytest.approx((12.8, 12.8))


def test_threshold_modes_through_trace():
    cam = data.camera()[::2, ::2].astype(np.float32) / 255
    even = trace(cam, 5.0, levels=4, thresholds="even")
    assert even.meta["thresholds"] == pytest.approx([0.25, 0.5, 0.75])
    bal = trace(cam, 5.0, levels=4, thresholds="balanced")
    t = bal.meta["thresholds"]
    assert t == pytest.approx(np.quantile(cam, [0.25, 0.5, 0.75]), abs=0.01)
    given = trace(cam, 5.0, levels=4, thresholds=[0.2, 0.3, 0.9])
    assert given.meta["thresholds"] == [0.2, 0.3, 0.9]
    # balanced bands cover similar areas of the picture
    smooth = ndimage.gaussian_filter(cam, 0.25 * 5.0, mode="nearest")
    shares = [((smooth < b) & (smooth >= a)).mean() for a, b in zip([0] + t, t + [9])]
    assert max(shares[:3]) - min(shares[:3]) < 0.1


# -- smoothing and the feature-width limit ---------------------------------


def _noisy_step(seed=0, noise=0.05):
    rng = np.random.default_rng(seed)
    img = np.full((120, 160), 0.25, dtype=np.float64)
    img[:, 80:] = 0.75
    return np.clip(img + rng.normal(0, noise, img.shape), 0, 1).astype(np.float32)


def _rise_px(profile):
    """10-90 % rise width of a rising step, by linear interpolation."""
    lo, hi = profile[:20].mean(), profile[-20:].mean()
    u = (profile - lo) / (hi - lo)
    x = np.arange(len(u))
    return np.interp(0.9, u[60:100], x[60:100]) - np.interp(0.1, u[60:100], x[60:100])


def test_smooth_grey_without_smoothing_or_feature_limit_is_the_picture_itself():
    img = _noisy_step()
    for mode in ("blur", "edge"):
        s = BandSettings(smoothing=mode, smooth_mm=0.0, min_feature_mm=0.0)
        assert np.array_equal(smooth_grey(prepared(img), s), img)


def test_blur_smoothing_is_a_gaussian_of_sigma_smooth_mm():
    img = _noisy_step()
    s = BandSettings(smoothing="blur", smooth_mm=0.3, min_feature_mm=0.0)
    want = ndimage.gaussian_filter(img, 0.3 * 10.0, mode="nearest")
    assert np.allclose(smooth_grey(prepared(img, 10.0), s), want, atol=1e-6)


def test_edge_smoothing_flattens_noise_but_keeps_the_edge_sharp():
    img = _noisy_step()
    p = prepared(img, 10.0)
    edge = smooth_grey(p, BandSettings(smoothing="edge", smooth_mm=0.3, min_feature_mm=0.0))
    blur = smooth_grey(p, BandSettings(smoothing="blur", smooth_mm=0.3, min_feature_mm=0.0))
    # flat sides: much less noise than the input
    assert edge[:, :60].std() < 0.5 * img[:, :60].std()
    # rows averaged: the step is far sharper than a blur of the same size, and
    # the 50 % crossing has not moved
    e_rise, b_rise = _rise_px(edge.mean(axis=0)), _rise_px(blur.mean(axis=0))
    # (edge smoothing ends with a 1.2 px finishing blur, chosen to keep node
    # counts down, so the step is about 4 px wide; the plain blur's is about 7.7)
    assert e_rise < 4.5 and e_rise < 0.6 * b_rise
    x = np.arange(160)
    cross = np.interp(0.5, (edge.mean(axis=0)[60:100] - 0.25) / 0.5, x[60:100])
    assert abs(cross - 79.5) < 0.6


def test_a_noisy_disc_traces_to_a_clean_circle_under_edge_smoothing():
    rng = np.random.default_rng(3)
    img = disc_image(r_px=60.0)
    noisy = np.clip(0.25 + 0.5 * img + rng.normal(0, 0.06, img.shape), 0, 1).astype(np.float32)
    doc = trace(noisy, 10.0, levels=2, thresholds=[0.5], curves=False, smoothing="edge", smooth_mm=0.3)
    layer = doc.layers[0]
    assert len(layer.subpaths) == 1
    pts = layer.subpaths[0].points
    radii = np.hypot(pts[:, 0] - 10.0, pts[:, 1] - 10.0)
    assert radii.min() > 5.75 and radii.max() < 6.25
    assert layer_area(layer, doc) == pytest.approx(np.pi * 36, rel=0.02)


def test_min_feature_removes_thin_lines_and_gaps_but_keeps_wide_bars():
    ppm = 10.0
    img = np.ones((120, 200), dtype=np.float32)
    img[:, 20:22] = 0.0  # a 0.2 mm dark line
    img[:, 50:70] = 0.0  # a 2 mm dark bar
    img[:, 100:140] = 0.0  # a dark block with a 0.2 mm light slit
    img[:, 119:121] = 1.0
    kw = dict(levels=2, thresholds=[0.5], curves=False, smooth_mm=0.0, min_area_mm2=0.0, simplify_mm=0.0)
    off = trace(img, ppm, min_feature_mm=0.0, **kw)
    on = trace(img, ppm, min_feature_mm=0.5, **kw)
    cov_off, cov_on = coverage(off.layers[0], off, ppm), coverage(on.layers[0], on, ppm)
    assert cov_off[60, 20] and not cov_on[60, 20]  # the line is gone
    assert cov_on[60, 50] and cov_on[60, 69] and not cov_on[60, 48]  # the bar keeps its width
    assert (cov_on[:, 50:70].sum(axis=1) == 20).all()
    assert not cov_off[60, 119] and cov_on[60, 119]  # the slit is closed up
    # a limit under 1.5 px does nothing at all
    same = trace(img, ppm, min_feature_mm=0.1, **kw)
    assert np.array_equal(coverage(same.layers[0], same, ppm), cov_off)


def test_min_feature_is_monotone_so_bands_stay_nested():
    cam = data.camera()[::2, ::2].astype(np.float32) / 255
    s = BandSettings(smooth_mm=0.2, min_feature_mm=0.5)
    a = smooth_grey(prepared(cam, 5.0), s)
    b = smooth_grey(prepared(np.minimum(cam + 0.1, 1.0), 5.0), s)
    assert (a <= b + 1e-5).all()


# -- speck and pinhole removal, simplification -----------------------------


def test_min_area_removes_specks_and_pinholes():
    img = np.ones((200, 200), dtype=np.float32)
    img[40:140, 40:140] = 0.0  # a 10 mm square
    img[60:62, 60:62] = 1.0  # a 0.2 x 0.2 mm pinhole inside
    img[170:172, 170:172] = 0.0  # a 0.2 x 0.2 mm speck outside
    img[100:130, 100:130] = 1.0  # a big 3 mm hole stays
    kw = dict(levels=2, curves=False, smooth_mm=0.0, simplify_mm=0.0, min_feature_mm=0.0)
    keep = trace(img, 10.0, min_area_mm2=0.0, **kw).layers[0]
    assert len(keep.subpaths) == 4
    clean = trace(img, 10.0, min_area_mm2=0.15, **kw).layers[0]
    assert len(clean.subpaths) == 2
    areas = sorted(abs(s.signed_area()) for s in clean.subpaths)
    assert areas == pytest.approx([9.0, 100.0], rel=0.02)
    # the pinhole is gone, so its pixels are filled
    assert coverage(clean, trace(img, 10.0, **kw), 10.0)[60, 60]


def test_simplify_keeps_edges_within_tolerance_and_reduces_nodes():
    cam = data.camera().astype(np.float32) / 255
    cam = np.asarray(Image.fromarray(cam, "F").resize((500, 500), Image.LANCZOS))
    p = prepared(cam, 5.0)
    raw = threshold_contours(p, [0.5], BandSettings(levels=2, simplify_mm=0.0, min_area_mm2=0.2, smooth_mm=0.4))[0]
    for tol in (0.05, 0.2):
        simp = threshold_contours(p, [0.5], BandSettings(levels=2, simplify_mm=tol, min_area_mm2=0.2, smooth_mm=0.4))[0]
        assert len(simp) == len(raw)
        assert sum(len(s.points) for s in simp) < 0.6 * sum(len(s.points) for s in raw)
        for a, b in zip(raw, simp):
            assert len(b.points) >= 3 and b.closed and not b.curved
            assert dist_to_polyline(a.points[::3], b.points).max() <= tol + 1e-9


def test_threshold_contours_are_clipped_closed_polylines_in_mm():
    cam = data.camera()[::2, ::2].astype(np.float32) / 255
    p = prepared(cam, 5.0)
    out = threshold_contours(p, [0.3, 0.6], BandSettings(levels=3))
    assert len(out) == 2
    for subs in out:
        for s in subs:
            assert s.closed and not s.curved and len(s.points) >= 3
            assert s.points.min() >= 0 and s.points[:, 0].max() <= p.width_mm and s.points[:, 1].max() <= p.height_mm
            # min_area is judged on the traced loop; simplifying then moves each
            # edge by at most the tolerance, which can shave a loop's area a little
            tol = BandSettings().simplify_mm * 0.5
            perimeter = np.hypot(*np.diff(np.vstack([s.points, s.points[:1]]), axis=0).T).sum()
            assert polygon_area(s.points) >= 0.15 - perimeter * tol - 1e-9
    # more of the picture is darker than 0.6 than darker than 0.3
    assert sum(polygon_area(s.points) for s in out[1]) > sum(polygon_area(s.points) for s in out[0])


def test_band_regions_composition():
    def sp(i):
        return Subpath(np.array([[0.0, 0], [1, 0], [1, 1]]) + i, closed=True)
    c = [[sp(0)], [sp(1), sp(2)], [sp(3)]]
    sep = band_regions(c, "separate")
    assert [len(x) for x in sep] == [1, 3, 3]
    assert sep[0][0] is c[0][0]
    assert sep[1] == c[1] + c[0] and sep[2] == c[2] + c[1]
    cum = band_regions(c, "cumulative")
    assert cum == c
    with pytest.raises(ValueError):
        band_regions(c, "stacked")


# -- the camera photograph ---------------------------------------------------

PPM = 10.0


def _astronaut():
    ast = data.astronaut().astype(np.float64) @ np.array([0.2126, 0.7152, 0.0722]) / 255
    return np.asarray(Image.fromarray(ast.astype(np.float32), "F").resize((1000, 1000), Image.LANCZOS)).clip(0, 1)


PHOTOS = {"camera": lambda: _camera(), "astronaut": lambda: _astronaut()}


@pytest.fixture(scope="module", params=[(ph, c, st) for ph in PHOTOS for c in (False, True)
                                        for st in ("separate", "cumulative")],
                ids=lambda p: f"{p[0]}-{'curves' if p[1] else 'poly'}-{p[2]}")
def cam_doc(request):
    """A traced photograph under the DEFAULT band settings (edge smoothing,
    natural thresholds, 0.3 mm feature limit)."""
    photo, curves, stacking = request.param
    grey = PHOTOS[photo]()
    s = ToneSettings(levels=6, curves=curves, stacking=stacking)
    return trace_tones(prepared(grey, PPM), s, layer_colors(5)), s, grey


def reference_masks(grey, doc, settings):
    """Direct thresholding of the very picture that was traced (the processed
    picture, from smooth_grey), with no contouring involved."""
    sm = smooth_grey(prepared(grey, PPM), settings)
    th = doc.meta["thresholds"]
    out = {}
    for b, t in enumerate(th):
        lower = (sm >= th[b - 1]) if (b > 0 and settings.stacking == "separate") else True
        out[b] = lower & (sm < t)
    return out


def test_photo_band_iou_matches_direct_thresholding(cam_doc):
    doc, s, grey = cam_doc
    assert (s.smoothing, s.thresholds, s.min_feature_mm) == ("edge", "natural", 0.3)
    refs = reference_masks(grey, doc, s)
    assert doc.problems() == []
    for layer in doc.layers:
        ref = refs[layer.meta["band"]]
        assert ref.sum() > 1000, "test image should populate every band"
        cov = coverage(layer, doc, PPM)
        iou = (cov & ref).sum() / (cov | ref).sum()
        assert iou >= 0.97, (layer.name, iou)
        assert all(sub.closed for sub in layer.subpaths)


def test_photo_separate_bands_neither_overlap_nor_gap(cam_doc):
    doc, s, grey = cam_doc
    if s.stacking != "separate":
        pytest.skip("separate stacking only")
    covs = [coverage(l, doc, PPM) for l in doc.layers]
    total = np.sum(covs, axis=0)
    assert total.max() <= 1, "two bands cover the same pixel"
    # union of the bands is exactly the region of the last threshold
    cdoc = ToneSettings(levels=6, curves=s.curves, stacking="cumulative")
    only = trace_tones(prepared(grey, PPM), cdoc, layer_colors(5))
    darkest_union = coverage(only.layers[0], only, PPM)  # cumulative layer of the lightest band
    assert np.array_equal(total.astype(bool), darkest_union)


def _camera():
    cam = data.camera().astype(np.float32) / 255
    return np.asarray(Image.fromarray(cam, "F").resize((1000, 1000), Image.LANCZOS)).clip(0, 1)


@pytest.mark.parametrize("photo", ["camera", "astronaut"])
@pytest.mark.parametrize("curves", [False, True])
def test_cumulative_and_separate_render_to_the_same_tone_image(photo, curves):
    cam_grey = PHOTOS[photo]()
    p = prepared(cam_grey, PPM)
    sep = trace_tones(p, ToneSettings(levels=6, curves=curves, stacking="separate"), layer_colors(5))
    cum = trace_tones(p, ToneSettings(levels=6, curves=curves, stacking="cumulative"), layer_colors(5))
    a = render_tone(sep, PPM, supersample=1)
    b = render_tone(cum, PPM, supersample=1)
    assert np.array_equal(a, b)
    # and it looks like the picture: mean tone close, strongly correlated
    smooth = ndimage.gaussian_filter(cam_grey, 2.5, mode="nearest")
    assert abs(float(a.mean()) - float(smooth.mean())) < 0.08
    assert np.corrcoef(a.ravel(), smooth.ravel())[0, 1] > 0.95
    # with antialiasing the two stackings still agree to within boundary blending
    a2 = render_tone(sep, PPM, supersample=2)
    b2 = render_tone(cum, PPM, supersample=2)
    assert np.abs(a2 - b2).mean() < 0.01


@pytest.mark.parametrize("photo", ["camera", "astronaut"])
def test_curves_on_and_off_agree_within_tolerance(photo):
    p = prepared(PHOTOS[photo](), PPM)
    poly = trace_tones(p, ToneSettings(levels=6, curves=False, stacking="cumulative"), layer_colors(5))
    bez = trace_tones(p, ToneSettings(levels=6, curves=True, stacking="cumulative"), layer_colors(5))
    assert poly.meta["thresholds"] == bez.meta["thresholds"]
    for lp, lb in zip(poly.layers, bez.layers):
        a, b = coverage(lp, poly, PPM), coverage(lb, bez, PPM)
        assert (a & b).sum() / (a | b).sum() >= 0.97
        assert all(s.curved and s.closed for s in lb.subpaths)
        assert len(lp.subpaths) == len(lb.subpaths)
        # no control point strays beyond the page
        for s in lb.subpaths:
            assert s.points.min() >= 0 and s.points[:, 0].max() <= bez.width_mm and s.points[:, 1].max() <= bez.height_mm


def test_curves_cut_nodes_under_blur_and_never_add_many_under_edge_smoothing():
    p = prepared(_camera(), PPM)
    counts = {}
    for smoothing in ("blur", "edge"):
        for curves in (False, True):
            s = ToneSettings(levels=6, curves=curves, smoothing=smoothing, stacking="cumulative")
            counts[smoothing, curves] = trace_tones(p, s, layer_colors(5)).node_count
    assert counts["blur", True] < 0.9 * counts["blur", False]
    # edge smoothing leaves pixel-scale wiggles that curves cannot remove at the
    # default 0.03 mm tolerance: curves are no better than polylines there, but
    # must not be much worse.
    assert counts["edge", True] <= 1.05 * counts["edge", False]


def test_curves_are_fitted_once_per_threshold_in_one_batch(monkeypatch):
    calls = []
    real = tone_module.fit_beziers_fast

    def spy(polylines, tolerance, closed, *a, **kw):
        calls.append(len(polylines))
        return real(polylines, tolerance, closed, *a, **kw)

    monkeypatch.setattr(tone_module, "fit_beziers_fast", spy)
    p = prepared(_camera()[::2, ::2], 5.0)
    doc = trace_tones(p, ToneSettings(levels=5, curves=True, stacking="cumulative"), layer_colors(4))
    assert len(calls) == 4 and all(c > 0 for c in calls)  # one batch per threshold
    # cumulative layers hold exactly their own threshold's loops, so every loop
    # was fitted once and none twice
    assert calls == [len(l.subpaths) for l in sorted(doc.layers, key=lambda l: l.meta["band"])]


def test_neighbouring_separate_bands_share_identical_geometry():
    p = prepared(_astronaut()[::2, ::2], 5.0)
    cum = trace_tones(p, ToneSettings(levels=5, curves=True, stacking="cumulative"), layer_colors(4))
    sep = trace_tones(p, ToneSettings(levels=5, curves=True, stacking="separate"), layer_colors(4))
    by_band = lambda d: {l.meta["band"]: [s.points.tobytes() for s in l.subpaths] for l in d.layers}
    c, sp = by_band(cum), by_band(sep)
    for k in range(4):
        loops = set(c[k])
        assert loops <= set(sp[k])  # band k's outer boundary
        if k + 1 < 4:
            assert loops <= set(sp[k + 1])  # the same loops, bounding band k+1 from inside
        assert len(sp[k]) == len(c[k]) + (len(c[k - 1]) if k else 0)


def test_astronaut_photograph_traces():
    g = _astronaut()[::2, ::2]
    s = ToneSettings(levels=5, thresholds="balanced", stacking="separate")
    p = prepared(g, 8.0)
    doc = trace_tones(p, s, layer_colors(4))
    assert len(doc.layers) == 4 and doc.problems() == []
    assert sum(l.node_count for l in doc.layers) > 100
    sm = smooth_grey(p, s)
    t = doc.meta["thresholds"]
    for layer in doc.layers:
        b = layer.meta["band"]
        ref = (sm < t[b]) & ((sm >= t[b - 1]) if b > 0 else True)
        cov = coverage(layer, doc, 8.0)
        assert (cov & ref).sum() / (cov | ref).sum() >= 0.95


# -- performance ------------------------------------------------------------


def test_performance_2000x1500_eight_levels():
    ast = data.astronaut().astype(np.float64) @ np.array([0.2126, 0.7152, 0.0722]) / 255
    g = np.asarray(Image.fromarray(ast.astype(np.float32), "F").resize((2000, 1500), Image.LANCZOS)).clip(0, 1)
    p = prepared(g, 20.0)
    for curves, limit in ((False, 10.0), (True, 15.0)):
        t0 = time.time()
        doc = trace_tones(p, ToneSettings(levels=8, curves=curves), layer_colors(7))
        dt = time.time() - t0
        print(f"2000x1500 8 levels curves={curves}: {dt:.2f}s, {doc.node_count} nodes")
        assert dt < limit
        assert len(doc.layers) == 7 and doc.node_count > 1000


# -- lines around the grey regions -------------------------------------------

from universalconvert.palette import LIGHTBURN_LAYERS
from universalconvert.rasterize import line_coverage
from universalconvert.tone import outline_layer


def _outline_doc(grey, ppm=10.0, **kw):
    kw.setdefault("outline", True)
    return trace(grey, ppm, **kw)


def _flat(sub, tol=0.005):
    return sub.flatten(tol)


def _stroke_length(sub) -> float:
    return sub.length(0.005)


def _on_edge_segments(sub, w, h, eps=1e-6) -> int:
    """Segments of a stroke lying on a page side, found with plain comparisons
    rather than the module's own bit sets."""
    p = _flat(sub)
    pairs = list(zip(p[:-1], p[1:]))
    if sub.closed:
        pairs.append((p[-1], p[0]))
    count = 0
    for a, b in pairs:
        if ((abs(a[0]) <= eps and abs(b[0]) <= eps) or (abs(a[0] - w) <= eps and abs(b[0] - w) <= eps)
                or (abs(a[1]) <= eps and abs(b[1]) <= eps) or (abs(a[1] - h) <= eps and abs(b[1] - h) <= eps)):
            count += 1
    return count


@pytest.mark.parametrize("curves", [False, True])
def test_outline_of_a_disc_is_one_closed_circle(curves):
    doc = _outline_doc(disc_image(), levels=2, thresholds="even", curves=curves)
    assert doc.meta["outline"] is True
    layer = doc.layers[-1]
    assert layer.name == "Outlines" and layer.mode == "line"
    # no "tone" key: an outline is a drawn line, not a grey level, so layer
    # lists show no darkness for it (renderers draw a toneless layer dark)
    assert layer.meta == {"kind": "outline"}
    assert len(layer.subpaths) == 1 and layer.subpaths[0].closed
    pts = _flat(layer.subpaths[0])
    r = 6.0  # the true circle: centre (10, 10) mm, radius 6 mm
    assert np.abs(np.hypot(pts[:, 0] - 10.0, pts[:, 1] - 10.0) - r).max() < 0.1
    assert _stroke_length(layer.subpaths[0]) == pytest.approx(2 * np.pi * r, rel=0.02)


@pytest.mark.parametrize("curves", [False, True])
def test_outline_of_a_half_black_picture_is_one_open_stroke_down_the_middle(curves):
    g = np.ones((200, 200), dtype=np.float32)
    g[:, :100] = 0.0
    doc = _outline_doc(g, levels=2, thresholds="even", curves=curves)
    layer = doc.layers[-1]
    assert len(layer.subpaths) == 1
    sub = layer.subpaths[0]
    assert not sub.closed
    assert _stroke_length(sub) == pytest.approx(20.0, rel=0.02)
    assert np.abs(_flat(sub)[:, 0] - 10.0).max() < 0.1
    assert _on_edge_segments(sub, doc.width_mm, doc.height_mm) == 0


@pytest.mark.parametrize("curves", [False, True])
def test_outline_of_nested_tones_is_one_stroke_per_boundary(curves):
    g = np.ones((200, 200), dtype=np.float32)
    yy, xx = np.mgrid[0:200, 0:200] + 0.5
    rr = np.hypot(xx - 100, yy - 100)
    g[rr < 70] = 0.5
    g[rr < 30] = 0.0
    doc = _outline_doc(g, levels=3, thresholds="even", curves=curves)
    layer = doc.layers[-1]
    assert len(layer.subpaths) == 2 and all(s.closed for s in layer.subpaths)
    radii = sorted(float(np.hypot(*(_flat(s) - 10.0).T).mean()) for s in layer.subpaths)
    assert radii == pytest.approx([3.0, 7.0], abs=0.1)
    lengths = sorted(_stroke_length(s) for s in layer.subpaths)
    assert lengths == pytest.approx([2 * np.pi * 3.0, 2 * np.pi * 7.0], rel=0.02)


@pytest.mark.parametrize("curves", [False, True])
def test_outline_of_a_uniform_black_picture_is_empty(curves):
    doc = _outline_doc(np.zeros((100, 100), dtype=np.float32), levels=3, curves=curves)
    layer = doc.layers[-1]
    assert layer.name == "Outlines" and layer.subpaths == []
    assert doc.problems() == []


def test_outline_off_leaves_the_document_as_it_was():
    off = trace(disc_image(), levels=3)
    assert len(off.layers) == 2 and "outline" not in off.meta
    on = _outline_doc(disc_image(), levels=3)
    assert [l.name for l in on.layers[:-1]] == [l.name for l in off.layers]
    assert [l.color for l in on.layers[:-1]] == [l.color for l in off.layers]
    for a, b in zip(on.layers[:-1], off.layers):
        assert len(a.subpaths) == len(b.subpaths)
        assert all(np.array_equal(x.points, y.points) for x, y in zip(a.subpaths, b.subpaths))


def test_outline_colour_is_the_first_palette_colour_nobody_uses():
    doc = _outline_doc(disc_image(), levels=6)
    used = [l.color for l in doc.layers[:-1]]
    expected = next(c for c in LIGHTBURN_LAYERS.values() if c not in used)
    assert doc.layers[-1].color == expected
    assert len({l.color for l in doc.layers}) == len(doc.layers)


def test_outline_layer_without_a_curves_setting_keeps_polylines():
    p = prepared(disc_image())
    s = BandSettings(levels=2, thresholds="even")
    layer = outline_layer(threshold_contours(p, [0.5], s), p, s, (1, 2, 3))
    assert layer.color == (1, 2, 3) and len(layer.subpaths) == 1
    assert not layer.subpaths[0].curved and layer.subpaths[0].closed


def test_outline_on_the_astronaut_is_every_contour_minus_the_page_edge():
    p = prepared(_astronaut(), PPM)
    s = ToneSettings(levels=6, curves=False, outline=True)
    doc = trace_tones(p, s, layer_colors(5))
    w, h = doc.width_mm, doc.height_mm
    layer = doc.layers[-1]
    assert len(doc.layers) == 6 and layer.name == "Outlines"
    assert len({l.color for l in doc.layers}) == 6 and doc.problems() == []

    # independent expectation: each threshold contour's length minus its page-edge parts
    expected = 0.0
    for subs in threshold_contours(p, doc.meta["thresholds"], s):
        for sub in subs:
            for a, b in zip(sub.points, np.roll(sub.points, -1, axis=0)):
                on = ((abs(a[0]) < 1e-6 and abs(b[0]) < 1e-6) or (abs(a[0] - w) < 1e-6 and abs(b[0] - w) < 1e-6)
                      or (abs(a[1]) < 1e-6 and abs(b[1]) < 1e-6) or (abs(a[1] - h) < 1e-6 and abs(b[1] - h) < 1e-6))
                if not on:
                    expected += float(np.hypot(*(b - a)))
    assert expected > 500
    assert sum(_stroke_length(sub) for sub in layer.subpaths) == pytest.approx(expected, rel=1e-6)
    assert all(_on_edge_segments(sub, w, h) == 0 for sub in layer.subpaths)


def test_outline_with_curves_stays_within_the_fitting_tolerance_of_the_polylines():
    p = prepared(_astronaut(), PPM)
    poly = trace_tones(p, ToneSettings(levels=6, curves=False, outline=True), layer_colors(5)).layers[-1]
    curved = trace_tones(p, ToneSettings(levels=6, curves=True, outline=True), layer_colors(5)).layers[-1]
    assert any(sub.curved for sub in curved.subpaths)
    assert sum(sub.node_count for sub in curved.subpaths) < sum(sub.node_count for sub in poly.subpaths)
    ppm, stroke = 20.0, 0.15
    a = line_coverage(poly, 100.0, 100.0, ppm, stroke, 2) > 0.25
    b = line_coverage(curved, 100.0, 100.0, ppm, stroke, 2) > 0.25
    assert a.sum() > 1000
    # every inked pixel of one render lies within the fitting tolerance (plus
    # a pixel and a half of rasterising slack) of the other's ink
    slack = 0.03 + 1.5 / ppm
    assert (ndimage.distance_transform_edt(~a) / ppm)[b].max() <= slack
    assert (ndimage.distance_transform_edt(~b) / ppm)[a].max() <= slack
    assert (a ^ b).sum() / (a | b).sum() < 0.15
