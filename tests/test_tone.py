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

from universalconvert.curves import polygon_area
from universalconvert.model import Document, Subpath
from universalconvert.palette import layer_colors
from universalconvert.rasterize import fill_coverage, render_tone
from universalconvert.settings import BandSettings, ToneSettings
from universalconvert.tone import (
    band_regions,
    band_tones,
    compute_thresholds,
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
        t = compute_thresholds(np.zeros((2, 2)), BandSettings(levels=n))
        assert t == pytest.approx([k / n for k in range(1, n)])
        assert len(t) == n - 1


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


# -- speck and pinhole removal, simplification -----------------------------


def test_min_area_removes_specks_and_pinholes():
    img = np.ones((200, 200), dtype=np.float32)
    img[40:140, 40:140] = 0.0  # a 10 mm square
    img[60:62, 60:62] = 1.0  # a 0.2 x 0.2 mm pinhole inside
    img[170:172, 170:172] = 0.0  # a 0.2 x 0.2 mm speck outside
    img[100:130, 100:130] = 1.0  # a big 3 mm hole stays
    kw = dict(levels=2, curves=False, smooth_mm=0.0, simplify_mm=0.0)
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
            assert polygon_area(s.points) >= 0.15 - 1e-9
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


@pytest.fixture(scope="module")
def cam_grey():
    cam = data.camera().astype(np.float32) / 255
    return np.asarray(Image.fromarray(cam, "F").resize((1000, 1000), Image.LANCZOS)).clip(0, 1)


@pytest.fixture(scope="module", params=[(False, "separate"), (False, "cumulative"), (True, "separate"), (True, "cumulative")],
                ids=lambda p: f"{'curves' if p[0] else 'poly'}-{p[1]}")
def cam_doc(request, cam_grey):
    curves, stacking = request.param
    s = ToneSettings(levels=6, curves=curves, stacking=stacking)
    return trace_tones(prepared(cam_grey, PPM), s, layer_colors(5)), s


def reference_masks(grey, doc, stacking, smooth_mm=0.25):
    sm = ndimage.gaussian_filter(grey, smooth_mm * PPM, mode="nearest")
    th = doc.meta["thresholds"]
    out = {}
    for b, t in enumerate(th):
        lower = (sm >= th[b - 1]) if (b > 0 and stacking == "separate") else True
        out[b] = lower & (sm < t)
    return out


def test_camera_band_iou(cam_doc, cam_grey):
    doc, s = cam_doc
    refs = reference_masks(cam_grey, doc, s.stacking)
    assert doc.problems() == []
    for layer in doc.layers:
        ref = refs[layer.meta["band"]]
        assert ref.sum() > 1000, "test image should populate every band"
        cov = coverage(layer, doc, PPM)
        iou = (cov & ref).sum() / (cov | ref).sum()
        assert iou >= 0.97, (layer.name, iou)
        assert all(sub.closed for sub in layer.subpaths)


def test_camera_separate_bands_neither_overlap_nor_gap(cam_doc):
    doc, s = cam_doc
    if s.stacking != "separate":
        pytest.skip("separate stacking only")
    covs = [coverage(l, doc, PPM) for l in doc.layers]
    total = np.sum(covs, axis=0)
    assert total.max() <= 1, "two bands cover the same pixel"
    # union of the bands is exactly the region of the last threshold
    cdoc = ToneSettings(levels=6, curves=s.curves, stacking="cumulative")
    only = trace_tones(prepared(_camera(), PPM), cdoc, layer_colors(5))
    darkest_union = coverage(only.layers[0], only, PPM)  # cumulative layer of the lightest band
    assert np.array_equal(total.astype(bool), darkest_union)


def _camera():
    cam = data.camera().astype(np.float32) / 255
    return np.asarray(Image.fromarray(cam, "F").resize((1000, 1000), Image.LANCZOS)).clip(0, 1)


@pytest.mark.parametrize("curves", [False, True])
def test_cumulative_and_separate_render_to_the_same_tone_image(cam_grey, curves):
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


def test_bezier_matches_polyline_output_within_tolerance(cam_grey):
    p = prepared(cam_grey, PPM)
    poly = trace_tones(p, ToneSettings(levels=6, curves=False, stacking="cumulative"), layer_colors(5))
    bez = trace_tones(p, ToneSettings(levels=6, curves=True, stacking="cumulative"), layer_colors(5))
    assert bez.node_count < poly.node_count
    for lp, lb in zip(poly.layers, bez.layers):
        a, b = coverage(lp, poly, PPM), coverage(lb, bez, PPM)
        assert (a & b).sum() / (a | b).sum() >= 0.97
        assert all(s.curved and s.closed for s in lb.subpaths)
        # no control point strays beyond the page
        for s in lb.subpaths:
            assert s.points.min() >= 0 and s.points[:, 0].max() <= bez.width_mm and s.points[:, 1].max() <= bez.height_mm


def test_astronaut_photograph_traces():
    ast = data.astronaut().astype(np.float64) @ np.array([0.2126, 0.7152, 0.0722]) / 255
    g = np.asarray(Image.fromarray(ast.astype(np.float32), "F").resize((400, 400), Image.LANCZOS)).clip(0, 1)
    doc = trace(g, 8.0, levels=5, thresholds="balanced", stacking="separate")
    assert len(doc.layers) == 4 and doc.problems() == []
    assert sum(l.node_count for l in doc.layers) > 100
    sm = ndimage.gaussian_filter(g, 0.25 * 8.0, mode="nearest")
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
