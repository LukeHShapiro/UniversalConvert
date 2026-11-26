"""Tests for universalconvert.prep: every adjustment is checked against its
documented formula applied by hand to known pixel values."""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image
from skimage import data

from universalconvert.prep import Prepared, page_size_mm, prepare, to_grey
from universalconvert.settings import DEFAULT_WIDTH_MM, PrepSettings


def grey_image(arr: np.ndarray) -> Image.Image:
    """8-bit greyscale Pillow image from a [0, 1] array."""
    return Image.fromarray(np.rint(np.asarray(arr) * 255).astype(np.uint8), "L")


def plain(**kw) -> PrepSettings:
    """Settings with the automatic step off, so one adjustment is isolated."""
    kw.setdefault("auto_levels", False)
    return PrepSettings(**kw)


RAMP = np.tile(np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]), (3, 1))  # 3 rows x 6 cols


def run_ramp(**kw) -> np.ndarray:
    """Prepare the ramp at 1 px/mm and its native size, so no resampling."""
    s = plain(width_mm=6, **kw)
    p = prepare(grey_image(RAMP), s, 1.0)
    assert p.grey.shape == (3, 6)
    return p.grey[0]


# -- to_grey -------------------------------------------------------------


def test_to_grey_rec709_weights():
    for rgb, expect in [
        ((255, 0, 0), 0.2126),
        ((0, 255, 0), 0.7152),
        ((0, 0, 255), 0.0722),
        ((255, 255, 255), 1.0),
        ((0, 0, 0), 0.0),
    ]:
        g = to_grey(Image.new("RGB", (2, 2), rgb))
        assert g.dtype == np.float32 and g.shape == (2, 2)
        assert g == pytest.approx(expect, abs=1e-6)


def test_to_grey_alpha_composited_on_background():
    img = Image.new("RGBA", (2, 1), (0, 0, 0, 255))
    img.putpixel((1, 0), (0, 0, 0, 0))  # transparent black
    white = to_grey(img)
    assert white[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert white[0, 1] == pytest.approx(1.0, abs=1e-6)
    grey_bg = to_grey(img, background=(51, 51, 51))
    assert grey_bg[0, 1] == pytest.approx(0.2, abs=1e-6)
    half = Image.new("RGBA", (1, 1), (0, 0, 0, 128))
    assert to_grey(half)[0, 0] == pytest.approx(1 - 128 / 255, abs=1e-6)


def test_to_grey_other_modes():
    assert to_grey(Image.new("L", (1, 1), 128))[0, 0] == pytest.approx(128 / 255, abs=1e-6)
    assert to_grey(Image.new("1", (1, 1), 1))[0, 0] == pytest.approx(1.0, abs=1e-6)
    pal = Image.new("P", (1, 1), 0)
    pal.putpalette([255, 0, 0] + [0] * 765)
    assert to_grey(pal)[0, 0] == pytest.approx(0.2126, abs=1e-6)
    cmyk = Image.new("CMYK", (1, 1), (0, 0, 0, 0))
    assert to_grey(cmyk)[0, 0] == pytest.approx(1.0, abs=1e-6)
    sixteen = Image.fromarray(np.array([[0, 65535, 32768]], dtype=np.uint16))
    assert to_grey(sixteen)[0] == pytest.approx([0.0, 1.0, 32768 / 65535], abs=1e-5)


# -- page size -----------------------------------------------------------


def test_page_size_rules():
    assert page_size_mm(200, 100, PrepSettings()) == pytest.approx((DEFAULT_WIDTH_MM, DEFAULT_WIDTH_MM / 2))
    assert page_size_mm(200, 100, PrepSettings(width_mm=50)) == pytest.approx((50, 25))
    assert page_size_mm(200, 100, PrepSettings(height_mm=50)) == pytest.approx((100, 50))
    assert page_size_mm(200, 100, PrepSettings(width_mm=30, height_mm=70)) == (30, 70)


def test_page_size_follows_crop_and_rotation():
    s = PrepSettings(width_mm=40, crop=(0.0, 0.0, 0.5, 1.0))  # 100 x 100 px left half
    assert page_size_mm(200, 100, s) == pytest.approx((40, 40))
    s = PrepSettings(width_mm=40, rotate=90)  # 200x100 becomes 100x200
    assert page_size_mm(200, 100, s) == pytest.approx((40, 80))
    s = PrepSettings(width_mm=40, rotate=180)
    assert page_size_mm(200, 100, s) == pytest.approx((40, 20))
    s = PrepSettings(height_mm=60, rotate=270, crop=(0.0, 0.0, 1.0, 0.5))  # 200x50 -> 50x200
    assert page_size_mm(200, 100, s) == pytest.approx((15, 60))


# -- adjustments, each against its formula --------------------------------


def test_identity_when_everything_is_off():
    out = run_ramp()
    assert out == pytest.approx(RAMP[0], abs=1 / 255 / 2 + 1e-6)


def test_brightness():
    assert run_ramp(brightness=0.3) == pytest.approx(np.clip(RAMP[0] + 0.3, 0, 1), abs=0.003)
    assert run_ramp(brightness=-0.5) == pytest.approx(np.clip(RAMP[0] - 0.5, 0, 1), abs=0.003)


def test_contrast_formula():
    for c in (0.5, -0.5, 0.9):
        want = np.clip((RAMP[0] - 0.5) * math.tan((c + 1) * math.pi / 4) + 0.5, 0, 1)
        assert run_ramp(contrast=c) == pytest.approx(want, abs=0.003)
    assert run_ramp(contrast=-1.0) == pytest.approx(0.5, abs=0.003)  # flat grey
    hard = run_ramp(contrast=1.0)
    assert hard[1] == 0.0 and hard[4] == 1.0 and hard[0] == 0.0 and hard[5] == 1.0


def test_gamma_formula():
    for g in (2.0, 0.5):
        assert run_ramp(gamma=g) == pytest.approx(RAMP[0] ** (1 / g), abs=0.003)
    assert run_ramp(gamma=2.0)[2] > RAMP[0][2]  # above 1 lightens midtones


def test_invert():
    assert run_ramp(invert=True) == pytest.approx(1 - RAMP[0], abs=0.003)


def test_adjustment_order_brightness_before_contrast_before_gamma():
    v = RAMP[0]
    b = np.clip(v + 0.1, 0, 1)
    c = np.clip((b - 0.5) * math.tan(1.25 * math.pi / 4) + 0.5, 0, 1)
    g = c ** (1 / 1.5)
    want = 1 - g
    got = run_ramp(brightness=0.1, contrast=0.25, gamma=1.5, invert=True)
    assert got == pytest.approx(want, abs=0.005)


def test_auto_levels_stretches_percentiles():
    rng = np.random.default_rng(1)
    arr = 0.3 + 0.4 * rng.random((100, 100))
    arr[0, :5] = 0.0  # a few outliers below the 1st / above the 99th percentile
    arr[1, :5] = 1.0
    img = grey_image(arr)
    src = np.asarray(img, dtype=np.float64) / 255
    p = prepare(img, PrepSettings(width_mm=100, auto_levels=True), 1.0)
    lo, hi = np.percentile(src, [1, 99])
    want = np.clip((src - lo) / (hi - lo), 0, 1)
    assert p.grey == pytest.approx(want, abs=1e-5)
    assert p.grey.min() == 0.0 and p.grey.max() == 1.0


def test_auto_levels_noop_on_flat_image():
    p = prepare(Image.new("L", (10, 10), 100), PrepSettings(width_mm=10), 1.0)
    assert p.grey == pytest.approx(100 / 255, abs=1e-6)


def test_sharpen_boosts_edges_and_leaves_flat_alone():
    arr = np.zeros((20, 20))
    arr[:, 10:] = 0.6
    arr[:, :10] = 0.3
    img = grey_image(arr)
    flat = prepare(img, plain(width_mm=20), 1.0).grey
    sharp = prepare(img, plain(width_mm=20, sharpen=1.0), 1.0).grey
    assert sharp[10, 10] > flat[10, 10] + 0.05  # light side of the edge overshoots up
    assert sharp[10, 9] < flat[10, 9] - 0.05
    assert sharp[10, 0] == pytest.approx(flat[10, 0], abs=1e-3)  # far from the edge
    f = prepare(Image.new("L", (8, 8), 77), plain(width_mm=8, sharpen=1.0), 1.0).grey
    assert f == pytest.approx(77 / 255, abs=1e-5)


# -- geometry ---------------------------------------------------------------


def marked_image() -> Image.Image:
    """40 wide x 20 high, white, with a black 4x4 block at the top-left."""
    arr = np.ones((20, 40))
    arr[:4, :4] = 0.0
    return grey_image(arr)


def where_dark(grey: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(grey < 0.5)
    return float(xs.mean()), float(ys.mean())


def test_rotate_is_clockwise():
    base = prepare(marked_image(), plain(width_mm=40), 1.0).grey
    assert base.shape == (20, 40) and where_dark(base) == (1.5, 1.5)
    r90 = prepare(marked_image(), plain(width_mm=20, rotate=90), 1.0).grey
    assert r90.shape == (40, 20)
    assert where_dark(r90) == (17.5, 1.5)  # top-left went to top-right
    r180 = prepare(marked_image(), plain(width_mm=40, rotate=180), 1.0).grey
    assert where_dark(r180) == (37.5, 17.5)
    r270 = prepare(marked_image(), plain(width_mm=20, rotate=270), 1.0).grey
    assert r270.shape == (40, 20)
    assert where_dark(r270) == (1.5, 37.5)  # top-left went to bottom-left


def test_flips():
    fh = prepare(marked_image(), plain(width_mm=40, flip_h=True), 1.0).grey
    assert where_dark(fh) == (37.5, 1.5)
    fv = prepare(marked_image(), plain(width_mm=40, flip_v=True), 1.0).grey
    assert where_dark(fv) == (1.5, 17.5)


def test_flip_applies_after_rotate():
    # rotate 90 then flip_h: top-left -> top-right -> top-left
    out = prepare(marked_image(), plain(width_mm=20, rotate=90, flip_h=True), 1.0).grey
    assert where_dark(out) == (1.5, 1.5)


def test_crop():
    arr = np.ones((10, 20))
    arr[:, 10:] = 0.0  # right half black
    img = grey_image(arr)
    left = prepare(img, plain(width_mm=10, crop=(0.0, 0.0, 0.5, 1.0)), 1.0).grey
    assert left.shape == (10, 10) and left.min() == 1.0
    right = prepare(img, plain(width_mm=10, crop=(0.5, 0.0, 1.0, 1.0)), 1.0).grey
    assert right.shape == (10, 10) and right.max() == 0.0
    mid = prepare(img, plain(width_mm=10, crop=(0.25, 0.0, 0.75, 0.5)), 1.0).grey
    assert mid.shape == (round(10 * 5 / 10), 10) and mid[:, :5].min() == 1.0 and mid[:, 5:].max() == 0.0


def test_shape_matches_page_times_resolution():
    img = Image.new("L", (123, 77), 90)
    for ppm in (1.0, 4.0, 10.0, 12.5):
        for s in (PrepSettings(), PrepSettings(width_mm=33.3), PrepSettings(height_mm=21.0),
                  PrepSettings(width_mm=50, height_mm=20, rotate=90)):
            p = prepare(img, s, ppm)
            w, h = page_size_mm(123, 77, s)
            assert (p.width_mm, p.height_mm) == pytest.approx((w, h))
            assert p.grey.shape == (round(h * ppm), round(w * ppm))
            assert p.px_per_mm == ppm and p.grey.dtype == np.float32
            assert 0.0 <= p.grey.min() and p.grey.max() <= 1.0


def test_forced_size_fits_centres_and_pads_with_white():
    img = Image.new("L", (40, 20), 0)  # black, 2:1
    p = prepare(img, plain(width_mm=40, height_mm=40), 1.0)
    assert p.grey.shape == (40, 40)
    assert p.grey[10:30, :].max() == 0.0  # picture fills the width, centred vertically
    assert p.grey[:10, :].min() == 1.0 and p.grey[30:, :].min() == 1.0
    # tall page, wide picture, with invert: margins are still bare material
    q = prepare(img, plain(width_mm=40, height_mm=40, invert=True), 1.0)
    assert q.grey[10:30, :].min() == 1.0 and q.grey[:10, :].min() == 1.0
    # a picture that does not fit the other way round
    t = prepare(Image.new("L", (20, 40), 0), plain(width_mm=40, height_mm=20), 1.0)
    assert t.grey.shape == (20, 40)
    assert t.grey[:, 15:25].max() == 0.0 and t.grey[:, :10].min() == 1.0 and t.grey[:, 30:].min() == 1.0


def test_downsampling_is_antialiased():
    checker = (np.indices((64, 64)).sum(axis=0) % 2).astype(float)
    p = prepare(grey_image(checker), plain(width_mm=16), 1.0)  # 4x shrink
    assert p.grey.shape == (16, 16)
    assert p.grey[2:-2, 2:-2] == pytest.approx(0.5, abs=0.05)


def test_background_for_transparency_reaches_output():
    img = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    p = prepare(img, plain(width_mm=4, background=(0, 0, 0)), 1.0)
    assert p.grey.max() == 0.0
    p = prepare(img, plain(width_mm=4), 1.0)
    assert p.grey.min() == 1.0


# -- a real photograph -------------------------------------------------------


def test_camera_photograph():
    cam = Image.fromarray(data.camera())
    s = PrepSettings(width_mm=100)
    p = prepare(cam, s, 8.0)
    assert isinstance(p, Prepared)
    assert p.grey.shape == (800, 800) and (p.width_mm, p.height_mm) == (100.0, 100.0)
    ref = np.asarray(cam, dtype=np.float64) / 255
    lo, hi = np.percentile(ref, [1, 99])
    # compare against an independent block-average downsample of the stretched original
    stretched = np.clip((ref - lo) / (hi - lo), 0, 1)
    small = stretched.reshape(256, 2, 256, 2).mean(axis=(1, 3))
    got = np.asarray(Image.fromarray(p.grey, "F").resize((256, 256), Image.BOX))
    assert np.abs(got - small).mean() < 0.02
    # adjustments change the picture in the expected directions
    light = prepare(cam, PrepSettings(width_mm=100, brightness=0.2), 4.0).grey
    base = prepare(cam, PrepSettings(width_mm=100), 4.0).grey
    assert light.mean() > base.mean() + 0.1
    inv = prepare(cam, PrepSettings(width_mm=100, invert=True), 4.0).grey
    assert inv == pytest.approx(1 - base, abs=1e-5)


def test_colour_photograph_uses_luma():
    ast = data.astronaut()
    p = prepare(Image.fromarray(ast), plain(width_mm=51.2), 10.0)
    assert p.grey.shape == (512, 512)
    luma = (ast.astype(np.float64) @ np.array([0.2126, 0.7152, 0.0722])) / 255
    assert p.grey.mean() == pytest.approx(luma.mean(), abs=0.01)
