"""Tests for universalconvert.prep: every adjustment is checked against its
documented formula applied by hand to known pixel values."""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage
from skimage import data

from universalconvert import filters
from universalconvert.prep import Prepared, page_size_mm, prepare, prepare_rgb, to_grey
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


# -- local contrast ------------------------------------------------------------


def _dim_beside_bright() -> Image.Image:
    """Left half: a dim, low-contrast texture. Right half: bright with strong detail."""
    rng = np.random.default_rng(1)
    img = np.empty((128, 256), dtype=np.float64)
    img[:, :128] = 0.12 + 0.03 * rng.random((128, 128))
    img[:, 128:] = 0.35 + 0.6 * rng.random((128, 128))
    return grey_image(np.clip(img, 0, 1))


def test_local_contrast_raises_detail_in_the_dim_region_and_zero_changes_nothing():
    img = _dim_beside_bright()
    base = prepare(img, plain(width_mm=256), 1.0).grey
    off = prepare(img, plain(width_mm=256, local_contrast=0.0), 1.0).grey
    assert np.array_equal(base, off)
    on = prepare(img, plain(width_mm=256, local_contrast=1.0), 1.0).grey
    assert on[:, :100].std() > 2.0 * base[:, :100].std()
    half = prepare(img, plain(width_mm=256, local_contrast=0.5), 1.0).grey
    assert base[:, :100].std() < half[:, :100].std() < on[:, :100].std()
    assert 0.0 <= on.min() and on.max() <= 1.0 and on.dtype == np.float32


def test_local_contrast_comes_after_auto_levels_and_before_brightness():
    img = _dim_beside_bright()
    stretched = prepare(img, PrepSettings(width_mm=256), 1.0).grey  # auto levels only
    want = np.clip(filters.local_contrast(stretched, 0.7) + 0.15, 0, 1)
    got = prepare(img, PrepSettings(width_mm=256, local_contrast=0.7, brightness=0.15), 1.0).grey
    assert got == pytest.approx(want, abs=1e-5)
    # had brightness gone first the result would differ visibly
    wrong = filters.local_contrast(np.clip(stretched + 0.15, 0, 1), 0.7)
    assert np.abs(got - wrong).max() > 0.02
    # and auto levels really ran first: the stretched picture spans the range
    assert stretched.min() == pytest.approx(0.0, abs=1e-6) and stretched.max() == pytest.approx(1.0, abs=1e-6)


def test_local_contrast_on_a_photograph():
    cam = Image.fromarray(data.camera())
    base = prepare(cam, PrepSettings(width_mm=64), 4.0).grey
    on = prepare(cam, PrepSettings(width_mm=64, local_contrast=1.0), 4.0).grey
    assert on.shape == base.shape
    # detail is lifted: the average local spread goes up
    spread = lambda a: ndimage.generic_filter(a[::2, ::2], np.std, size=7).mean()
    assert spread(on) > spread(base)


# -- colour picture, aligned with the grey -----------------------------------------------


def _to_grey_u8(rgb: np.ndarray) -> np.ndarray:
    return to_grey(Image.fromarray(rgb, "RGB")).astype(np.float64)


def _aligned(img: Image.Image, s: PrepSettings, ppm: float) -> float:
    """Largest difference, in 8-bit grey levels, between prepare_rgb turned
    into grey and prepare's grey."""
    g = prepare(img, s, ppm).grey
    rgb = prepare_rgb(img, s, ppm)
    assert rgb.dtype == np.uint8 and rgb.shape == g.shape + (3,)
    return float(np.abs(_to_grey_u8(rgb) - g).max() * 255.0)


def _flat(**kw) -> PrepSettings:
    """Every tonal adjustment off."""
    return PrepSettings(auto_levels=False, **kw)


@pytest.mark.parametrize("photo", ["astronaut", "camera"])
@pytest.mark.parametrize(
    "kw, ppm",
    [
        (dict(width_mm=40), 3.0),  # shrinking
        (dict(width_mm=100), 10.0),  # enlarging
        (dict(width_mm=60, height_mm=40, crop=(0.1, 0.2, 0.9, 0.8), rotate=90, flip_h=True), 5.0),
        (dict(width_mm=30, height_mm=70, rotate=270, flip_v=True), 4.0),
        (dict(width_mm=50, height_mm=50, rotate=180, flip_h=True, flip_v=True), 2.0),
    ],
)
def test_prepare_rgb_matches_the_grey_picture_pixel_for_pixel(photo, kw, ppm):
    img = Image.fromarray(data.astronaut() if photo == "astronaut" else np.dstack([data.camera()] * 3))
    assert _aligned(img, _flat(**kw), ppm) <= 2.0


def test_prepare_rgb_hard_coloured_edges_stay_aligned():
    # saturated red / blue: resampling overshoots here, which per-channel
    # clipping would turn into a grey mismatch of several levels
    a = np.zeros((40, 40, 3), np.uint8)
    a[:, :20] = (255, 0, 0)
    a[:, 20:] = (0, 0, 255)
    for width, ppm in ((10, 1.0), (40, 0.5), (100, 1.0)):
        assert _aligned(Image.fromarray(a), _flat(width_mm=width), ppm) <= 2.0


def test_prepare_rgb_ignores_every_tonal_adjustment():
    img = Image.fromarray(data.astronaut()).resize((120, 100))
    base = prepare_rgb(img, _flat(width_mm=60), 2.0)
    for kw in (dict(brightness=0.3), dict(contrast=0.5), dict(gamma=2.0), dict(sharpen=1.0),
               dict(local_contrast=1.0), dict(invert=True), dict(auto_levels=True)):
        s = PrepSettings(width_mm=60, **{"auto_levels": False, **kw})
        assert np.array_equal(prepare_rgb(img, s, 2.0), base), kw


def test_prepare_rgb_keeps_colour_and_follows_crop_rotation_and_flips():
    q = np.zeros((20, 20, 3), np.uint8)
    q[:10, :10] = (255, 0, 0)  # top-left red
    q[:10, 10:] = (0, 255, 0)  # top-right green
    q[10:, :10] = (0, 0, 255)  # bottom-left blue
    q[10:, 10:] = (255, 255, 0)  # bottom-right yellow
    img = Image.fromarray(q)
    corner = lambda a: [tuple(int(v) for v in a[y, x]) for y, x in ((2, 2), (2, -3), (-3, 2), (-3, -3))]
    red, green, blue, yellow = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)
    assert corner(prepare_rgb(img, _flat(width_mm=20), 1.0)) == [red, green, blue, yellow]
    # clockwise quarter turn: top-left goes to top-right, bottom-left to top-left
    assert corner(prepare_rgb(img, _flat(width_mm=20, rotate=90), 1.0)) == [blue, red, yellow, green]
    assert corner(prepare_rgb(img, _flat(width_mm=20, flip_h=True), 1.0)) == [green, red, yellow, blue]
    assert corner(prepare_rgb(img, _flat(width_mm=20, flip_v=True), 1.0)) == [blue, yellow, red, green]
    # crop to the right half, then a pixel is the colour it was
    right = prepare_rgb(img, _flat(width_mm=10, crop=(0.5, 0.0, 1.0, 1.0)), 1.0)
    assert right.shape == (20, 10, 3)
    assert tuple(int(v) for v in right[2, 2]) == green and tuple(int(v) for v in right[-3, 2]) == yellow


def test_prepare_rgb_pads_a_forced_page_with_white_and_composites_transparency():
    img = Image.new("RGB", (40, 20), (200, 0, 0))
    rgb = prepare_rgb(img, _flat(width_mm=40, height_mm=40), 1.0)
    assert rgb.shape == (40, 40, 3)
    assert (rgb[:10] == 255).all() and (rgb[30:] == 255).all() and (rgb[10:30] == (200, 0, 0)).all()
    assert _aligned(img, _flat(width_mm=40, height_mm=40), 1.0) <= 1.0
    # transparent pixels take the background colour, white margins stay white
    clear = Image.new("RGBA", (4, 4), (255, 0, 0, 0))
    out = prepare_rgb(clear, _flat(width_mm=8, height_mm=4, background=(10, 20, 30)), 1.0)
    assert out.shape == (4, 8, 3)
    assert (out[:, 2:6] == (10, 20, 30)).all() and (out[:, :2] == 255).all() and (out[:, 6:] == 255).all()
    half = Image.new("RGBA", (4, 4), (255, 0, 0, 128))
    h = prepare_rgb(half, _flat(width_mm=4, background=(0, 200, 0)), 1.0)
    assert abs(int(h[0, 0, 0]) - 128) <= 1 and abs(int(h[0, 0, 1]) - 100) <= 1 and h[0, 0, 2] == 0
    assert _aligned(half, _flat(width_mm=4, background=(0, 200, 0)), 1.0) <= 1.0


def test_prepare_rgb_of_greyscale_sources_has_equal_channels():
    ramp = grey_image(RAMP)
    rgb = prepare_rgb(ramp, _flat(width_mm=6), 1.0)
    assert rgb.shape == (3, 6, 3)
    assert (rgb[..., 0] == rgb[..., 1]).all() and (rgb[..., 1] == rgb[..., 2]).all()
    assert rgb[0, :, 0].tolist() == [0, 51, 102, 153, 204, 255]
    deep = Image.fromarray((np.arange(12, dtype=np.uint16).reshape(3, 4) * 5000))
    out = prepare_rgb(deep, _flat(width_mm=4), 1.0)
    assert (out[..., 0] == out[..., 2]).all() and out[0, 1, 0] == round(5000 / 65535 * 255)
    with pytest.raises(ValueError):
        prepare_rgb(ramp, _flat(width_mm=6), 0.0)
