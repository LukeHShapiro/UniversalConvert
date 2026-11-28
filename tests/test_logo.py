"""Logos: flat artwork traced by the Tone layers style, split by ink strength
(logo.looks_like_logo, logo_ink, ink_strength, is_logo, trace_logo,
smooth_keeping_corners, and the route through pipeline.engrave and the command
line). Synthetic pictures only; no network and no model files."""

from __future__ import annotations

import numpy as np
import pytest
import skimage.data as skdata
from PIL import Image

from universalconvert import logo, pipeline, tone
from universalconvert.cli import _apply_engrave_flags, _build_parser, main
from universalconvert.model import Document
from universalconvert.rasterize import fill_coverage, render_tone
from universalconvert.settings import EngraveSettings, SettingsError, ToneSettings

W, H = 300, 200          # source pixels
MM_PER_PX = 0.5          # page is 150 mm wide
RING = (60.0, 100.0, 36.0, 50.0)   # centre x, centre y, inner radius, outer radius
TEAL = (0, 128, 128)

# where to look, in source pixels (x, y)
GREEN = (160, 60)
ORANGE = (210, 50)
CYAN = (260, 60)
GREY = (160, 140)
DISC = (60, 82)          # inside the ring, upper part of the gradient disc (strength about 0.2)
DISC_LOW = (60, 130)     # inside the ring, lower part of the gradient disc (strength about 0.28)
WHITE = (280, 180)


def _paint(h: int = H, w: int = W, ss: int = 8) -> np.ndarray:
    """The synthetic logo, drawn at ``ss`` times the size and averaged down, so
    its edges sit exactly where they are drawn (uint8 RGB)."""
    ys, xs = np.mgrid[0:h * ss, 0:w * ss]
    x, y = (xs + 0.5) / ss, (ys + 0.5) / ss
    img = np.full((h * ss, w * ss, 3), 255.0)
    cx, cy, r0, r1 = RING
    d = np.hypot(x - cx, y - cy)
    disc = d < r0 - 2
    t = np.clip((y - (cy - r0)) / (2 * r0), 0, 1)[..., None]
    grad = (1 - t) * np.array([250.0, 205.0, 125.0]) + t * np.array([250.0, 150.0, 80.0])
    img[disc] = grad[disc]
    img[(d >= r0) & (d <= r1)] = TEAL
    img[(x >= 140) & (x < 180) & (y >= 40) & (y < 80)] = (0, 160, 60)
    img[(x >= 202) & (x < 218) & (y >= 42) & (y < 58)] = (255, 127, 0)
    img[(x >= 240) & (x < 280) & (y >= 40) & (y < 80)] = (200, 240, 240)
    img[(x >= 140) & (x < 180) & (y >= 120) & (y < 160)] = (150, 150, 150)
    small = img.reshape(h, ss, w, ss, 3).mean(axis=(1, 3))
    return np.clip(np.rint(small), 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def logo_rgb() -> np.ndarray:
    return _paint()


@pytest.fixture(scope="module")
def logo_img(logo_rgb) -> Image.Image:
    return Image.fromarray(logo_rgb)


def _settings(levels: int = 2, **changes) -> EngraveSettings:
    s = EngraveSettings()
    s.mode = "tone"
    s.prep.width_mm = W * MM_PER_PX
    s.tone.levels = levels
    for k, v in changes.items():
        setattr(s.tone, k, v)
    return s


@pytest.fixture(scope="module")
def traced(logo_img) -> Document:
    s = _settings()
    return logo.trace_logo(logo_img, s.prep, s.tone)


@pytest.fixture(scope="module")
def traced4(logo_img) -> Document:
    s = _settings(4, keep_letters_empty=False)     # these tests are about the greys themselves; the option has its own tests below
    return logo.trace_logo(logo_img, s.prep, s.tone)


def _coverage(layer_or_doc, doc: Document | None = None, ppm: float = 8.0) -> np.ndarray:
    if isinstance(layer_or_doc, Document):
        doc, layer = layer_or_doc, layer_or_doc.layers[0]
    else:
        layer = layer_or_doc
    return fill_coverage(layer, doc.width_mm, doc.height_mm, ppm)


def _at(cov: np.ndarray, point, ppm: float = 8.0) -> bool:
    x, y = point
    return bool(cov[int(y * MM_PER_PX * ppm), int(x * MM_PER_PX * ppm)] > 0.5)


# ------------------------------------------------------------------ the trace


def test_two_greys_give_exactly_one_black_layer(traced):
    assert len(traced.layers) == 1
    layer = traced.layers[0]
    assert tuple(layer.color) == (0, 0, 0) and layer.mode == "fill" and layer.subpaths
    assert layer.meta["kind"] == "tone" and layer.meta["band"] == 0 and layer.meta["tone"] == pytest.approx(0.25)
    assert layer.name == "Tone 1 of 1 - 75% dark"
    assert traced.meta["mode"] == "tone" and traced.meta["subject"] == "logo" and traced.meta["levels"] == 2
    assert traced.meta["thresholds"] == pytest.approx([0.5])
    assert (traced.width_mm, traced.height_mm) == pytest.approx((W * MM_PER_PX, H * MM_PER_PX))


def test_the_rule_decides_what_burns(traced):
    cov = _coverage(traced)
    cx, cy, r0, r1 = RING
    for name, point in (("teal ring", (cx, cy - (r0 + r1) / 2)), ("green", GREEN), ("pure orange", ORANGE)):
        assert _at(cov, point), name
    for name, point in (("gradient disc", DISC), ("disc centre", (cx, cy)), ("pale cyan", CYAN),
                        ("grey", GREY), ("white", WHITE)):
        assert not _at(cov, point), name


def test_ring_edges_are_where_they_were_drawn(traced):
    ppm = 16.0
    cov = _coverage(traced, ppm=ppm)
    cx, cy, r0, r1 = RING
    row = cov[int(round(cy * MM_PER_PX * ppm))] > 0.5
    xs = (np.arange(row.size) + 0.5) / ppm / MM_PER_PX          # source pixels
    right = xs > cx
    ink = xs[right & row]
    assert ink.min() == pytest.approx(cx + r0, abs=0.6)
    assert ink.max() == pytest.approx(cx + r1, abs=0.6)
    left = xs[~right & row]
    assert left.min() == pytest.approx(cx - r1, abs=0.6)
    assert left.max() == pytest.approx(cx - r0, abs=0.6)


def test_invert_swaps_ink_and_paper(logo_img):
    s = _settings()
    s.prep.invert = True
    cov = _coverage(logo.trace_logo(logo_img, s.prep, s.tone))
    assert _at(cov, WHITE) and _at(cov, GREY)
    assert not _at(cov, GREEN) and not _at(cov, (RING[0], RING[1] - 43))


def test_transparent_picture_goes_onto_white(logo_rgb):
    rgba = np.dstack([logo_rgb, np.full(logo_rgb.shape[:2], 255, np.uint8)])
    rgba[(rgba[..., :3] == 255).all(axis=2), 3] = 0          # the white becomes see-through
    rgba[rgba[..., 3] == 0, :3] = 0                          # ... with black underneath
    img = Image.fromarray(rgba, "RGBA")
    s = _settings()
    assert logo.is_logo(img, s.tone)
    cov = _coverage(logo.trace_logo(img, s.prep, s.tone))
    assert not _at(cov, WHITE) and not _at(cov, (5, 5)) and _at(cov, GREEN)


def test_blank_picture_gives_a_layer_without_shapes():
    s = _settings()
    doc = logo.trace_logo(Image.new("RGB", (60, 40), "white"), s.prep, s.tone)
    assert len(doc.layers) == 1 and doc.layers[0].subpaths == []


def test_crop_and_flip_are_applied(logo_img):
    s = _settings()
    s.prep.width_mm = None
    s.prep.flip_h = True
    doc = logo.trace_logo(logo_img, s.prep, s.tone)
    cov = fill_coverage(doc.layers[0], doc.width_mm, doc.height_mm, 8.0)
    x, y = W - 1 - GREEN[0], GREEN[1]
    sx = doc.width_mm / W
    assert cov[int(y * sx * 8), int(x * sx * 8)] > 0.5
    s.prep.flip_h = False
    s.prep.crop = (0.0, 0.0, 0.5, 1.0)
    half = logo.trace_logo(logo_img, s.prep, s.tone)
    assert half.width_mm / half.height_mm == pytest.approx((W / 2) / H, rel=0.01)


def test_a_forced_page_centres_the_picture(logo_img):
    s = _settings()
    s.prep.height_mm = 150.0                                  # 150 x 150 mm page for a 3 : 2 picture
    doc = logo.trace_logo(logo_img, s.prep, s.tone)
    assert (doc.width_mm, doc.height_mm) == pytest.approx((150.0, 150.0), abs=0.2)
    cov = _coverage(doc)
    assert not cov[:int(20 * 8)].any()                        # bare material above the picture
    assert cov[int((150.0 - H * MM_PER_PX) / 2 * 8):].any()


# ---------------------------------------------------------------- tone layers


def test_four_greys_give_three_layers_lightest_first(traced4):
    doc = traced4
    assert [l.meta["band"] for l in doc.layers] == [2, 1, 0]
    assert [l.name.split(" - ")[0] for l in doc.layers] == ["Tone 1 of 3", "Tone 2 of 3", "Tone 3 of 3"]
    assert tuple(doc.layers[-1].color) == (0, 0, 0)
    assert len({tuple(l.color) for l in doc.layers}) == 3
    assert doc.meta["thresholds"] == pytest.approx([0.25, 0.5, 0.75]) and doc.meta["levels"] == 4
    assert doc.meta["subject"] == "logo" and doc.meta["mode"] == "tone"
    light, mid, dark = (_coverage(l, doc) for l in doc.layers)
    cx, cy, r0, r1 = RING
    ring = (cx, cy - (r0 + r1) / 2)
    # the teal ring and the green are strongest, the pure orange is in between, the gradient is weakest
    assert _at(dark, ring) and _at(dark, GREEN) and not _at(light, ring) and not _at(mid, ring)
    assert _at(mid, ORANGE) and not _at(dark, ORANGE) and not _at(light, ORANGE)
    assert _at(light, DISC_LOW) and not _at(mid, DISC_LOW) and not _at(dark, DISC_LOW)
    # the gradient disc is in a lighter layer than the ring, and nothing is drawn for white, pale or grey
    assert [l.meta["band"] for l in doc.layers].index(2) < [l.meta["band"] for l in doc.layers].index(0)
    assert _at(light, GREY) and not _at(mid, GREY) and not _at(dark, GREY)       # grey is weak ink, strength 0.34
    for name, point in (("white", WHITE), ("pale cyan", CYAN), ("disc top", DISC)):
        for layer_cov in (light, mid, dark):
            assert not _at(layer_cov, point), name


def test_stacking_modes_look_the_same_when_rendered(logo_img):
    sep = _settings(4, stacking="separate")
    cum = _settings(4, stacking="cumulative")
    a = logo.trace_logo(logo_img, sep.prep, sep.tone)
    b = logo.trace_logo(logo_img, cum.prep, cum.tone)
    assert [l.meta["stacking"] for l in a.layers] == ["separate"] * 3
    assert [l.meta["stacking"] for l in b.layers] == ["cumulative"] * 3
    ra, rb = render_tone(a, 4.0), render_tone(b, 4.0)
    assert ra.shape == rb.shape
    assert float((np.abs(ra - rb) > 0.05).mean()) <= 0.02
    assert float((ra < 0.9).mean()) > 0.05                      # and neither is blank


def test_outline_adds_the_outlines_layer(logo_img):
    s = _settings(4, outline=True)
    doc = logo.trace_logo(logo_img, s.prep, s.tone)
    assert len(doc.layers) == 4 and doc.meta["outline"] is True
    last = doc.layers[-1]
    assert last.mode == "line" and last.meta["kind"] == "outline" and last.subpaths
    assert len({tuple(l.color) for l in doc.layers}) == 4
    plain = _settings(4)
    assert len(logo.trace_logo(logo_img, plain.prep, plain.tone).layers) == 3


def test_thresholds_setting_is_not_used_for_a_logo(logo_img):
    a = _settings(4, thresholds="balanced")
    b = _settings(4, thresholds=[0.1, 0.2, 0.3])
    da = logo.trace_logo(logo_img, a.prep, a.tone)
    db = logo.trace_logo(logo_img, b.prep, b.tone)
    assert da.meta["thresholds"] == db.meta["thresholds"] == pytest.approx([0.25, 0.5, 0.75])


def test_a_photo_in_tone_mode_takes_the_normal_photo_path(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("traced as a logo")

    monkeypatch.setattr(logo, "trace_logo", boom)
    s = _settings(3)
    s.prep.width_mm = 40.0
    photo = Image.fromarray(skdata.astronaut())
    assert not logo.is_logo(photo, s.tone)
    doc = pipeline.engrave(photo, s)
    assert doc.meta["mode"] == "tone" and "subject" not in doc.meta
    assert doc.meta["thresholds"] != pytest.approx([1 / 3, 2 / 3])      # "natural" splits of the photo's own tones


# ------------------------------------------------------------------ detection


def _text_on_white() -> np.ndarray:
    img = np.full((120, 400, 3), 255, np.uint8)
    for x0 in range(30, 360, 50):
        img[30:90, x0:x0 + 14] = 0
        img[30:44, x0:x0 + 36] = 0
    return img


def _photo_like(seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ramp = np.linspace(40, 215, 320)[None, :, None] * np.ones((240, 1, 3)) + np.linspace(-30, 30, 240)[:, None, None]
    ramp[..., 1] *= 0.9
    return np.clip(ramp + rng.normal(0, 14, ramp.shape), 0, 255).astype(np.uint8)


def test_logos_are_recognised(logo_rgb):
    assert logo.looks_like_logo(logo_rgb)
    assert logo.looks_like_logo(_text_on_white())


def test_photographs_are_not():
    assert not logo.looks_like_logo(skdata.astronaut())
    assert not logo.looks_like_logo(_photo_like())


def _studio_shot() -> np.ndarray:
    """A shaded red sphere on a near-white backdrop, with camera noise."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:600, 0:800]
    img = np.full((600, 800, 3), 250.0)
    sphere = np.hypot(xx - 400, yy - 300) < 200
    shade = np.clip(1 - ((xx - 330) ** 2 + (yy - 230) ** 2) / 200 ** 2 / 2.2, 0.15, 1)
    for ch, col in enumerate((200, 60, 40)):
        img[..., ch][sphere] = (col * shade)[sphere]
    return np.clip(img + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)


def test_clean_photos_on_plain_backgrounds_are_not_logos():
    # a plain frame, a smooth picture and few colours all hold for these, but they are noisy at full size
    assert not logo.looks_like_logo(_studio_shot())
    assert not logo.looks_like_logo(skdata.hubble_deep_field())
    assert not logo.is_logo(Image.fromarray(_studio_shot()), ToneSettings(picture="auto"))
    assert not logo.is_logo(Image.fromarray(skdata.hubble_deep_field()), ToneSettings(picture="auto"))


def test_noise_that_shrinking_would_average_flat_is_not_a_logo():
    rng = np.random.default_rng(1)
    noise = Image.fromarray(rng.integers(0, 255, (3000, 4000, 3), dtype=np.uint8))
    assert not logo.is_logo(noise, ToneSettings(picture="auto"))


def test_checking_a_large_picture_does_not_convert_it_whole():
    import tracemalloc

    a = np.full((4500, 6000, 3), 255, np.uint8)
    a[1500:3000, 1500:4500] = TEAL
    for img in (Image.fromarray(a), Image.fromarray(a).convert("RGBA")):
        tracemalloc.start()
        try:
            verdict = logo.is_logo(img, ToneSettings(picture="auto"))
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert verdict
        assert peak < 300e6   # whole-picture float64 RGBA would be 860 MB


def test_degenerate_pictures_are_not():
    assert not logo.looks_like_logo(np.zeros((2, 2, 3), np.uint8))


def test_picture_setting_decides(logo_img):
    assert logo.is_logo(logo_img, ToneSettings(picture="logo"))
    assert not logo.is_logo(logo_img, ToneSettings(picture="photo"))
    assert logo.is_logo(logo_img, ToneSettings(picture="auto"))
    assert not logo.is_logo(Image.fromarray(skdata.astronaut()), ToneSettings(picture="auto"))
    assert logo.is_logo(Image.fromarray(skdata.astronaut()), ToneSettings(picture="logo"))


def test_picture_setting_is_checked():
    s = EngraveSettings()
    s.tone.picture = "sketchy"
    with pytest.raises(SettingsError, match="picture"):
        s.validate()


# ------------------------------------------------------------------- the ink


def _swatch(rgb) -> np.ndarray:
    a = np.full((40, 40, 3), 255, np.uint8)
    a[2:6, 2:38] = 0            # some sure ink, so the primary rule is the one that applies
    a[8:32, 8:32] = rgb
    return a


def test_primary_rule_colours():
    def ink(rgb):
        return bool(logo.logo_ink(_swatch(rgb))[20, 20])

    assert ink((20, 20, 20)) and ink((0, 128, 128)) and ink((0, 160, 60)) and ink((255, 127, 0))
    assert not ink((250, 190, 110)) and not ink((200, 240, 240)) and not ink((150, 150, 150))


def test_strength_follows_the_formulas():
    def strength(rgb):
        return float(logo.ink_strength(_swatch(rgb))[20, 20])

    luma = lambda c: (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255.0
    assert strength((0, 0, 0)) == pytest.approx(1.0)
    for c in ((20, 20, 20), (0, 128, 128), (0, 160, 60), (255, 127, 0)):          # ink
        assert strength(c) == pytest.approx(0.5 + 0.5 * (1 - luma(c)), abs=1e-5), c
    for c in ((250, 190, 110), (200, 240, 240), (150, 150, 150), (255, 255, 255)):  # not ink
        assert strength(c) == pytest.approx(0.5 * min(0.98, (1 - luma(c)) / 0.6), abs=1e-5), c
    assert strength((255, 255, 255)) == 0.0
    assert strength((150, 150, 150)) == pytest.approx(0.343, abs=0.002)   # a mid grey is weak, well under 0.5


def test_strength_is_half_or_more_exactly_where_the_ink_is(logo_rgb):
    s = logo.ink_strength(logo_rgb)
    assert s.dtype == np.float32 and s.shape == logo_rgb.shape[:2]
    assert s.min() >= 0.0 and s.max() <= 1.0
    assert ((s >= 0.5) == logo.logo_ink(logo_rgb)).all()
    for rgb in (skdata.astronaut(), _text_on_white()):
        assert ((logo.ink_strength(rgb) >= 0.5) == logo.logo_ink(rgb)).all()


def test_strength_of_light_ink_on_a_dark_ground():
    a = np.zeros((60, 80, 3), np.uint8)
    a[10:30, 10:30] = 255
    a[35:50, 40:70] = (170, 170, 170)
    s = logo.ink_strength(a)
    assert s[20, 20] == pytest.approx(1.0) and s[3, 3] == 0.0
    assert s[42, 55] == pytest.approx(0.5 + 0.5 * 170 / 255.0, abs=1e-3)
    assert ((s >= 0.5) == logo.logo_ink(a)).all()


def test_fallback_red_on_white():
    a = np.full((60, 80, 3), 255, np.uint8)
    a[10:30, 10:30] = (220, 90, 90)
    a[35:50, 40:70] = (220, 90, 90)
    ink = logo.logo_ink(a)
    assert ink[20, 20] and ink[42, 55] and not ink[3, 3] and not ink[32, 35]


def test_fallback_white_on_black():
    a = np.zeros((60, 80, 3), np.uint8)
    a[10:30, 10:30] = 255
    a[35:50, 40:70] = 255
    ink = logo.logo_ink(a)
    assert ink[20, 20] and ink[42, 55] and not ink[3, 3] and not ink[32, 35]


def test_no_contrast_gives_no_ink():
    flat = np.full((30, 30, 3), 128, np.uint8)
    assert not logo.logo_ink(flat).any()
    assert logo.ink_strength(flat).max() < 0.5


# --------------------------------------------------------------- smoothing


def _loop(vertices, step: float = 0.5) -> np.ndarray:
    """Points every ``step`` along a closed polygon (corners included)."""
    v = np.asarray(vertices, dtype=float)
    out = []
    for a, b in zip(v, np.roll(v, -1, axis=0)):
        n = max(1, int(round(np.hypot(*(b - a)) / step)))
        out += [a + (b - a) * i / n for i in range(n)]
    return np.array(out)


def _dist_to_polyline(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Distance of each of ``points`` to the closed polyline ``poly``."""
    a, b = poly, np.roll(poly, -1, axis=0)
    ab = b - a
    ll = np.maximum((ab ** 2).sum(axis=1), 1e-12)
    d = np.empty(len(points))
    for i, p in enumerate(points):
        t = np.clip(((p - a) * ab).sum(axis=1) / ll, 0, 1)
        d[i] = np.hypot(*(a + ab * t[:, None] - p).T).min()
    return d


def _rms(x) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


SQUARE = [(10.0, 10.0), (30.0, 10.0), (30.0, 30.0), (10.0, 30.0)]


@pytest.mark.parametrize("px", [1.0, 0.25])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_jittered_square_keeps_its_corners_and_straightens_its_edges(px, seed):
    rng = np.random.default_rng(seed)
    pts = _loop(SQUARE)
    keep = np.array([min(np.hypot(*(p - c)) for c in SQUARE) > 0.1 for p in pts])
    # push every point of the edges sideways by up to 0.4 px
    normal = np.zeros_like(pts)
    for i, p in enumerate(pts):
        if p[1] == 10.0 or p[1] == 30.0:
            normal[i] = (0, 1)
        else:
            normal[i] = (1, 0)
    jittered = pts + normal * (rng.uniform(-0.4, 0.4, len(pts)) * keep)[:, None]
    out = logo.smooth_keeping_corners(jittered * px, px) / px
    for c in SQUARE:
        assert np.hypot(*(out - c).T).min() <= 0.5, c
    # distance of every point more than 1 px from a corner to the nearest true edge
    away = np.array([min(np.hypot(*(p - c)) for c in SQUARE) > 1.0 for p in out])
    assert away.sum() > 40
    rms = _rms(_dist_to_polyline(out[away], np.array(SQUARE)))
    assert rms <= 0.25
    assert rms <= 0.5 * _rms(_dist_to_polyline(jittered[keep], np.array(SQUARE)))     # and it did smooth
    assert _dist_to_polyline(out, jittered).max() <= 1.5 + 1e-6      # nothing moved far
    assert len(out) >= 60                                            # re-sampled at half a pixel


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_jittered_circle_keeps_its_radius_and_area(seed):
    rng = np.random.default_rng(seed)
    r, centre = 10.0, np.array([40.0, 40.0])
    t = np.linspace(0, 2 * np.pi, int(2 * np.pi * r / 0.5), endpoint=False)
    rad = r + rng.uniform(-0.4, 0.4, len(t))
    pts = centre + np.column_stack([np.cos(t), np.sin(t)]) * rad[:, None]
    out = logo.smooth_keeping_corners(pts, 1.0)
    radius = np.hypot(*(out - centre).T)
    assert _rms(radius - r) <= 0.3
    x, y = out[:, 0], out[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    assert area == pytest.approx(_area(pts), rel=0.002)              # smoothing alone would take off about 1.4 %
    assert _dist_to_polyline(out, pts).max() <= 1.5 + 1e-6


def _circle(r: float, n: int = 200) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([50 + r * np.cos(t), 50 + r * np.sin(t)])


def _area(poly: np.ndarray) -> float:
    return abs(0.5 * (np.dot(poly[:, 0], np.roll(poly[:, 1], -1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], -1))))


@pytest.mark.parametrize("r", [1.5, 2.0, 2.5, 4.0])
def test_a_small_circle_is_not_shrunk_or_given_corners(r):
    q = logo._resample_closed(_circle(r), 0.5)
    assert logo._find_corners(q, float(np.hypot(*(q[1] - q[0])))) == []    # it turns the same everywhere
    assert _area(logo.smooth_keeping_corners(_circle(r), 1.0)) == pytest.approx(np.pi * r * r, rel=0.03)


def test_the_two_ends_of_a_two_pixel_stroke_are_both_sharp():
    rect = np.array([(10.0, 10.0), (12.0, 10.0), (12.0, 50.0), (10.0, 50.0)])
    out = logo.smooth_keeping_corners(_loop(rect), 1.0)
    for c in rect:
        assert np.hypot(*(out - c).T).min() <= 0.05, c
    assert _area(out) == pytest.approx(80.0, rel=0.002)


def test_a_staircase_diagonal_comes_back_straight():
    # a triangle whose long side is a staircase of one-pixel steps: right 1, up 1, right 1, ...
    n = 40
    stairs = []
    for i in range(n):
        stairs += [(10.0 + i, 10.0 + i), (11.0 + i, 10.0 + i)]
    poly = np.array(stairs + [(10.0 + n, 10.0 + n), (10.0, 10.0 + n)])
    pts = _loop(poly, step=0.5)
    out = logo.smooth_keeping_corners(pts, 1.0)
    # the steps' corners lie on y = x and y = x - 1, so the straight line through them is y = x - 0.5
    near = (out[:, 0] > 16) & (out[:, 0] < 44) & (np.abs(out[:, 1] - out[:, 0] + 0.5) < 2.0)
    assert near.sum() > 30
    off = np.abs(out[near, 1] - out[near, 0] + 0.5) / np.sqrt(2)          # distance from that line
    assert off.max() <= 0.3
    assert _dist_to_polyline(out, pts).max() <= 1.5 + 1e-6


def test_no_point_moves_more_than_one_and_a_half_pixels(monkeypatch):
    rng = np.random.default_rng(5)
    t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    wild = np.column_stack([np.cos(t), np.sin(t)]) * (12 + rng.uniform(-3, 3, len(t)))[:, None] + 50
    out = logo.smooth_keeping_corners(wild, 1.0)
    assert _dist_to_polyline(out, wild).max() <= 1.5 + 1e-6
    # point by point, with smoothing so heavy that the cap has to bind: each
    # output point is its re-sampled input point moved by 1.5 at the most
    monkeypatch.setattr(logo, "_SMOOTH_SIGMA_PX", 8.0)
    sampled = logo._resample_closed(wild, 0.5)
    heavy = logo.smooth_keeping_corners(wild, 1.0)
    assert len(heavy) == len(sampled)
    moved = np.hypot(*(heavy - sampled).T)
    assert moved.max() <= 1.5 + 1e-9
    assert moved.max() >= 1.49
    monkeypatch.undo()
    # and a tiny shape is left sensible
    tiny = _loop([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)])
    small = logo.smooth_keeping_corners(tiny, 1.0)
    assert np.isfinite(small).all() and _dist_to_polyline(small, tiny).max() <= 1.5 + 1e-6


def test_smoothing_works_in_millimetres():
    pts = _loop(SQUARE) * 0.2
    a = logo.smooth_keeping_corners(pts, 0.2)
    b = logo.smooth_keeping_corners(pts / 0.2, 1.0) * 0.2
    assert a.shape == b.shape and np.allclose(a, b)


def test_a_traced_logo_has_fewer_points_with_smoothing_and_keeps_its_edges(logo_img, monkeypatch):
    s = _settings()
    smooth = logo.trace_logo(logo_img, s.prep, s.tone)
    monkeypatch.setattr(logo, "smooth_keeping_corners", lambda p, px: p)
    raw = logo.trace_logo(logo_img, s.prep, s.tone)

    def nodes(doc):
        return sum(sp.node_count for l in doc.layers for sp in l.subpaths)

    assert nodes(smooth) < nodes(raw)
    a, b = _coverage(smooth, ppm=16.0) > 0.5, _coverage(raw, ppm=16.0) > 0.5
    assert float((a != b).mean()) < 0.01


# ------------------------------------------------------- pipeline and command


class _Called(Exception):
    pass


def test_a_logo_is_traced_before_the_picture_is_prepared(logo_img, monkeypatch):
    def boom(*a, **k):
        raise _Called

    monkeypatch.setattr(pipeline, "prepare", boom)
    monkeypatch.setattr(pipeline, "trace_tones", boom)
    doc = pipeline.engrave(logo_img, _settings(), title="t")
    assert doc.title == "t" and doc.meta["subject"] == "logo" and len(doc.layers) == 1


def test_forcing_logo_on_a_photo(monkeypatch):
    def boom(*a, **k):
        raise _Called

    monkeypatch.setattr(pipeline, "prepare", boom)
    photo = Image.fromarray(skdata.astronaut()).resize((160, 160))
    doc = pipeline.engrave(photo, _settings(picture="logo"))
    assert doc.meta["subject"] == "logo" and len(doc.layers) == 1


def test_photo_setting_sends_a_logo_down_the_photo_path(logo_img, monkeypatch):
    seen = []

    def fake_trace_tones(prepared, settings, colors):
        seen.append(prepared.grey.shape)
        return Document(width_mm=prepared.width_mm, height_mm=prepared.height_mm, layers=[], meta={"mode": "tone"})

    def no_logo(*a, **k):
        raise _Called

    monkeypatch.setattr(pipeline, "trace_tones", fake_trace_tones)
    monkeypatch.setattr(logo, "trace_logo", no_logo)
    pipeline.engrave(logo_img, _settings(picture="photo"))
    assert len(seen) == 1


def test_clean_mode_no_longer_looks_for_logos(logo_img, monkeypatch):
    def no_logo(*a, **k):
        raise _Called

    seen = []

    def fake_trace_clean(prepared, settings, rgb, colors):
        seen.append(1)
        return Document(width_mm=prepared.width_mm, height_mm=prepared.height_mm, layers=[], meta={"mode": "clean"})

    monkeypatch.setattr(logo, "is_logo", no_logo)
    monkeypatch.setattr(logo, "trace_logo", no_logo)
    monkeypatch.setattr(pipeline._clean, "trace_clean", fake_trace_clean)
    s = _settings()
    s.mode = "clean"
    s.tone.picture = "logo"
    pipeline.engrave(logo_img, s)
    assert seen == [1]


def test_other_modes_ignore_the_picture_setting(logo_img):
    s = _settings(picture="logo")
    s.mode = "hatch"
    doc = pipeline.engrave(logo_img, s)
    assert doc.meta.get("mode") == "hatch" and doc.meta.get("subject") != "logo"


def test_flags_set_the_setting():
    parser = _build_parser()
    for flag, want in (("--logo", "logo"), ("--photo", "photo"), (None, "auto")):
        args = parser.parse_args(["engrave", "x.png"] + ([flag] if flag else []))
        s = EngraveSettings()
        _apply_engrave_flags(s, args)
        assert s.tone.picture == want


def test_both_flags_are_refused(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["engrave", "x.png", "--logo", "--photo"])
    assert exc.value.code == 2
    assert "not allowed with" in capsys.readouterr().err


def test_command_line_writes_a_logo(tmp_path, logo_img, capsys):
    src = tmp_path / "logo.png"
    logo_img.save(src)
    code = main(["engrave", str(src), "--mode", "tone", "--levels", "2", "--width", "150mm", "--logo",
                 "-o", str(tmp_path / "out"), "--formats", "svg", "--no-sheet"])
    assert code == 0
    assert list((tmp_path / "out").glob("*.svg"))


# ------------------------------------------------ small dots, page edges, curves


def _dot_picture(r_px: float) -> np.ndarray:
    ss = 8
    ys, xs = np.mgrid[0:H * ss, 0:W * ss]
    x, y = (xs + 0.5) / ss, (ys + 0.5) / ss
    on = np.hypot(x - 150, y - 100) < r_px
    g = np.rint(255 * (1 - on.reshape(H, ss, W, ss).mean(axis=(1, 3)))).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


@pytest.mark.parametrize("r_px", [1.5, 2.0])
def test_a_small_dot_keeps_its_size_through_the_trace(r_px):
    s = _settings()
    s.tone.picture = "logo"
    doc = logo.trace_logo(Image.fromarray(_dot_picture(r_px)), s.prep, s.tone)
    covered = float((_coverage(doc) > 0.5).sum())
    truth = np.pi * (r_px * MM_PER_PX * 8.0) ** 2
    assert covered == pytest.approx(truth, rel=0.08)


def test_outlines_do_not_run_along_the_page_edge_of_a_shape_that_touches_a_corner():
    a = np.full((100, 160, 3), 255, np.uint8)
    a[:, 150:] = 0           # black, top to bottom, against the right page edge
    s = EngraveSettings()
    s.mode = "tone"
    s.prep.width_mm = 80.0
    s.tone.picture = "logo"
    s.tone.levels = 2
    s.tone.outline = True
    s.validate()
    doc = pipeline.engrave(Image.fromarray(a), s)
    outline = doc.layers[-1]
    assert outline.meta["kind"] == "outline"
    for sub in outline.subpaths:
        pts = sub.as_polyline().points
        assert pts[:, 0].max() < doc.width_mm - 1.0, "a stroke runs along the right page edge"
        assert not np.all(pts[:, 1] < 1e-3) and not np.all(pts[:, 1] > doc.height_mm - 1e-3)
    ys = np.concatenate([sub.as_polyline().points[:, 1] for sub in outline.subpaths])
    assert ys.min() < 1e-6 and ys.max() > doc.height_mm - 1e-6        # the one real stroke spans the page


def test_smoothing_puts_page_edge_points_back_on_the_edge():
    src = np.array([(0.0, 0.0), (75.0, 0.0), (75.0, 50.0), (0.0, 50.0)])
    moved = src + np.array([(0.0, 0.04), (0.02, 0.03), (0.0, -0.03), (0.03, 0.0)])
    out = logo._snap_to_page(moved, src, 80.0, 50.0, 0.5)
    assert np.array_equal(out[0], (0.0, 0.0)) and np.array_equal(out[2], (75.0, 50.0))
    assert out[1, 1] == 0.0 and out[1, 0] == 75.02          # only the page's own sides are touched
    inner = np.array([(10.0, 10.0), (20.0, 10.0), (20.0, 20.0)])
    assert np.array_equal(logo._snap_to_page(inner, inner, 80.0, 50.0, 0.5), inner)


def test_a_dull_smooth_picture_is_not_a_logo():
    moon = skdata.moon()
    assert not logo.is_logo(Image.fromarray(moon), ToneSettings(picture="auto"))
    s = EngraveSettings()
    s.mode = "tone"
    s.prep.width_mm = 150.0
    s.validate()
    assert pipeline.engrave(Image.fromarray(moon), s).meta.get("subject") != "logo"
    # it is the narrow range of tones that says so, not the picture's size or smoothness
    flat = np.full((200, 300, 3), 150, np.uint8)
    flat[60:140, 100:200] = 110
    assert not logo.looks_like_logo(flat)
    flat[60:140, 100:200] = 20
    assert logo.looks_like_logo(flat)


def test_curves_off_gives_polylines_for_a_logo(logo_img):
    s = _settings()
    s.tone.curves = False
    doc = logo.trace_logo(logo_img, s.prep, s.tone)
    assert doc.layers[0].subpaths and not any(sp.curved for sp in doc.layers[0].subpaths)
    s.tone.curves = True
    doc = logo.trace_logo(logo_img, s.prep, s.tone)
    assert any(sp.curved for sp in doc.layers[0].subpaths)


def test_picture_is_a_tone_setting_only():
    assert EngraveSettings.from_dict({"tone": {"picture": "logo"}}).tone.picture == "logo"
    with pytest.raises(SettingsError, match="picture"):
        EngraveSettings.from_dict({"regions": {"picture": "logo"}})


def test_straight_edges_are_not_bowed_by_the_curve_fit():
    # two squares one pixel apart: the gap between them must stay about a pixel wide
    ss = 8
    ys, xs = np.mgrid[0:120 * ss, 0:200 * ss]
    x, y = (xs + 0.5) / ss, (ys + 0.5) / ss
    on = (((x > 40) & (x < 99.5)) | ((x > 100.5) & (x < 160))) & (y > 30) & (y < 90)
    g = np.rint(255 * (1 - on.reshape(120, ss, 200, ss).mean(axis=(1, 3)))).astype(np.uint8)
    s = _settings()
    s.prep.width_mm = 200 * MM_PER_PX
    s.tone.picture = "logo"
    doc = logo.trace_logo(Image.fromarray(np.repeat(g[..., None], 3, axis=2)), s.prep, s.tone)
    cov = _coverage(doc, ppm=16.0) > 0.5
    row = cov[int(60 * MM_PER_PX * 16)]
    gap = int((~row[int(95 * MM_PER_PX * 16): int(105 * MM_PER_PX * 16)]).sum()) / (16.0 * MM_PER_PX)   # source pixels
    assert 0.75 <= gap <= 1.25


# ------------------------------------------------------- keeping letters empty
BOX_BAND = (257, 57)     # in the small glass: the darker band (strength about 0.30)
BOX_PALE = (257, 48)     # in the small glass: the pale shading (strength about 0.17)
GREEN_SQ = (160, 60)


def _paint_letters(ss: int = 8) -> np.ndarray:
    """A "letter face" (an orange gradient inside a thick teal ring), a small
    "glass" beside it (a teal box with pale blue shading and a darker blue band
    inside) and a green square, on white."""
    ys, xs = np.mgrid[0:H * ss, 0:W * ss]
    x, y = (xs + 0.5) / ss, (ys + 0.5) / ss
    img = np.full((H * ss, W * ss, 3), 255.0)
    cx, cy, r0, r1 = RING
    d = np.hypot(x - cx, y - cy)
    t = np.clip((y - (cy - r0)) / (2 * r0), 0, 1)[..., None]
    grad = (1 - t) * np.array([250.0, 205.0, 125.0]) + t * np.array([250.0, 150.0, 80.0])
    disc = d < r0 - 2
    img[disc] = grad[disc]
    img[(d >= r0) & (d <= r1)] = TEAL
    img[(x >= 240) & (x < 274) & (y >= 40) & (y < 74)] = TEAL
    img[(x >= 244) & (x < 270) & (y >= 44) & (y < 70)] = (190, 205, 225)
    img[(x >= 244) & (x < 270) & (y >= 54) & (y < 60)] = (150, 165, 190)
    img[(x >= 140) & (x < 180) & (y >= 40) & (y < 80)] = (0, 160, 60)
    small = img.reshape(H, ss, W, ss, 3).mean(axis=(1, 3))
    return np.clip(np.rint(small), 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def letters_img() -> Image.Image:
    return Image.fromarray(_paint_letters())


def _trace(img: Image.Image, levels: int, **changes) -> Document:
    s = _settings(levels, picture="logo", **changes)
    return logo.trace_logo(img, s.prep, s.tone)


def test_the_option_is_on_by_default_and_is_a_tone_setting_only():
    assert ToneSettings().keep_letters_empty is True
    assert EngraveSettings.from_dict({"tone": {"keep_letters_empty": False}}).tone.keep_letters_empty is False
    with pytest.raises(SettingsError, match="keep_letters_empty"):
        EngraveSettings.from_dict({"regions": {"keep_letters_empty": False}})
    with pytest.raises(SettingsError, match="keep_letters_empty"):
        EngraveSettings.from_dict({"hatch": {"keep_letters_empty": False}})


def test_the_large_fill_stays_empty_in_every_layer_and_the_small_one_keeps_its_grey(letters_img):
    on = _trace(letters_img, 4)
    off = _trace(letters_img, 4, keep_letters_empty=False)
    cx, cy, r0, _ = RING
    ppm = 8.0
    yy, xx = np.mgrid[0:int(on.height_mm * ppm), 0:int(on.width_mm * ppm)]
    face = np.hypot(xx / ppm / MM_PER_PX - cx, yy / ppm / MM_PER_PX - cy) < r0 - 4   # source pixels
    covs_on = [_coverage(l, on) for l in on.layers]
    covs_off = [_coverage(l, off) for l in off.layers]
    # the "letter face" is bare in every layer with the option on, and burned with it off
    assert not any(c[face].max() > 0.01 for c in covs_on)
    assert any(c[face].max() > 0.5 for c in covs_off)
    assert any(_at(c, DISC_LOW) for c in covs_off)
    # the small glass keeps its grey: the darker band is in the lightest layer, both ways
    for covs in (covs_on, covs_off):
        assert _at(covs[0], BOX_BAND) and not _at(covs[1], BOX_BAND) and not _at(covs[2], BOX_BAND)
        assert not any(_at(c, BOX_PALE) for c in covs)       # the pale shading is too weak to burn at 4 greys
    # the ink is where it was: teal ring and box, green square, in the darkest layer
    cx, cy, r0, r1 = RING
    ring = (cx, cy - (r0 + r1) / 2)
    for covs in (covs_on, covs_off):
        assert _at(covs[2], ring) and _at(covs[2], GREEN_SQ)
    dark_on, dark_off = covs_on[2] > 0.5, covs_off[2] > 0.5
    assert dark_on.sum() > 1000
    assert int((dark_on != dark_off).sum()) < 0.005 * dark_on.sum()


def test_two_greys_are_not_changed_by_the_option(letters_img):
    on = _trace(letters_img, 2)
    off = _trace(letters_img, 2, keep_letters_empty=False)
    assert len(on.layers) == len(off.layers) == 1
    assert on.node_count == off.node_count
    assert np.array_equal(_coverage(on), _coverage(off))
    assert on.meta == off.meta


def test_a_logo_with_no_fills_is_not_changed_by_the_option():
    ss = 8
    ys, xs = np.mgrid[0:H * ss, 0:W * ss]
    x, y = (xs + 0.5) / ss, (ys + 0.5) / ss
    img = np.full((H * ss, W * ss, 3), 255.0)
    img[(x >= 140) & (x < 180) & (y >= 40) & (y < 80)] = (0, 160, 60)
    img[(x >= 60) & (x < 100) & (y >= 100) & (y < 140)] = TEAL
    pic = Image.fromarray(np.clip(np.rint(img.reshape(H, ss, W, ss, 3).mean(axis=(1, 3))), 0, 255).astype(np.uint8))
    on, off = _trace(pic, 4), _trace(pic, 4, keep_letters_empty=False)
    # (enlarging the picture gives the edges a faint halo, a thin fill of its own, so
    # only the burned ink is compared; the picture as drawn has no fill at all)
    assert not logo.large_fills(logo.ink_strength(np.asarray(pic))).any()
    assert len(on.layers) == len(off.layers) == 3 and on.node_count > 0
    dark_on, dark_off = _coverage(on.layers[2], on) > 0.5, _coverage(off.layers[2], off) > 0.5
    assert dark_on.sum() > 1000 and int((dark_on != dark_off).sum()) < 0.005 * dark_on.sum()


def _areas(*sizes: int, strength: float = 0.3) -> np.ndarray:
    """A strength picture with one 1-pixel-high bar of fill per size, two
    clear rows apart."""
    out = np.zeros((2 * len(sizes) + 1, max(sizes) + 2), dtype=np.float32)
    for i, n in enumerate(sizes):
        out[2 * i + 1, 1:1 + n] = strength
    return out


def test_an_area_is_large_from_30_percent_of_the_largest():
    s = _areas(100, 40, 30, 29, 10)
    large = logo.large_fills(s)
    assert [bool(large[2 * i + 1, 1]) for i in range(5)] == [True, True, True, False, False]
    assert large.sum() == 100 + 40 + 30
    _, sizes = logo.fill_areas(s)
    assert sorted(sizes[1:].tolist()) == [10, 29, 30, 40, 100]


def test_what_counts_as_a_fill():
    s = np.zeros((5, 12), dtype=np.float32)
    s[1, 1:6] = 0.06            # weakest fill
    s[3, 1:6] = 0.059           # a near-white tint: not a fill
    s[1, 7:11] = 0.5            # ink: not a fill
    labels, sizes = logo.fill_areas(s)
    assert sizes[1:].tolist() == [5]
    assert logo.large_fills(s)[1, 1:6].all() and not logo.large_fills(s)[3].any() and not logo.large_fills(s)[1, 7:11].any()
    # touching up and down joins areas, touching only at a corner does not
    d = np.zeros((4, 4), dtype=np.float32)
    d[0, 0] = d[1, 1] = 0.3
    assert logo.fill_areas(d)[1][1:].tolist() == [1, 1]
    d[1, 0] = 0.3
    assert logo.fill_areas(d)[1][1:].tolist() == [3]


def test_one_fill_area_is_large_and_no_fill_area_gives_nothing():
    only = np.zeros((6, 6), dtype=np.float32)
    only[2:4, 2:4] = 0.2
    assert logo.large_fills(only).sum() == 4
    assert not logo.large_fills(np.zeros((6, 6), dtype=np.float32)).any()
    assert not logo.large_fills(np.full((6, 6), 0.9, dtype=np.float32)).any()
