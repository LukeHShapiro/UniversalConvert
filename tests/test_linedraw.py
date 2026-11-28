"""Tests for the photo line-drawing tracer, against analytic pictures and real photographs."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

from pathlib import Path

from universalconvert import linedraw, neural, rasterize
from universalconvert.linedraw import edge_map, trace_line_drawing
from universalconvert.prep import Prepared, to_grey
from universalconvert.settings import LineSettings

PPM = 5.0


def _prepared(grey: np.ndarray, ppm: float = PPM) -> Prepared:
    h, w = grey.shape
    return Prepared(grey=grey.astype(np.float32), width_mm=w / ppm, height_mm=h / ppm, px_per_mm=ppm)


def _classic(**kw) -> LineSettings:
    """The classic engine with one layer: what the tracer did before the
    neural engine and the two layers existed."""
    kw.setdefault("engine", "classic")
    kw.setdefault("two_layers", False)
    return LineSettings(**kw)


def _raw(**kw) -> LineSettings:
    """No simplification, no curves: the points are the traced geometry."""
    base = dict(detail=0.5, smooth_mm=0.3, min_length_mm=2.0, simplify_mm=0.0, curves=False)
    base.update(kw)
    return _classic(**base)


def _lines(doc):
    return doc.layers[-1].subpaths


def _disc(n=160, cx=80.3, cy=79.6, r=40.0):
    yy, xx = np.mgrid[0:n, 0:n]
    d = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy)
    return np.clip(0.5 + (d - r), 0.0, 1.0), (cx, cy, r)


def _astronaut(size=512, width_mm=100.0) -> Prepared:
    from skimage import data

    img = Image.fromarray(data.astronaut()).resize((size, size), Image.LANCZOS)
    return Prepared(grey=to_grey(img), width_mm=width_mm, height_mm=width_mm, px_per_mm=size / width_mm)


@pytest.fixture(scope="module")
def astro():
    return _astronaut()


def _camera() -> Prepared:
    from skimage import data

    img = Image.fromarray(data.camera()).resize((512, 512), Image.LANCZOS)
    return Prepared(grey=to_grey(img), width_mm=100.0, height_mm=100.0, px_per_mm=5.12)


# ------------------------------------------------------------- edge_map


def test_edge_map_constant_image_is_empty():
    assert not edge_map(np.full((50, 60), 0.4), 1.5, 0.9).any()
    assert not edge_map(np.zeros((50, 60)), 0.0, 1.0).any()


def test_edge_map_shape_dtype_and_step_location():
    g = np.zeros((60, 80))
    g[:, 40:] = 1.0
    e = edge_map(g, 1.5, 0.5)
    assert e.shape == g.shape and e.dtype == bool
    cols = np.nonzero(e[10:-10].any(axis=0))[0]
    assert set(cols) <= {39, 40}


def test_edge_map_monotone_in_detail(astro):
    prev = None
    counts = []
    for d in (0.0, 0.25, 0.5, 0.75, 1.0):
        e = edge_map(astro.grey, 1.5, d)
        counts.append(int(e.sum()))
        if prev is not None:
            assert not (prev & ~e).any(), "raising detail removed an edge pixel"
        prev = e
    assert counts[0] < counts[-1]


def test_edge_map_same_detail_comparable_on_low_contrast(astro):
    low = (0.5 + 0.1 * (astro.grey - 0.5)).astype(np.float64)
    a = edge_map(astro.grey, 1.5, 0.5).sum()
    b = edge_map(low, 1.5, 0.5).sum()
    assert 0.8 < b / a < 1.25


# ------------------------------------------------------- analytic shapes


def test_constant_picture_gives_no_strokes():
    doc = trace_line_drawing(_prepared(np.full((100, 120), 0.6)), _classic())
    assert _lines(doc) == []
    assert doc.meta["strokes"] == 0


def test_diagonal_edge_is_straight_not_staircase():
    n = 200
    yy, xx = np.mgrid[0:n, 0:n]
    # line x - 0.3 y = 90 in pixel-index coordinates (pixel centres at +0.5);
    # smooth transition over one pixel so the true edge is exactly on the line
    signed = ((xx + 0.5) - 0.3 * (yy + 0.5) - 90.0) / np.hypot(1.0, 0.3)
    g = np.clip(0.5 + signed, 0.0, 1.0)
    doc = trace_line_drawing(_prepared(g), _raw())
    strokes = _lines(doc)
    assert len(strokes) == 1
    pts = strokes[0].points * PPM  # px coordinates, pixel centre at +0.5
    inner = pts[(pts[:, 1] > 6) & (pts[:, 1] < n - 6)]
    assert len(inner) > 50
    dist = ((inner[:, 0]) - 0.3 * (inner[:, 1]) - 90.0) / np.hypot(1.0, 0.3)
    assert np.abs(dist).max() < 0.35
    # the raw Canny chain, for contrast, is off by more
    e = edge_map(g, 0.3 * PPM, 0.5)
    rr, cc = np.nonzero(e[6:-6])
    raw = ((cc + 0.5) - 0.3 * (rr + 6 + 0.5) - 90.0) / np.hypot(1.0, 0.3)
    assert np.abs(raw).max() > 0.35


def test_circle_stroke_follows_the_circle():
    g, (cx, cy, r) = _disc()
    doc = trace_line_drawing(_prepared(g), _raw())
    strokes = _lines(doc)
    assert len(strokes) == 1 and strokes[0].closed
    pts = strokes[0].points * PPM
    dev = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
    assert dev.mean() < 0.75
    assert dev.max() < 1.5
    # and it goes all the way round
    ang = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    assert np.histogram(ang, bins=12, range=(-np.pi, np.pi))[0].min() > 0


def test_circle_with_curves_and_simplify_stays_close():
    g, (cx, cy, r) = _disc()
    s = _classic(simplify_mm=0.05, curves=True)
    strokes = _lines(trace_line_drawing(_prepared(g), s))
    assert len(strokes) == 1 and strokes[0].curved and strokes[0].closed
    flat = strokes[0].flatten(0.01) * PPM
    dev = np.abs(np.hypot(flat[:, 0] - cx, flat[:, 1] - cy) - r)
    assert dev.mean() < 0.75
    assert strokes[0].node_count < 40


def test_square_is_one_closed_stroke_with_corners_near_the_corners():
    n = 160
    g = np.ones((n, n))
    g[40:120, 40:120] = 0.0
    doc = trace_line_drawing(_prepared(g), _raw())
    strokes = _lines(doc)
    assert len(strokes) == 1 and strokes[0].closed
    pts = strokes[0].points * PPM
    for corner in ((40, 40), (120, 40), (120, 120), (40, 120)):
        d = np.hypot(pts[:, 0] - corner[0], pts[:, 1] - corner[1]).min()
        assert d < 3.0, (corner, d)
    # the sides are straight
    side = pts[(np.abs(pts[:, 1] - 80) < 20) & (pts[:, 0] < 80)]
    assert np.abs(side[:, 0] - 40).max() < 1.0
    # total length close to the perimeter 320 px
    L = strokes[0].length() * PPM
    assert 290 < L < 330


# ------------------------------------------------------- real photographs


def test_astronaut_draws_more_with_more_detail(astro):
    counts, lengths = [], []
    for d in (0.1, 0.4, 0.7, 1.0):
        doc = trace_line_drawing(astro, _classic(detail=d))
        sp = _lines(doc)
        counts.append(len(sp))
        lengths.append(sum(s.length() for s in sp))
        assert doc.meta["strokes"] == len(sp) and doc.meta["mode"] == "lines"
        assert doc.meta["detail"] == d
    assert counts == sorted(counts) and counts[0] < counts[-1]
    assert lengths == sorted(lengths) and lengths[0] < 0.9 * lengths[-1]
    assert counts[1] > 50, "default-ish detail should draw a portrait, not a few marks"
    assert lengths[1] > 1000


def test_astronaut_default_is_a_drawing_not_a_scribble(astro):
    doc = trace_line_drawing(astro, _classic())
    ink = rasterize.line_coverage(doc.layers[-1], doc.width_mm, doc.height_mm, 5.0, 0.2).mean()
    assert 0.01 < ink < 0.12


def test_no_stroke_shorter_than_minimum_and_all_on_page(astro):
    for curves in (False, True):
        s = _classic(detail=0.8, min_length_mm=4.0, curves=curves)
        doc = trace_line_drawing(astro, s)
        sp = _lines(doc)
        assert len(sp) > 20
        for sub in sp:
            assert sub.length(0.01) >= 4.0 * 0.97
            assert sub.is_finite()
            assert sub.points.min() >= 0.0
            assert sub.points[:, 0].max() <= doc.width_mm
            assert sub.points[:, 1].max() <= doc.height_mm
            assert sub.curved == curves
    longer = trace_line_drawing(astro, _classic(detail=0.8, min_length_mm=10.0))
    assert len(_lines(longer)) < len(sp)


def test_camera_picture_draws_something_sensible():
    cam = _camera()
    doc = trace_line_drawing(cam, _classic())
    assert 40 < len(_lines(doc)) < 3000
    assert doc.problems() == []
    assert doc.layers[0].name == "Lines" and doc.layers[0].mode == "line"
    assert doc.layers[0].meta == {"kind": "lines", "weight": "all"}
    assert doc.meta["engine"] == "classic"


def test_colors_are_used(astro):
    doc = trace_line_drawing(astro, _classic(shadows=0.2), color=(1, 2, 3), shadow_color=(9, 8, 7))
    assert doc.layers[0].color == (9, 8, 7)
    assert doc.layers[1].color == (1, 2, 3)
    assert doc.problems() == []


def test_shadows_layer_is_first_and_matches_dark_area(astro):
    s = _classic(shadows=0.25)
    doc = trace_line_drawing(astro, s)
    assert [l.name for l in doc.layers] == ["Shadows", "Lines"]
    sh = doc.layers[0]
    assert sh.mode == "fill" and sh.meta == {"kind": "shadows", "tone": 0.1}
    assert all(sub.closed for sub in sh.subpaths)
    ppm = astro.px_per_mm
    cov = rasterize.fill_coverage(sh, doc.width_mm, doc.height_mm, ppm, supersample=2)
    smoothed = ndimage.gaussian_filter(astro.grey.astype(np.float32), s.smooth_mm * ppm, mode="nearest")
    expected = (smoothed < 0.25).mean()
    assert expected > 0.05
    assert cov.mean() == pytest.approx(expected, rel=0.05)
    # without shadows there is only the lines layer
    assert [l.name for l in trace_line_drawing(astro, _classic()).layers] == ["Lines"]


def _travel(strokes):
    total = 0.0
    for a, b in zip(strokes[:-1], strokes[1:]):
        end = a.points[0] if a.closed else a.points[-1]
        total += float(np.hypot(*(b.points[0] - end)))
    return total


def test_ordering_reduces_idle_travel(astro):
    doc = trace_line_drawing(astro, _classic())
    ordered = _lines(doc)
    rng = np.random.default_rng(1)
    shuffled = [ordered[i] for i in rng.permutation(len(ordered))]
    assert _travel(ordered) < 0.25 * _travel(shuffled)
    # the same strokes, only reordered/reversed
    assert len(ordered) == len(shuffled)
    # and no worse than the scan order the linker produces
    scan = sorted(ordered, key=lambda s: (round(float(s.points[:, 1].min()), 1), float(s.points[:, 0].min())))
    assert _travel(ordered) < _travel(scan)


def test_edges_from_a_hard_edged_picture_do_not_cross_page_border():
    g = np.ones((100, 100))
    g[:, :50] = 0.0
    doc = trace_line_drawing(_prepared(g), _classic())
    for sub in _lines(doc):
        assert sub.points.min() >= 0
        assert sub.points[:, 0].max() <= doc.width_mm + 1e-9


# ============================================================ joining stroke ends

# Strokes here are in millimetres with points 0.1 mm apart, like the tracer's
# own resampled strokes at 10 px/mm.


def _seg(x0, y0, x1, y1, step=0.1):
    n = max(int(round(float(np.hypot(x1 - x0, y1 - y0)) / step)), 1)
    t = np.linspace(0.0, 1.0, n + 1)[:, None]
    return np.array([x0, y0]) * (1 - t) + np.array([x1, y1]) * t


def test_join_two_collinear_segments_with_a_small_gap():
    a, b = _seg(0, 0, 5, 0), _seg(5.4, 0, 10, 0)
    out = linedraw._join_ends([(a, False, 0.8), (b, False, 0.4)])
    assert len(out) == 1 and not out[0][1]
    pts = out[0][0]
    assert _path_length(pts) == pytest.approx(10.0, abs=0.01)
    assert np.allclose(pts[:, 1], 0.0)
    assert (np.diff(pts[:, 0]) > 0).all() or (np.diff(pts[:, 0]) < 0).all()
    # strength is the length-weighted mean (5.0 mm at 0.8, 4.6 mm at 0.4)
    assert out[0][2] == pytest.approx((5.0 * 0.8 + 4.6 * 0.4) / 9.6)


def test_join_does_not_care_which_way_each_stroke_runs():
    a, b = _seg(0, 0, 5, 0), _seg(5.4, 0, 10, 0)
    for pa, pb in ((a, b), (a[::-1], b), (a, b[::-1]), (a[::-1], b[::-1]), (b, a)):
        out = linedraw._join_ends([(pa.copy(), False, 1.0), (pb.copy(), False, 1.0)])
        assert len(out) == 1
        assert _path_length(out[0][0]) == pytest.approx(10.0, abs=0.01)


def test_join_refuses_perpendicular_segments():
    a = _seg(0, 0, 5, 0)
    b = _seg(5.4, 0, 5.4, 5)  # starts near a's end but heads away at a right angle
    out = linedraw._join_ends([(a, False, 1.0), (b, False, 1.0)])
    assert len(out) == 2
    c = _seg(5.4, -5, 5.4, 0)  # arrives at the same spot from above
    assert len(linedraw._join_ends([(a, False, 1.0), (c, False, 1.0)])) == 2


def test_join_turn_limit_is_fifty_degrees():
    a = _seg(0, 0, 5, 0)
    for deg, joined in ((30, True), (45, True), (65, False), (90, False)):
        rad = np.radians(deg)
        b = _seg(5.4, 0, 5.4 + 5 * np.cos(rad), 5 * np.sin(rad))
        out = linedraw._join_ends([(a, False, 1.0), (b, False, 1.0)])
        assert (len(out) == 1) is joined, deg


def test_join_ignores_gaps_beyond_the_reach_and_closed_strokes():
    a = _seg(0, 0, 5, 0)
    far = _seg(6.0, 0, 10, 0)  # 1.0 mm gap: beyond 0.7 mm
    assert len(linedraw._join_ends([(a, False, 1.0), (far, False, 1.0)])) == 2
    near = _seg(5.4, 0, 10, 0)
    closed = (near[:-1], True, 1.0)  # same geometry but declared closed: it has no ends
    assert len(linedraw._join_ends([(a, False, 1.0), closed])) == 2
    assert linedraw._join_ends([]) == []


def test_join_chains_three_pieces_into_one():
    pieces = [_seg(0, 0, 3, 0), _seg(3.4, 0, 6, 0), _seg(6.4, 0, 9, 0)]
    out = linedraw._join_ends([(p, False, 1.0) for p in pieces])
    assert len(out) == 1
    assert _path_length(out[0][0]) == pytest.approx(9.0, abs=0.01)


def _path_length(pts):
    return float(np.hypot(*np.diff(pts, axis=0).T).sum())


def _total(items):
    return sum(linedraw._length(p, c) for p, c, _ in items)


def test_joining_never_adds_strokes_and_fixes_broken_junctions(astro):
    s = _classic(detail=0.5)
    raw = linedraw._classic_strokes(astro, s)
    joined = linedraw._join_ends(raw)
    assert len(joined) <= len(raw)
    assert len(joined) < len(raw), "the classic engine breaks lines at junctions; joining must mend some"
    # nothing is lost: the joined strokes are at least as long in total
    assert _total(joined) >= _total(raw) - 1e-6


def test_trace_joins_before_the_length_filter(astro):
    """The strokes kept are those of the JOINED set that reach the minimum
    length, not those that each fragment reached alone."""
    short = _classic(detail=0.5, min_length_mm=2.0, simplify_mm=0.0, curves=False)
    raw = linedraw._classic_strokes(astro, short)
    joined = linedraw._join_ends(raw)
    n_joined = sum(1 for p, c, _ in joined if linedraw._length(p, c) >= 2.0)
    n_raw = sum(1 for p, c, _ in raw if linedraw._length(p, c) >= 2.0)
    assert len(_lines(trace_line_drawing(astro, short))) == n_joined
    assert n_joined != n_raw or len(joined) < len(raw)


# =========================================================== two layers (classic)


def test_two_layers_split_at_the_median_stroke_strength_classic(astro):
    s = _classic(detail=0.5, two_layers=True)
    doc = trace_line_drawing(astro, s, color=(1, 2, 3), fine_color=(9, 8, 7))
    assert [l.name for l in doc.layers] == ["Lines, fine", "Lines, bold"]
    fine, bold = doc.layers
    assert fine.color == (9, 8, 7) and bold.color == (1, 2, 3)
    assert fine.meta == {"kind": "lines", "weight": "fine"}
    assert bold.meta == {"kind": "lines", "weight": "bold"}
    assert fine.mode == bold.mode == "line"
    assert len(fine.subpaths) > 20 and len(bold.subpaths) > 20
    assert abs(len(fine.subpaths) - len(bold.subpaths)) <= 1
    assert doc.meta["strokes"] == len(fine.subpaths) + len(bold.subpaths)
    assert doc.problems() == []
    # bold strokes lie on stronger edges: independent measurement of the gradient
    smoothed = linedraw._smooth(astro.grey, s.smooth_mm * astro.px_per_mm)
    mag = linedraw._gradient(smoothed)[2]

    def mean_gradient(layer):
        vals = []
        for sub in layer.subpaths:
            xy = sub.flatten(0.02) * astro.px_per_mm - 0.5
            vals.append(float(linedraw._sample(mag, xy).mean()))
        return np.array(vals)

    gf, gb = mean_gradient(fine), mean_gradient(bold)
    assert np.median(gb) > 1.5 * np.median(gf)
    assert np.percentile(gb, 10) > 0.8 * np.median(gf)
    # the two layers together are the one-layer drawing, stroke for stroke
    one = trace_line_drawing(astro, _classic(detail=0.5))
    assert one.meta["strokes"] == doc.meta["strokes"]
    assert one.layers[0].meta == {"kind": "lines", "weight": "all"}


def test_two_layers_with_shadows_and_with_nothing_to_draw():
    g = np.full((60, 80), 0.5)
    doc = trace_line_drawing(_prepared(g), _classic(two_layers=True, shadows=0.2))
    assert [l.name for l in doc.layers] == ["Shadows", "Lines, fine", "Lines, bold"]
    assert doc.meta["strokes"] == 0 and all(not l.subpaths for l in doc.layers[1:])


def test_two_layers_on_the_default_gives_fine_then_bold(astro):
    doc = trace_line_drawing(astro, LineSettings(engine="classic", shadows=0.2))
    assert [l.name for l in doc.layers] == ["Shadows", "Lines, fine", "Lines, bold"]
    assert doc.layers[2].color == (0, 0, 0) and doc.layers[1].color == (0, 160, 255)


# ===================================================================== fallback


def _rgb_of(prepared: Prepared) -> np.ndarray:
    g = np.rint(np.asarray(prepared.grey) * 255).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def test_neural_without_a_colour_picture_falls_back_and_says_why(astro):
    for engine in ("neural", "auto"):
        doc = trace_line_drawing(astro, _classic(engine=engine, detail=0.5))
        assert doc.meta["engine"] == "classic"
        assert doc.meta["engine_note"]
        assert doc.meta["strokes"] > 20


def test_neural_with_no_model_falls_back_and_says_why(astro, tmp_path, monkeypatch):
    monkeypatch.setenv(neural.MODELS_ENV, str(tmp_path))
    rgb = _rgb_of(astro)
    classic = trace_line_drawing(astro, _classic(engine="classic"), rgb=rgb)
    for engine in ("neural", "auto"):
        doc = trace_line_drawing(astro, _classic(engine=engine), rgb=rgb)
        assert doc.meta["engine"] == "classic"
        assert neural.MODEL_FILE in doc.meta["engine_note"]
        assert doc.meta["strokes"] == classic.meta["strokes"]
    assert "engine_note" not in classic.meta
    assert classic.meta["engine"] == "classic"


def test_a_colour_picture_of_the_wrong_size_falls_back(astro, monkeypatch):
    monkeypatch.setattr(neural, "unavailable_reason", lambda: None)
    doc = trace_line_drawing(astro, _classic(engine="neural"), rgb=_rgb_of(astro)[:-3])
    assert doc.meta["engine"] == "classic" and "does not match" in doc.meta["engine_note"]


def test_a_failing_network_falls_back_and_says_why(astro, monkeypatch):
    monkeypatch.setattr(neural, "unavailable_reason", lambda: None)

    def boom(rgb, quality="best"):
        raise RuntimeError("simulated crash")

    monkeypatch.setattr(neural, "edge_strength", boom)
    doc = trace_line_drawing(astro, _classic(engine="neural"), rgb=_rgb_of(astro))
    assert doc.meta["engine"] == "classic"
    assert "simulated crash" in doc.meta["engine_note"]
    assert doc.meta["strokes"] > 20


def test_neural_thresholds_follow_detail():
    lo, hi = linedraw.neural_thresholds(0.5)
    assert (lo, hi) == (pytest.approx(0.42 * 0.375), pytest.approx(0.375))
    assert linedraw.neural_thresholds(1.0) == (pytest.approx(0.42 * 0.20), pytest.approx(0.20))
    assert linedraw.neural_thresholds(0.0)[1] == pytest.approx(0.55)
    assert linedraw.neural_thresholds(5.0) == linedraw.neural_thresholds(1.0)


# ================================================================ neural engine
# These need the DexiNed model; without it they are skipped with the reason.

MODEL_DIR = Path(r"L:\_scratch\greylayers\models\all")


@pytest.fixture(scope="module")
def net_env():
    if not (MODEL_DIR / neural.MODEL_FILE).is_file():
        pytest.skip(f"the DexiNed model file is not at {MODEL_DIR / neural.MODEL_FILE}")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(neural.MODELS_ENV, str(MODEL_DIR))
        if not neural.available():
            pytest.skip(f"neural edge finder unavailable: {neural.unavailable_reason()}")
        yield


def _photo(name: str, width: int = 1000, ppm: float = 10.0):
    """(Prepared, rgb) of a scikit-image sample photograph at ``width`` px."""
    from skimage import data

    img = Image.fromarray(getattr(data, name)()).convert("RGB")
    h = round(img.height * width / img.width)
    img = img.resize((width, h), Image.LANCZOS)
    prep = Prepared(grey=to_grey(img), width_mm=width / ppm, height_mm=h / ppm, px_per_mm=ppm)
    return prep, np.asarray(img)


@pytest.fixture(scope="module")
def astro1000(net_env):
    return _photo("astronaut")


def _neural(**kw) -> LineSettings:
    kw.setdefault("engine", "neural")
    kw.setdefault("two_layers", False)
    return LineSettings(**kw)


def _total_length(doc) -> float:
    return sum(s.length(0.01) for s in _lines(doc))


def test_neural_disc_strokes_follow_the_true_circle(net_env):
    n, r = 320, 100.0
    g, (cx, cy, _) = _disc(n=n, cx=160.4, cy=159.6, r=r)
    rgb = np.stack([np.rint(g * 255).astype(np.uint8)] * 3, axis=-1)
    prep = _prepared(g, ppm=10.0)
    s = _neural(detail=0.5, simplify_mm=0.0, curves=False)
    doc = trace_line_drawing(prep, s, rgb=rgb)
    assert doc.meta["engine"] == "neural" and "engine_note" not in doc.meta
    strokes = _lines(doc)
    assert 1 <= len(strokes) <= 3
    pts = np.vstack([sub.points for sub in strokes]) * 10.0
    dev = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
    assert dev.mean() < 1.5, dev.mean()
    assert np.percentile(dev, 99) < 3.0
    # it goes all the way round, and nothing is drawn inside or outside
    ang = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    assert np.histogram(ang, bins=12, range=(-np.pi, np.pi))[0].min() > 0
    assert _total_length(doc) * 10.0 == pytest.approx(2 * np.pi * r, rel=0.1)


def test_neural_flat_picture_gives_no_strokes(net_env):
    g = np.full((200, 300), 0.7)
    rgb = np.full((200, 300, 3), 178, dtype=np.uint8)
    doc = trace_line_drawing(_prepared(g, 10.0), _neural(), rgb=rgb)
    assert doc.meta["engine"] == "neural" and doc.meta["strokes"] == 0


def test_neural_draws_less_than_classic_on_a_portrait(astro1000):
    prep, rgb = astro1000
    n = trace_line_drawing(prep, _neural(detail=0.5), rgb=rgb)
    c = trace_line_drawing(prep, _classic(detail=0.5), rgb=rgb)
    assert n.meta["engine"] == "neural" and c.meta["engine"] == "classic"
    ns, cs = len(_lines(n)), len(_lines(c))
    assert 50 < ns < cs, (ns, cs)
    assert _total_length(n) < _total_length(c), (_total_length(n), _total_length(c))
    assert _total_length(n) > 1000, "a portrait outline is more than a few marks"


def test_neural_stroke_count_rises_with_detail(astro1000):
    prep, rgb = astro1000
    counts, lengths = [], []
    for d in (0.0, 0.3, 0.6, 1.0):
        doc = trace_line_drawing(prep, _neural(detail=d), rgb=rgb)
        counts.append(len(_lines(doc)))
        lengths.append(_total_length(doc))
        assert doc.meta["detail"] == d and doc.meta["mode"] == "lines"
    assert counts == sorted(counts) and counts[0] < counts[-1], counts
    assert lengths == sorted(lengths) and lengths[0] < 0.9 * lengths[-1], lengths


def test_auto_engine_uses_the_network_when_it_can(astro1000):
    prep, rgb = astro1000
    auto = trace_line_drawing(prep, _neural(engine="auto"), rgb=rgb)
    assert auto.meta["engine"] == "neural" and "engine_note" not in auto.meta
    forced = trace_line_drawing(prep, _neural(), rgb=rgb)
    assert auto.meta["strokes"] == forced.meta["strokes"]


def test_line_drawing_auto_quality_follows_the_measured_speed(net_env, monkeypatch):
    def refuse():
        raise AssertionError("the speed must not be timed when it is already known")

    monkeypatch.setattr(neural, "_measure_speed", refuse)
    g = np.full((60, 80), 0.7)
    g[20:40, 30:50] = 0.1
    rgb = np.stack([np.rint(g * 255).astype(np.uint8)] * 3, axis=-1)
    prep = _prepared(g, 10.0)
    asked: list[str] = []
    real = neural.edge_strength
    monkeypatch.setattr(neural, "edge_strength", lambda r, q="best": (asked.append(q), real(r, q))[1])
    try:
        for speed, expected in ((20, "best"), (2, "fast")):
            neural._reset()
            neural._set_speed(speed)
            doc = trace_line_drawing(prep, _neural(quality="auto"), rgb=rgb)
            assert doc.meta["engine"] == "neural" and doc.meta["quality"] == expected, speed
            assert neural.auto_quality() == expected
        assert asked == ["best", "fast"]
        # an explicit quality is passed on as it is
        asked.clear()
        doc = trace_line_drawing(prep, _neural(quality="fast"), rgb=rgb)
        assert asked == ["fast"] and doc.meta["quality"] == "fast"
    finally:
        neural._reset()


def test_neural_ignores_smooth_mm(astro1000):
    prep, rgb = astro1000
    a = trace_line_drawing(prep, _neural(smooth_mm=0.1), rgb=rgb)
    b = trace_line_drawing(prep, _neural(smooth_mm=2.0), rgb=rgb)
    assert len(_lines(a)) == len(_lines(b))
    assert np.allclose(_lines(a)[0].points, _lines(b)[0].points)


def test_neural_fast_and_best_both_draw(astro1000):
    prep, rgb = astro1000
    fast = trace_line_drawing(prep, _neural(quality="fast"), rgb=rgb)
    best = trace_line_drawing(prep, _neural(quality="best"), rgb=rgb)
    assert len(_lines(fast)) > 50 and len(_lines(best)) > 50
    assert fast.meta["strokes"] != best.meta["strokes"] or _total_length(fast) != _total_length(best)


def test_neural_two_layers_split_at_the_median_strength(astro1000):
    prep, rgb = astro1000
    s = _neural(detail=0.5, two_layers=True)
    doc = trace_line_drawing(prep, s, rgb=rgb, color=(5, 5, 5), shadow_color=(0, 0, 255))
    assert [l.name for l in doc.layers] == ["Lines, fine", "Lines, bold"]
    fine, bold = doc.layers
    assert fine.color == (0, 160, 255) and bold.color == (5, 5, 5) and fine.color != bold.color
    assert len(fine.subpaths) > 20 and len(bold.subpaths) > 20
    assert abs(len(fine.subpaths) - len(bold.subpaths)) <= 1
    assert fine.meta == {"kind": "lines", "weight": "fine"} and bold.meta == {"kind": "lines", "weight": "bold"}
    assert doc.meta["strokes"] == len(fine.subpaths) + len(bold.subpaths)
    # independent measurement: the edge strength under each stroke
    prob = neural.edge_strength(rgb, s.quality)

    def mean_strength(layer):
        return np.array(
            [float(linedraw._sample(prob, sub.flatten(0.02) * 10.0 - 0.5).mean()) for sub in layer.subpaths]
        )

    sf, sb = mean_strength(fine), mean_strength(bold)
    assert np.median(sb) > np.median(sf)
    assert np.percentile(sb, 10) > np.percentile(sf, 10)
    assert doc.problems() == []
    # with shadows the order is Shadows, fine, bold
    shaded = trace_line_drawing(prep, _neural(two_layers=True, shadows=0.2), rgb=rgb)
    assert [l.name for l in shaded.layers] == ["Shadows", "Lines, fine", "Lines, bold"]


def test_neural_strokes_stay_on_the_page_and_respect_the_minimum(astro1000):
    prep, rgb = astro1000
    for curves in (False, True):
        doc = trace_line_drawing(prep, _neural(detail=0.8, min_length_mm=4.0, curves=curves), rgb=rgb)
        sp = _lines(doc)
        assert len(sp) > 20
        for sub in sp:
            assert sub.length(0.01) >= 4.0 * 0.97
            assert sub.is_finite() and sub.curved == curves
            assert sub.points.min() >= 0.0
            assert sub.points[:, 0].max() <= doc.width_mm and sub.points[:, 1].max() <= doc.height_mm


def test_neural_joining_never_adds_strokes(astro1000):
    prep, rgb = astro1000
    s = _neural(detail=0.5)
    raw = linedraw._neural_strokes(neural.edge_strength(rgb, s.quality), prep, s)
    joined = linedraw._join_ends(raw)
    assert len(joined) <= len(raw)
    assert _total(joined) >= _total(raw) - 1e-6


def test_neural_portrait_has_both_eyes_at_default_detail(astro1000):
    """The astronaut's eyes are small features (about 4 mm wide on a 100 mm
    page); the magnified passes of "best" are what recover them."""
    prep, rgb = astro1000
    doc = trace_line_drawing(prep, _neural(detail=0.5), rgb=rgb)
    cov = rasterize.line_coverage(doc.layers[0], doc.width_mm, doc.height_mm, 10.0, 0.14)
    for name, (x_mm, y_mm) in {"left eye": (38.6, 19.9), "right eye": (51.0, 19.9)}.items():
        x, y = int(x_mm * 10), int(y_mm * 10)
        window = cov[y - 25 : y + 25, x - 25 : x + 25]  # 5 mm square around the eye
        ink_mm = window.sum() * 0.01 / 0.14  # mm^2 of ink / pen width = mm of line
        assert ink_mm > 4.0, f"{name}: only {ink_mm:.1f} mm of line"
