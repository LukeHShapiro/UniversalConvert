"""Clean lines, checked on pictures whose right answer is known (a light object
with two black windows and a few straight lines on a noisy darker background,
drawn here so every distance can be measured against the true shape) and on a
real photograph.

Most checks give the tracer the object's exact mask, so that what is measured
is the tracing and not the neural network's guess at the mask; one test runs
the real subject finder on the same picture. Tests that need a network skip
(with the reason) when its model file is absent.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.morphology import disk
from skimage.morphology import disk

from universalconvert import clean, neural, subject
from universalconvert.linedraw import trace_line_drawing
from universalconvert.model import Document, Layer, Subpath
from universalconvert.prep import Prepared, prepare, prepare_rgb
from universalconvert.rasterize import fill_coverage
from universalconvert.settings import CleanSettings, LineSettings, PrepSettings

MODEL_DIR = Path(r"L:\_scratch\greylayers\models\all")
HAVE_MODELS = (MODEL_DIR / neural.MODEL_FILE).is_file() and (MODEL_DIR / subject.MODEL_FILE).is_file()
needs_models = pytest.mark.skipif(
    not HAVE_MODELS, reason=f"the edge-finder and subject-finder model files are not both in {MODEL_DIR}"
)

PPM = 10.0
W_MM, H_MM = 60.0, 40.0
CX, CY, A, B = 30.0, 20.0, 23.0, 15.0          # the object: an ellipse
WINDOWS = [(19.0, 15.0, 27.0, 22.0), (33.0, 15.0, 41.0, 22.0)]   # black, inside it
BUOY = (3.0, 3.0, 9.0, 8.0)                    # black, outside it: a trap
LINES_Y = (12.0, 27.0)                         # dark lines across the object


@pytest.fixture(autouse=True)
def _models(monkeypatch):
    """Point at the models when present; otherwise an empty folder, so a
    machine with a model somewhere else cannot change what a test sees."""
    monkeypatch.setenv(neural.MODELS_ENV, str(MODEL_DIR if HAVE_MODELS else Path(__file__).parent / "no-models"))
    neural._clear_cache()
    subject._reset()
    yield
    neural._clear_cache()
    subject._reset()


# ------------------------------------------------------------------ pictures


def scene(cx: float = CX, seed: int = 3):
    """(Prepared, rgb, object mask). A light grey ellipse (0.80) on a darker
    noisy background (0.50), with two black windows and two thin dark lines
    inside it and a black buoy outside it."""
    w, h = int(W_MM * PPM), int(H_MM * PPM)
    rng = np.random.default_rng(seed)
    yy, xx = (np.mgrid[0:h, 0:w] + 0.5) / PPM
    obj = ((xx - cx) / A) ** 2 + ((yy - CY) / B) ** 2 <= 1.0
    grey = np.where(obj, 0.80, 0.50)

    def rect(x0, y0, x1, y1, v):
        grey[(xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)] = v

    for r in WINDOWS:
        rect(*r, 0.03)
    rect(*BUOY, 0.03)
    for y in LINES_Y:
        rect(14.0, y, 46.0, y + 0.3, 0.45)
    grey = np.clip(grey + rng.normal(0, 0.03, grey.shape), 0, 1).astype(np.float32)
    rgb = np.repeat((grey[..., None] * 255).astype(np.uint8), 3, axis=2)
    return Prepared(grey, W_MM, H_MM, PPM), rgb, obj


@pytest.fixture
def exact_subject(monkeypatch):
    """The subject finder answers with the object's true mask; the edge
    finder is forced to the classic engine so nothing depends on a network."""

    def install(mask: np.ndarray | None, classic: bool = True):
        monkeypatch.setattr(subject, "unavailable_reason", lambda: None)
        monkeypatch.setattr(subject, "subject_mask", lambda rgb, threshold=0.5: mask)
        if classic:
            monkeypatch.setattr(neural, "unavailable_reason", lambda: "Forced classic for this test.")

    return install


def _run(mask, settings: CleanSettings | None = None, cx: float = CX, classic: bool = True, install=None) -> Document:
    prepared, rgb, obj = scene(cx)
    install(obj if mask is True else mask, classic)
    return clean.trace_clean(prepared, settings or CleanSettings(), rgb)


def _layer(doc: Document, name: str) -> Layer:
    return next(l for l in doc.layers if l.name == name)


def _polys(layer: Layer, tol: float = 0.01) -> list[np.ndarray]:
    return [np.asarray(s.flatten(tol)) for s in layer.subpaths]


def _ellipse_edge(step_mm: float = 0.02) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, int(2 * np.pi * A / step_mm))
    return np.column_stack([CX + A * np.cos(t), CY + B * np.sin(t)])


def _rect_edge(r, step_mm: float = 0.02) -> np.ndarray:
    x0, y0, x1, y1 = r
    xs, ys = np.arange(x0, x1, step_mm), np.arange(y0, y1, step_mm)
    return np.vstack([
        np.column_stack([xs, np.full_like(xs, y0)]), np.column_stack([xs, np.full_like(xs, y1)]),
        np.column_stack([np.full_like(ys, x0), ys]), np.column_stack([np.full_like(ys, x1), ys]),
    ])


def _dense(p: np.ndarray, step_mm: float = 0.02) -> np.ndarray:
    """Points along the polyline ``p`` every ``step_mm`` (flattened curves have
    vertices several millimetres apart, which would overstate any gap)."""
    seg = np.hypot(*np.diff(p, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    grid = np.arange(0.0, s[-1], step_mm)
    return np.column_stack([np.interp(grid, s, p[:, 0]), np.interp(grid, s, p[:, 1])])


def _worst_gap(drawn: np.ndarray, truth: np.ndarray, closed: bool = False) -> float:
    """The larger of: how far a point of the drawing is from the true edge, and
    how far a true edge point is from the drawing (mm). ``drawn`` is a
    polyline (``closed``: its last point joins back to its first)."""
    drawn = np.vstack([drawn, drawn[:1]]) if closed else drawn
    drawn = _dense(drawn)
    return max(float(cKDTree(truth).query(drawn)[0].max()), float(cKDTree(drawn).query(truth)[0].max()))


def _centre(p: np.ndarray) -> np.ndarray:
    return p.mean(axis=0)


# ----------------------------------------------------------- the outline


def test_outline_is_one_closed_curve_on_the_objects_edge(exact_subject):
    doc = _run(True, install=exact_subject)
    out = _layer(doc, "Outline")
    assert out.mode == "line" and out.meta == {"kind": "clean", "part": "outline"}
    assert len(out.subpaths) == 1
    sub = out.subpaths[0]
    assert sub.closed and sub.curved
    gap = _worst_gap(_polys(out)[0], _ellipse_edge(), closed=True)
    assert gap < 0.6, f"outline is {gap:.2f} mm from the object's true edge"


def test_pieces_under_twenty_square_millimetres_have_no_outline(exact_subject):
    prepared, rgb, obj = scene()
    speck = np.zeros_like(obj)
    speck[100:140, 100:140] = True  # 4 x 4 mm = 16 mm2
    exact_subject(obj | speck)
    doc = clean.trace_clean(prepared, CleanSettings(), rgb)
    assert len(_layer(doc, "Outline").subpaths) == 1


# ---------------------------------------------------------- the features


def test_two_black_windows_are_exactly_two_feature_shapes(exact_subject):
    doc = _run(True, install=exact_subject)
    feats = _layer(doc, "Features")
    assert feats.mode == "line" and feats.meta == {"kind": "clean", "part": "features"}
    assert len(feats.subpaths) == 2 and doc.meta["features"] == 2
    assert all(s.closed for s in feats.subpaths)
    polys = _polys(feats)
    for win in WINDOWS:
        centre = np.array([(win[0] + win[2]) / 2, (win[1] + win[3]) / 2])
        match = min(polys, key=lambda p: float(np.hypot(*(_centre(p) - centre))))
        gap = _worst_gap(match, _rect_edge(win), closed=True)
        assert gap < 0.5, f"window {win}: {gap:.2f} mm from its true rectangle"
    # the buoy outside the object is not a feature of it
    for p in polys:
        assert not (BUOY[0] - 1 < _centre(p)[0] < BUOY[2] + 1 and BUOY[1] - 1 < _centre(p)[1] < BUOY[3] + 1)


def test_fill_features_switches_the_features_layer_between_line_and_fill(exact_subject):
    lines = _layer(_run(True, CleanSettings(), install=exact_subject), "Features")
    filled_doc = _run(True, CleanSettings(fill_features=True), install=exact_subject)
    filled = _layer(filled_doc, "Features")
    assert (lines.mode, "tone" in lines.meta) == ("line", False)
    assert filled.mode == "fill" and filled.meta == {"kind": "clean", "part": "features", "tone": 0.08}
    assert len(filled.subpaths) == len(lines.subpaths) == 2
    assert filled_doc.problems() == []
    # what would burn is the two windows: 2 x (8 x 7) mm
    cov = fill_coverage(filled, W_MM, H_MM, PPM, 2)
    area = float(cov.sum()) / (PPM * PPM)
    assert area == pytest.approx(2 * 8.0 * 7.0, rel=0.05)


def test_a_small_closed_shape_from_the_line_finder_is_a_feature(exact_subject, monkeypatch):
    """A porthole: a ring drawn by the line finder, 5 mm round, well inside
    the subject, with a medium-grey disc (not dark enough to be a feature) in
    it. A ring round plain surface, with no grey change, is not drawn."""
    prepared, rgb, obj = scene()
    exact_subject(obj)
    yy, xx = (np.mgrid[0:prepared.grey.shape[0], 0:prepared.grey.shape[1]] + 0.5) / PPM
    prepared.grey[(xx - 30.0) ** 2 + (yy - 29.0) ** 2 < 0.8 ** 2] = 0.55
    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    ring = np.column_stack([30 + 0.8 * np.cos(t), 29 + 0.8 * np.sin(t)])  # 5 mm round, at the lower middle
    tiny = np.column_stack([30 + 0.2 * np.cos(t), 33 + 0.2 * np.sin(t)])  # 1.3 mm round: too small
    big = np.column_stack([20 + 4.0 * np.cos(t), 20 + 4.0 * np.sin(t)])   # 25 mm round: too big
    outside = np.column_stack([6 + 0.8 * np.cos(t), 20 + 0.8 * np.sin(t)])  # 5 mm round, outside the object
    plain = np.column_stack([22 + 0.8 * np.cos(t), 31 + 0.8 * np.sin(t)])  # 5 mm round, nothing in it
    _stub_lines(monkeypatch, [(ring, True), (tiny, True), (big, True), (outside, True), (plain, True)])
    doc = clean.trace_clean(prepared, CleanSettings(detail=0.0), rgb)
    polys = _polys(_layer(doc, "Features"))
    assert len(polys) == 3  # two windows and the porthole
    porthole = min(polys, key=lambda p: float(np.hypot(*(_centre(p) - np.array([30, 29])))))
    assert float(np.hypot(*(_centre(porthole) - np.array([30, 29])))) < 0.1
    assert _worst_gap(porthole, _dense(np.vstack([ring, ring[:1]])), closed=True) < 0.1


# -------------------------------------------------------------- main lines


def _stub_lines(monkeypatch, strokes):
    """Make the line finder return exactly ``strokes`` ((points in mm, closed)
    pairs) so the clean-up of main lines is measured on known input."""
    def fake(prepared, settings, color=(0, 0, 0), shadow_color=(0, 0, 255), rgb=None, **kw):
        # the strokes are given in page coordinates; when the tracer hands over
        # only the subject's box, answer in that picture's own coordinates
        off = np.zeros(2)
        if prepared.grey.shape != (int(H_MM * PPM), int(W_MM * PPM)):
            x0, y0, _, _ = clean._subject_box(scene()[2], PPM)
            off = np.array([x0 / PPM, y0 / PPM])
        subs = [Subpath(np.asarray(p, dtype=float) - off, closed=c) for p, c in strokes
                if _length(np.asarray(p), c) >= settings.min_length_mm]
        return Document(prepared.width_mm, prepared.height_mm, [Layer("Lines", color, "line", subs)],
                        meta={"mode": "lines", "strokes": len(subs), "engine": "classic"})

    monkeypatch.setattr(clean, "trace_line_drawing", fake)


def _length(p: np.ndarray, closed: bool) -> float:
    q = np.vstack([p, p[:1]]) if closed else p
    return float(np.hypot(*np.diff(q, axis=0).T).sum())


def _hline(y: float, x0: float = 15.0, x1: float = 45.0) -> np.ndarray:
    x = np.linspace(x0, x1, 31)
    return np.column_stack([x, np.full_like(x, y)])


def _only_lines(**kw) -> CleanSettings:
    return CleanSettings(features=False, outline=False, **kw)


@needs_models
def test_main_lines_follow_the_dark_lines_and_stay_inside_the_object(exact_subject):
    doc = _run(True, CleanSettings(detail=0.5), classic=False, install=exact_subject)
    assert doc.meta["engine"] == "neural"
    lines = _layer(doc, "Main lines")
    assert lines.mode == "line" and lines.meta == {"kind": "clean", "part": "lines"}
    polys = _polys(lines)
    assert len(polys) == doc.meta["strokes"] <= 2 * len(LINES_Y)
    for y in LINES_Y:
        # the network sees only the subject's box, and may draw a long line in two overlapping pieces
        mine = [p for p in polys if abs(float(np.median(p[:, 1])) - (y + 0.15)) < 0.5]
        assert 1 <= len(mine) <= 2, f"no stroke along the line at y = {y}"
        assert all(np.abs(p[:, 1] - (y + 0.15)).max() < 0.5 for p in mine)
        assert max(p[:, 0].max() for p in mine) - min(p[:, 0].min() for p in mine) > 28.0  # the line is 32 mm long
    # none lies outside the object (half a millimetre of slack for the pen width)
    for p in polys:
        r = ((p[:, 0] - CX) / (A + 0.5)) ** 2 + ((p[:, 1] - CY) / (B + 0.5)) ** 2
        assert (r <= 1.0).all()
    # the object's own edge, the windows and the buoy are drawn by other layers or not at all
    for p in polys:
        assert not (p[:, 1] < 11.0).any() and not (p[:, 1] > 29.0).any()


def test_main_lines_in_the_subject_are_kept_and_those_outside_are_not(exact_subject, monkeypatch):
    prepared, rgb, obj = scene()
    exact_subject(obj)
    _stub_lines(monkeypatch, [
        (_hline(20.0, 30.0, 58.0), False),  # 82 % of it is in the object
        (_hline(20.0, 45.0, 58.0), False),  # 62 % in it
        (_hline(3.0, 15.0, 45.0), False),   # wholly outside
        (_hline(36.0, 15.0, 45.0), False),  # wholly outside
    ])
    doc = clean.trace_clean(prepared, _only_lines(), rgb)
    polys = _polys(_layer(doc, "Main lines"))
    ys = sorted(round(float(np.median(p[:, 1])), 1) for p in polys)
    assert ys == [20.0]
    assert doc.meta["strokes"] == 1
    # the kept line ran 5 mm past the object's edge (x = 53 at this height); that part is cut off
    assert 52.0 < polys[0][:, 0].max() < 53.8
    assert polys[0][:, 0].min() == pytest.approx(30.0, abs=0.3)


def test_a_line_that_runs_off_the_subject_keeps_only_the_part_on_it(exact_subject, monkeypatch):
    prepared, rgb, obj = scene()
    exact_subject(obj)
    # along the object for 30 mm, then 8 mm out into the background (a fifth of its points)
    hook = np.vstack([_hline(20.0, 22.0, 52.0), _hline(20.0, 53.0, 61.0)[::4]])
    # leaves the object for half a millimetre near its edge (y = 34.5 there) and comes back: left alone
    dip = np.array([[30.0, 33.0], [36.0, 34.2], [36.3, 35.0], [36.6, 34.2], [42.0, 33.0]])
    _stub_lines(monkeypatch, [(hook, False), (dip, False)])
    doc = clean.trace_clean(prepared, _only_lines(straighten_mm=0.0, simplify_mm=0.02), rgb)
    polys = _polys(_layer(doc, "Main lines"))
    assert doc.meta["strokes"] == 2
    long_one = max(polys, key=lambda p: np.ptp(p[:, 0]))
    assert 52.0 < long_one[:, 0].max() < 53.8 and long_one[:, 0].min() == pytest.approx(22.0, abs=0.3)
    short_one = min(polys, key=lambda p: np.ptp(p[:, 0]))
    assert short_one[:, 0].min() == pytest.approx(30.0, abs=0.3) and short_one[:, 0].max() == pytest.approx(42.0, abs=0.3)


def test_cut_to_subject_handles_closed_and_wholly_outside_strokes():
    near = np.zeros((100, 200), dtype=bool)
    near[:, :100] = True                        # the subject is the left half, 10 x 10 mm at 10 px/mm
    inside = np.array([[1.0, 5.0], [9.0, 5.0]])
    assert clean._cut_to_subject(inside, False, near, 10.0, 2.0)[0][0] is inside   # untouched
    assert clean._cut_to_subject(np.array([[12.0, 5.0], [19.0, 5.0]]), False, near, 10.0, 2.0) == []
    ring = np.array([[5.0, 2.0], [15.0, 2.0], [15.0, 8.0], [5.0, 8.0]])  # a closed box half on, half off
    pieces = clean._cut_to_subject(ring, True, near, 10.0, 2.0)
    assert len(pieces) == 1 and pieces[0][1] is False
    piece = pieces[0][0]
    assert piece[:, 0].max() < 10.1 and piece[:, 0].min() == pytest.approx(5.0, abs=0.01)
    assert _length(piece, False) == pytest.approx(16.0, abs=0.6)   # 5 + 6 + 5 mm of the box is on the subject
    # a piece left shorter than the minimum is dropped
    assert clean._cut_to_subject(np.array([[9.0, 5.0], [19.0, 5.0]]), False, near, 10.0, 2.0) == []


def test_lines_shorter_than_the_minimum_are_dropped(exact_subject, monkeypatch):
    prepared, rgb, obj = scene()
    exact_subject(obj)
    _stub_lines(monkeypatch, [(_hline(20.0, 15.0, 22.0), False), (_hline(24.0, 15.0, 45.0), False)])
    doc = clean.trace_clean(prepared, _only_lines(), rgb)
    assert len(_layer(doc, "Main lines").subpaths) == 1
    doc = clean.trace_clean(prepared, _only_lines(min_length_mm=5.0), rgb)
    assert len(_layer(doc, "Main lines").subpaths) == 2


def test_a_pair_of_lines_half_a_millimetre_apart_is_one_unless_doubles_are_kept(exact_subject, monkeypatch):
    prepared, rgb, obj = scene()
    exact_subject(obj)
    _stub_lines(monkeypatch, [(_hline(20.0), False), (_hline(20.5), False), (_hline(26.0), False)])
    merged = clean.trace_clean(prepared, _only_lines(merge_doubles_mm=0.9), rgb)
    kept = clean.trace_clean(prepared, _only_lines(merge_doubles_mm=0.0), rgb)
    assert len(_layer(merged, "Main lines").subpaths) == 2 and merged.meta["strokes"] == 2
    assert len(_layer(kept, "Main lines").subpaths) == 3 and kept.meta["strokes"] == 3
    # the pair that stays is the longer one's neighbourhood: one line near y = 20, one at 26
    ys = sorted(float(np.median(p[:, 1])) for p in _polys(_layer(merged, "Main lines")))
    assert ys[0] == pytest.approx(20.0, abs=0.6) and ys[1] == pytest.approx(26.0, abs=0.1)


def test_both_sides_of_a_thin_line_drawn_as_one_stroke_become_the_line_down_its_middle(exact_subject, monkeypatch):
    prepared, rgb, obj = scene()
    exact_subject(obj)
    x_there, x_back = np.linspace(45.0, 15.0, 61), np.linspace(15.0, 40.0, 51)
    hairpin = np.vstack([np.column_stack([x_there, np.full_like(x_there, 20.2)]),
                         np.column_stack([x_back, np.full_like(x_back, 19.8)])])  # down one side, up the other
    sliver = np.array([(15.0, 26.0), (45.0, 26.0), (45.0, 26.5), (15.0, 26.5)])   # a closed 0.5 mm sliver
    _stub_lines(monkeypatch, [(hairpin, False), (sliver, True)])
    doc = clean.trace_clean(prepared, _only_lines(), rgb)
    polys = sorted(_polys(_layer(doc, "Main lines")), key=lambda p: float(p[:, 1].mean()))
    assert len(polys) == 2
    for p, y in zip(polys, (20.0, 26.25)):
        assert np.abs(p[:, 1] - y).max() < 0.15, f"not along y = {y}"  # the two sides are 0.4 mm apart
        assert p[:, 0].min() < 16.0 and p[:, 0].max() > 44.0  # the whole length of the line, not a stub of it
    # with doubles kept, nothing is merged
    kept = clean.trace_clean(prepared, _only_lines(merge_doubles_mm=0.0), rgb)
    assert len(_layer(kept, "Main lines").subpaths) == 2


def test_a_stroke_that_doubles_back_is_not_straightened_to_its_chord(exact_subject, monkeypatch):
    """Down a line and part of the way back: the chord between its two ends is
    short and every point is on it, but it is not a short straight line."""
    prepared, rgb, obj = scene()
    exact_subject(obj)
    out_ = np.column_stack([np.linspace(15.0, 45.0, 61), np.full(61, 20.0)])
    back = np.column_stack([np.linspace(45.0, 38.0, 15), np.full(15, 20.0)])
    _stub_lines(monkeypatch, [(np.vstack([out_, back]), False)])
    doc = clean.trace_clean(prepared, _only_lines(merge_doubles_mm=0.0), rgb)
    sub = _layer(doc, "Main lines").subpaths[0]
    assert not (len(sub.points) == 2 and not sub.curved and abs(sub.points[0][0] - sub.points[1][0]) < 25.0)


def test_lines_a_millimetre_and_a_half_apart_are_not_doubles(exact_subject, monkeypatch):
    prepared, rgb, obj = scene()
    exact_subject(obj)
    _stub_lines(monkeypatch, [(_hline(20.0), False), (_hline(21.5), False)])
    doc = clean.trace_clean(prepared, _only_lines(merge_doubles_mm=0.9), rgb)
    assert len(_layer(doc, "Main lines").subpaths) == 2


def test_a_line_retracing_the_outline_or_a_feature_is_not_drawn_twice(exact_subject, monkeypatch):
    prepared, rgb, obj = scene()
    exact_subject(obj)
    edge = _ellipse_edge(0.1)
    edge = edge[(edge[:, 1] > 20.0)]                       # the lower half of the object's edge...
    edge = edge[np.argsort(edge[:, 0])] + [0.0, -0.2]      # ...a little inside it
    window = _rect_edge(WINDOWS[0], 0.1)
    window = window[window[:, 1] == window[:, 1].max()] + [0.0, -0.1]  # one side of a window
    window = window[np.argsort(window[:, 0])]
    _stub_lines(monkeypatch, [(edge, False), (window, False), (_hline(26.0), False)])
    for merge in (0.9, 0.0):
        doc = clean.trace_clean(prepared, CleanSettings(merge_doubles_mm=merge, min_length_mm=5.0), rgb)
        ys = [float(np.median(p[:, 1])) for p in _polys(_layer(doc, "Main lines"))]
        assert ys == [pytest.approx(26.0, abs=0.1)], f"merge_doubles_mm {merge}: {ys}"
    # with the outline switched off nothing retraces it, so its stroke is a main line again
    doc = clean.trace_clean(prepared, CleanSettings(outline=False, features=False, min_length_mm=5.0), rgb)
    assert len(_layer(doc, "Main lines").subpaths) == 3


def test_a_nearly_straight_line_is_a_two_point_line_unless_straightening_is_off(exact_subject, monkeypatch):
    prepared, rgb, obj = scene()
    exact_subject(obj)
    x = np.linspace(15.0, 45.0, 151)
    bow = np.column_stack([x, 20.0 + 0.3 * np.sin(np.pi * (x - 15.0) / 30.0)])  # 0.3 mm off its chord
    _stub_lines(monkeypatch, [(bow, False)])
    on = _layer(clean.trace_clean(prepared, _only_lines(straighten_mm=0.45), rgb), "Main lines").subpaths
    assert len(on) == 1 and not on[0].curved and len(on[0].points) == 2
    assert on[0].points[0] == pytest.approx(bow[0]) and on[0].points[1] == pytest.approx(bow[-1])
    off = _layer(clean.trace_clean(prepared, _only_lines(straighten_mm=0.0), rgb), "Main lines").subpaths
    assert len(off) == 1 and off[0].curved and len(off[0].points) > 2
    flat = np.asarray(off[0].flatten(0.01))
    assert flat[:, 1].max() - 20.0 > 0.05  # it still bows
    assert _worst_gap(flat, bow) < 0.3     # and still follows the stroke it came from


def test_a_clearly_curved_line_stays_curved_even_with_straightening_on(exact_subject, monkeypatch):
    prepared, rgb, obj = scene()
    exact_subject(obj)
    x = np.linspace(15.0, 45.0, 151)
    arc = np.column_stack([x, 20.0 + 3.0 * np.sin(np.pi * (x - 15.0) / 30.0)])
    _stub_lines(monkeypatch, [(arc, False)])
    sub = _layer(clean.trace_clean(prepared, _only_lines(), rgb), "Main lines").subpaths[0]
    assert sub.curved
    assert _worst_gap(np.asarray(sub.flatten(0.01)), arc) < 0.3


def test_main_lines_are_ordered_to_keep_travel_low(exact_subject, monkeypatch):
    prepared, rgb, obj = scene()
    exact_subject(obj)
    ys = [12.0, 28.0, 14.0, 26.0, 16.0, 24.0, 18.0, 22.0]
    _stub_lines(monkeypatch, [(_hline(y, 15.0, 45.0), False) for y in ys])
    doc = clean.trace_clean(prepared, _only_lines(merge_doubles_mm=0.0), rgb)
    subs = _layer(doc, "Main lines").subpaths
    assert len(subs) == len(ys)

    def travel(seq):
        return sum(float(np.hypot(*(a.points[-1] - b.points[0]))) for a, b in zip(seq, seq[1:]))

    by_y = {round(float(s.points[:, 1].mean())): s for s in subs}
    zigzag = [by_y[round(y)] for y in ys]  # the strokes in the order they were handed in
    assert travel(subs) < 0.5 * travel(zigzag)


# ------------------------------------------- the line finder sees only the subject


def _match_strokes(a, b, tol_mm: float = 0.3) -> bool:
    """True when every stroke of ``a`` has a stroke in ``b`` whose two end
    points are within ``tol_mm`` (either way round), and the counts agree."""
    if len(a) != len(b):
        return False
    for p, _ in a:
        ok = any(
            max(np.hypot(*(p[0] - q[0])), np.hypot(*(p[-1] - q[-1]))) <= tol_mm
            or max(np.hypot(*(p[0] - q[-1])), np.hypot(*(p[-1] - q[0]))) <= tol_mm
            for q, _ in b
        )
        if not ok:
            return False
    return True


def test_the_line_finder_on_the_subjects_box_gives_the_same_strokes_as_on_the_whole_page(exact_subject):
    prepared, rgb, obj = scene()
    exact_subject(obj)  # also forces the classic edge finder
    box = clean._subject_box(obj, PPM)
    x0, y0, x1, y1 = box
    assert 0 <= x0 < x1 <= int(W_MM * PPM) and 0 <= y0 < y1 <= int(H_MM * PPM)
    for detail, min_len in ((0.5, 3.0), (0.3, 8.0)):
        whole, _ = clean._line_strokes(prepared, rgb, CleanSettings(), detail, min_len, None)
        boxed, _ = clean._line_strokes(prepared, rgb, CleanSettings(), detail, min_len, box)
        # strokes on the subject (the tracer keeps only those); the box's own edge cuts strokes outside it
        near = ndimage.binary_dilation(obj, structure=disk(3))
        whole = [s for s in whole if clean._inside(s[0], near, PPM) >= 0.7]
        boxed = [s for s in boxed if clean._inside(s[0], near, PPM) >= 0.7]
        # strokes on the subject (the tracer keeps only those); the box's own edge cuts strokes outside it
        near = ndimage.binary_dilation(obj, structure=disk(3))
        whole = [s for s in whole if clean._inside(s[0], near, PPM) >= 0.7]
        boxed = [s for s in boxed if clean._inside(s[0], near, PPM) >= 0.7]
        assert len(whole) >= 2
        assert _match_strokes(whole, boxed), f"detail {detail}: {len(whole)} strokes on the page, {len(boxed)} in the box"


def test_the_subjects_box_is_the_bounding_box_grown_by_three_millimetres_and_clipped():
    mask = np.zeros((400, 600), dtype=bool)
    mask[100:150, 200:260] = True
    assert clean._subject_box(mask, 10.0) == (170, 70, 290, 180)
    mask[:] = False
    mask[2:10, 3:9] = True
    assert clean._subject_box(mask, 10.0) == (0, 0, 39, 40)


def test_strokes_found_in_the_box_are_in_page_coordinates(exact_subject):
    """A small subject far from the page's origin: its lines are on it."""
    w_mm, h_mm = 120.0, 80.0
    w, h = int(w_mm * PPM), int(h_mm * PPM)
    yy, xx = (np.mgrid[0:h, 0:w] + 0.5) / PPM
    obj = ((xx - 90.0) / 14.0) ** 2 + ((yy - 60.0) / 9.0) ** 2 <= 1.0
    grey = np.where(obj, 0.8, 0.45)
    grey[(xx >= 78) & (xx < 102) & (yy >= 59.7) & (yy < 60.0)] = 0.4
    grey = np.clip(grey + np.random.default_rng(1).normal(0, 0.02, grey.shape), 0, 1).astype(np.float32)
    rgb = np.repeat((grey[..., None] * 255).astype(np.uint8), 3, axis=2)
    exact_subject(obj)
    doc = clean.trace_clean(Prepared(grey, w_mm, h_mm, PPM), CleanSettings(detail=0.5, min_length_mm=5.0), rgb)
    lines = _polys(_layer(doc, "Main lines"))
    assert lines, "no main line was found"
    for p in lines:
        assert p[:, 0].min() > 70.0 and p[:, 1].min() > 48.0, "a line was put near the page's origin"
    assert any(abs(float(p[:, 1].mean()) - 59.85) < 0.6 and np.ptp(p[:, 0]) > 18.0 for p in lines)
    assert doc.problems() == []


# ---------------------------------------------- which dark areas are features


def _feature_scene(w_mm=60.0, h_mm=40.0, base=0.8, bg=0.5, seed=5):
    """(grey, yy, xx, subject mask): a big light rectangle with a little noise."""
    w, h = int(w_mm * PPM), int(h_mm * PPM)
    yy, xx = (np.mgrid[0:h, 0:w] + 0.5) / PPM
    grey = np.full((h, w), bg)
    obj = (xx >= 4) & (xx < w_mm - 4) & (yy >= 4) & (yy < h_mm - 4)
    grey[obj] = base
    return grey, yy, xx, obj


def _finish(grey, w_mm=60.0, h_mm=40.0, seed=5, noise=0.01):
    grey = np.clip(grey + np.random.default_rng(seed).normal(0, noise, grey.shape), 0, 1).astype(np.float32)
    rgb = np.repeat((grey[..., None] * 255).astype(np.uint8), 3, axis=2)
    return Prepared(grey, w_mm, h_mm, PPM), rgb


def test_a_crisp_dark_window_is_a_feature_and_a_soft_smudge_of_the_same_size_is_not(exact_subject):
    grey, yy, xx, obj = _feature_scene()
    grey[(xx >= 12) & (xx < 20) & (yy >= 14) & (yy < 22)] = 0.05          # a window, sharp edges
    r2 = (xx - 42.0) ** 2 + (yy - 18.0) ** 2
    grey = np.minimum(grey, 0.80 - 0.75 * np.exp(-r2 / (2 * 2.5 ** 2)))   # a soft smudge, about as big
    prepared, rgb = _finish(grey)
    exact_subject(obj)
    doc = clean.trace_clean(prepared, CleanSettings(detail=0.0), rgb)
    polys = _polys(_layer(doc, "Features"))
    assert len(polys) == 1, [tuple(np.round(_centre(p), 1)) for p in polys]
    assert abs(_centre(polys[0])[0] - 16.0) < 0.5 and abs(_centre(polys[0])[1] - 18.0) < 0.5
    # the smudge really was dark enough to be a candidate: it was dropped for being soft, not for being light
    assert (prepared.grey[r2 < 4.0] < 0.36).all()


def test_at_most_forty_features_the_largest_first(exact_subject):
    grey, yy, xx, obj = _feature_scene(120.0, 70.0)
    n = 0
    for row in range(6):
        for col in range(10):
            size = 4.0 + 0.05 * n        # 60 squares, from 4.0 to 6.95 mm across (too big for a small closed shape)
            x0, y0 = 8.0 + col * 10.5, 8.0 + row * 10.0
            grey[(xx >= x0) & (xx < x0 + size) & (yy >= y0) & (yy < y0 + size)] = 0.05
            n += 1
    prepared, rgb = _finish(grey, 120.0, 70.0)
    exact_subject(obj)
    doc = clean.trace_clean(prepared, CleanSettings(detail=0.0), rgb)
    polys = _polys(_layer(doc, "Features"))
    assert len(polys) == 40 and doc.meta["features"] == 40
    widths = sorted(float(np.ptp(p[:, 0])) for p in polys)
    assert widths[0] > 4.0 + 0.05 * 19 - 0.3, f"a small one was drawn while a larger one was left out: {widths[0]:.2f} mm"


def test_a_dark_subject_does_not_make_the_whole_subject_one_feature(exact_subject):
    grey, yy, xx, obj = _feature_scene(base=0.30)       # the subject itself is below the darkness threshold
    for x0, x1 in ((12, 20), (34, 44)):
        grey[(xx >= x0) & (xx < x1) & (yy >= 14) & (yy < 21)] = 0.02
    prepared, rgb = _finish(grey, noise=0.005)
    exact_subject(obj)
    settings = CleanSettings(detail=0.0)
    assert float((prepared.grey[obj] < settings.feature_darkness).mean()) > 0.9
    doc = clean.trace_clean(prepared, settings, rgb)
    polys = _polys(_layer(doc, "Features"))
    assert len(polys) == 2, [tuple(np.round(_centre(p), 1)) for p in polys]
    assert {round(float(_centre(p)[0]) / 10) for p in polys} == {2, 4}


@pytest.mark.parametrize("n,noise", [(2, 0.0), (5, 0.0), (5, 0.02), (8, 0.02)])
def test_dark_windows_on_a_dark_subject_are_features_however_much_of_it_they_cover(exact_subject, n, noise):
    """Black windows (6 mm square) on a dark subject (grey 0.26, contrast 0.24)
    that is 40 x 30 mm: they cover 6 % up to 24 % of it and all must be drawn."""
    grey, yy, xx, obj = _feature_scene(48.0, 38.0, base=0.26)
    for k in range(n):
        x0, y0 = 7.0 + (k % 3) * 12.0, 8.0 + (k // 3) * 9.0
        grey[(xx >= x0) & (xx < x0 + 6.0) & (yy >= y0) & (yy < y0 + 6.0)] = 0.02
    prepared, rgb = _finish(grey, 48.0, 38.0, noise=noise)
    exact_subject(obj)
    doc = clean.trace_clean(prepared, CleanSettings(detail=0.0), rgb)
    assert len(_polys(_layer(doc, "Features"))) == n


def test_a_subject_too_small_to_draw_falls_back_to_the_whole_page_with_a_note(exact_subject):
    prepared, rgb, obj = scene()
    speck = np.zeros_like(obj)
    speck[100:140, 100:140] = True  # 4 x 4 mm = 16 mm2: under the 20 mm2 an outline needs
    exact_subject(speck)
    doc = clean.trace_clean(prepared, CleanSettings(), rgb)
    assert doc.meta["subject"] == "whole page"
    assert doc.meta["subject_note"] == "The main subject found was too small to draw, so the whole picture was traced."
    assert "Outline" not in [l.name for l in doc.layers]
    assert doc.non_empty_layers() and len(_layer(doc, "Features").subpaths) == 3  # windows and the buoy


def test_when_nothing_would_be_drawn_the_line_finder_is_asked_for_fainter_lines(monkeypatch):
    """A faint picture: at the usual detail the line finder finds nothing, so
    the result would be blank; it is asked again for more."""
    grey = np.full((200, 300), 0.7, dtype=np.float32)
    rgb = np.full((200, 300, 3), 178, dtype=np.uint8)
    asked = []

    def faint(prepared, settings, color=(0, 0, 0), shadow_color=(0, 0, 255), rgb=None, **kw):
        asked.append(settings.detail)
        subs = [Subpath(_hline(10.0, 5.0, 25.0), closed=False)] if settings.detail >= 0.6 else []
        return Document(prepared.width_mm, prepared.height_mm, [Layer("Lines", color, "line", subs)],
                        meta={"mode": "lines", "strokes": len(subs), "engine": "classic"})

    monkeypatch.setattr(clean, "trace_line_drawing", faint)
    doc = clean.trace_clean(Prepared(grey, 30.0, 20.0, 10.0), CleanSettings(subject_only=False), rgb)
    assert doc.meta["strokes"] == 1 and doc.non_empty_layers()
    assert asked[-1] >= 0.6 and asked[0] < 0.6


# ------------------------------------------------- whole page and fallbacks


def test_subject_only_off_traces_the_whole_page(exact_subject):
    doc = _run(True, CleanSettings(subject_only=False), install=exact_subject)
    assert [l.name for l in doc.layers] == ["Main lines", "Features"]  # no Outline layer
    assert doc.meta["subject"] == "whole page" and isinstance(doc.meta["subject_note"], str)
    assert "switched off" in doc.meta["subject_note"]
    polys = _polys(_layer(doc, "Features"))
    assert len(polys) == 3  # the buoy outside the object is now traced as well
    assert any(_centre(p)[0] < 10.0 and _centre(p)[1] < 10.0 for p in polys)


def test_a_missing_model_traces_the_whole_page_and_says_why(monkeypatch, exact_subject):
    prepared, rgb, obj = scene()
    exact_subject(None)
    monkeypatch.setattr(subject, "unavailable_reason", lambda: "The subject finder's model file (u2netp.onnx) was not found.")

    def never(rgb, threshold=0.5):
        raise AssertionError("the subject finder must not be run when it is unavailable")

    monkeypatch.setattr(subject, "subject_mask", never)
    doc = clean.trace_clean(prepared, CleanSettings(), rgb)
    assert doc.meta["subject"] == "whole page" and "u2netp.onnx" in doc.meta["subject_note"]
    assert "Outline" not in [l.name for l in doc.layers]
    assert len(_layer(doc, "Features").subpaths) == 3


def test_a_missing_model_with_the_real_files_absent(tmp_path, monkeypatch):
    monkeypatch.setenv(neural.MODELS_ENV, str(tmp_path))
    # the package's own models folder is searched too; make sure it holds nothing
    if subject.model_path() is not None or neural.model_path() is not None:
        pytest.skip("a model file is installed in the package's own models folder")
    prepared, rgb, _ = scene()
    doc = clean.trace_clean(prepared, CleanSettings(), rgb)
    assert doc.meta["subject"] == "whole page" and subject.MODEL_FILE in doc.meta["subject_note"]
    assert doc.meta["engine"] == "classic" and "engine_note" in doc.meta
    assert doc.problems() == []
    assert len(_layer(doc, "Features").subpaths) >= 3


def test_an_empty_subject_falls_back_to_the_whole_page_with_a_note(exact_subject):
    prepared, rgb, obj = scene()
    exact_subject(np.zeros_like(obj))
    doc = clean.trace_clean(prepared, CleanSettings(), rgb)
    assert doc.meta["subject"] == "whole page" and "no main subject" in doc.meta["subject_note"]
    assert "Outline" not in [l.name for l in doc.layers]


def test_a_colour_picture_that_does_not_match_is_not_a_crash(exact_subject):
    prepared, rgb, obj = scene()
    exact_subject(obj)
    doc = clean.trace_clean(prepared, CleanSettings(), rgb[:100, :100])
    assert doc.meta["subject"] == "whole page" and "does not match" in doc.meta["subject_note"]


# ----------------------------------------------- layers, colours, the page


def test_layers_have_distinct_colours_in_the_given_order_and_the_document_is_sound(exact_subject):
    colors = [(1, 2, 3), (4, 5, 6), (7, 8, 9)]
    prepared, rgb, obj = scene()
    exact_subject(obj)
    doc = clean.trace_clean(prepared, CleanSettings(detail=0.5), rgb, colors)
    assert [l.name for l in doc.layers] == ["Main lines", "Features", "Outline"]
    assert [l.color for l in doc.layers] == colors
    assert doc.problems() == []
    assert doc.meta["mode"] == "clean" and doc.meta["subject"] == "found" and "subject_note" not in doc.meta
    assert doc.meta["strokes"] == len(doc.layers[0].subpaths) and doc.meta["features"] == len(doc.layers[1].subpaths)
    assert (doc.width_mm, doc.height_mm) == (W_MM, H_MM)
    with pytest.raises(ValueError):
        clean.trace_clean(prepared, CleanSettings(), rgb, colors[:2])


@pytest.mark.parametrize("cx", [30.0, 3.0])
def test_nothing_is_drawn_outside_the_page(exact_subject, cx):
    """With the object half off the left edge, the outline and everything else
    still stays on the page (control points included)."""
    doc = _run(True, CleanSettings(detail=0.5), cx=cx, install=exact_subject)
    assert doc.problems() == []
    assert doc.non_empty_layers()
    x0, y0, x1, y1 = doc.bbox()
    assert x0 >= 0.0 and y0 >= 0.0 and x1 <= W_MM and y1 <= H_MM


def test_options_that_are_off_leave_their_layers_out(exact_subject):
    doc = _run(True, CleanSettings(detail=0.0, features=False, outline=False), install=exact_subject)
    assert doc.layers == [] and doc.meta["strokes"] == 0 and doc.meta["features"] == 0
    only_outline = _run(True, CleanSettings(detail=0.0, features=False), install=exact_subject)
    assert [l.name for l in only_outline.layers] == ["Outline"]
    no_outline = _run(True, CleanSettings(detail=0.0, outline=False), install=exact_subject)
    assert [l.name for l in no_outline.layers] == ["Features"]


def test_a_flat_picture_gives_empty_layers_not_an_error(exact_subject):
    grey = np.full((200, 300), 0.7, dtype=np.float32)
    rgb = np.full((200, 300, 3), 178, dtype=np.uint8)
    mask = np.zeros((200, 300), dtype=bool)
    mask[50:150, 80:220] = True
    exact_subject(mask)
    doc = clean.trace_clean(Prepared(grey, 30.0, 20.0, 10.0), CleanSettings(), rgb)
    assert doc.problems() == [] and doc.meta["features"] == 0 and doc.meta["strokes"] == 0
    assert len(_layer(doc, "Outline").subpaths) == 1


# ------------------------------------------------------------ the real nets


@needs_models
def test_the_real_networks_on_the_synthetic_scene():
    prepared, rgb, obj = scene()
    doc = clean.trace_clean(prepared, CleanSettings(detail=0.5), rgb)
    assert doc.meta["subject"] == "found" and doc.meta["engine"] == "neural"
    assert doc.problems() == []
    outline = _layer(doc, "Outline")
    assert len(outline.subpaths) >= 1
    # the network's mask is only 320 px across, so allow for that coarseness
    gap = _worst_gap(_polys(outline)[0], _ellipse_edge(), closed=True)
    assert gap < 1.5, f"{gap:.2f} mm"
    feats = _polys(_layer(doc, "Features"))
    assert len(feats) == 2
    assert not any(_centre(p)[0] < 10 and _centre(p)[1] < 10 for p in feats)  # not the buoy


# --------------------------------------------------------- a real photograph


@pytest.fixture(scope="module")
def astronaut_trace():
    if not HAVE_MODELS:
        pytest.skip(f"the model files are not in {MODEL_DIR}")
    from skimage import data

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(neural.MODELS_ENV, str(MODEL_DIR))
        subject._reset()
        img = Image.fromarray(data.astronaut())
        ps = PrepSettings(width_mm=50.0)
        prepared = prepare(img, ps, 10.0)
        rgb = prepare_rgb(img, ps, 10.0)
        doc = clean.trace_clean(prepared, CleanSettings(), rgb)
        plain = trace_line_drawing(prepared, LineSettings(two_layers=False), rgb=rgb)
        yield doc, plain, prepared
        subject._reset()


def test_astronaut_outline_features_and_economy(astronaut_trace):
    doc, plain, prepared = astronaut_trace
    assert doc.meta["subject"] == "found" and doc.meta["engine"] == "neural"
    assert doc.problems() == []
    outline = _layer(doc, "Outline")
    assert len(outline.subpaths) >= 1
    area = fill_coverage(Layer("o", (0, 0, 0), "fill", outline.subpaths), doc.width_mm, doc.height_mm, PPM, 2)
    share = float(area.sum()) / (PPM * PPM * doc.width_mm * doc.height_mm)
    assert 0.20 < share < 0.95, f"the outline encloses {share:.0%} of the page"
    assert len(_layer(doc, "Features").subpaths) >= 1
    drawn = sum(len(l.subpaths) for l in doc.layers)
    assert drawn < len(plain.layers[0].subpaths), f"{drawn} strokes against {len(plain.layers[0].subpaths)}"
    assert doc.node_count < plain.node_count
