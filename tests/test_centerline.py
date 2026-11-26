"""Tests for universalconvert.centerline on strokes whose true centre-line is
known (drawn with Pillow) and on a real silhouette (skimage horse)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scipy import ndimage

from universalconvert.centerline import trace_centerlines
from universalconvert.model import Subpath

# Output pixel (row, col) maps to mm ((col + 0.5) / ppm, (row + 0.5) / ppm); at
# ppm = 1 a Pillow coordinate c is therefore the output coordinate c + 0.5.
H = 0.5
SIZE = 200
WIDTHS = [3, 7, 15]


def canvas(draw_fn) -> np.ndarray:
    im = Image.new("L", (SIZE, SIZE), 0)
    draw_fn(ImageDraw.Draw(im))
    return np.asarray(im) > 127


def densify(sub: Subpath, step: float = 0.25) -> np.ndarray:
    pts = sub.points
    if sub.closed:
        pts = np.vstack([pts, pts[:1]])
    out = [pts[:1]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(math.ceil(np.hypot(*(b - a)) / step)))
        t = (np.arange(1, n + 1) / n)[:, None]
        out.append(a + (b - a) * t)
    return np.vstack(out)


def dist_to_segment(p: np.ndarray, a, b) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.hypot(*(p - proj).T)


def dist_to_segments(p, segments) -> np.ndarray:
    return np.min([dist_to_segment(p, a, b) for a, b in segments], axis=0)


def deviation(paths, truth_fn) -> tuple[float, float]:
    d = np.concatenate([truth_fn(densify(s)) for s in paths])
    return float(d.mean()), float(d.max())


def line_truth(*segments):
    segs = [((a[0] + H, a[1] + H), (b[0] + H, b[1] + H)) for a, b in segments]
    return lambda p: dist_to_segments(p, segs)


def endpoint_degrees(paths) -> dict[tuple[float, float], int]:
    deg: dict[tuple[float, float], int] = {}
    for s in paths:
        if s.closed:
            continue
        for p in (s.points[0], s.points[-1]):
            key = (float(p[0]), float(p[1]))
            deg[key] = deg.get(key, 0) + 1
    return deg


# ------------------------------------------------------------------- strokes


@pytest.mark.parametrize("w", WIDTHS)
@pytest.mark.parametrize(
    "a,b", [((20, 100), (180, 100)), ((20, 20), (180, 160)), ((100, 15), (100, 185))]
)
def test_straight_line_follows_the_true_centre_line(w, a, b):
    mask = canvas(lambda d: d.line([a, b], fill=255, width=w))
    paths = trace_centerlines(mask, 1.0, min_length_mm=max(10.0, 2.0 * w), simplify_mm=0.3)
    assert len(paths) == 1 and not paths[0].closed
    mean, worst = deviation(paths, line_truth((a, b)))
    # mean error under a pixel; the worst point (a skeleton hook within
    # about half a width of a square stroke end) still lies inside the stroke
    assert mean < 1.0 and worst < max(1.5, 0.5 * w)
    # it spans the stroke (the skeleton stops about half a width from the ends)
    assert paths[0].length() > math.hypot(b[0] - a[0], b[1] - a[1]) - 2 * w
    if a[0] == b[0] or a[1] == b[1]:
        # an axis-aligned line is simplified to very few points
        assert len(paths[0].points) <= 4


@pytest.mark.parametrize("w", WIDTHS)
def test_closed_circle_is_one_closed_subpath(w):
    cx = cy = 100.0
    R = 60.0
    mask = canvas(lambda d: d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=255, width=w))
    paths = trace_centerlines(mask, 1.0, min_length_mm=max(10.0, 2.0 * w), simplify_mm=0.3)
    assert len(paths) == 1 and paths[0].closed
    # Pillow draws the outline inward from the bbox: centre radius R - w/2
    # (+0.5 for the pixel-edge convention of the outer boundary).
    r_true = R + 0.5 - w / 2.0

    def truth(p):
        return np.abs(np.hypot(p[:, 0] - (cx + H), p[:, 1] - (cy + H)) - r_true)

    mean, worst = deviation(paths, truth)
    assert mean < 1.0 and worst < max(1.6, 0.5 * w)
    # the pixel staircase is longer than the true circle until simplified harder
    smooth = trace_centerlines(mask, 1.0, min_length_mm=max(10.0, 2.0 * w), simplify_mm=1.0)
    assert len(smooth) == 1
    assert smooth[0].length() == pytest.approx(2 * math.pi * r_true, rel=0.02)


@pytest.mark.parametrize("w", WIDTHS)
def test_arc_follows_the_true_centre_line(w):
    cx = cy = 100.0
    R = 70.0
    mask = canvas(
        lambda d: d.arc([cx - R, cy - R, cx + R, cy + R], 200, 340, fill=255, width=w)
    )
    paths = trace_centerlines(mask, 1.0, min_length_mm=max(10.0, 2.0 * w), simplify_mm=0.3)
    assert len(paths) == 1 and not paths[0].closed
    r_true = R + 0.5 - w / 2.0

    def truth(p):
        return np.abs(np.hypot(p[:, 0] - (cx + H), p[:, 1] - (cy + H)) - r_true)

    mean, worst = deviation(paths, truth)
    assert mean < 1.0 and worst < max(1.6, 0.5 * w)
    assert paths[0].length() == pytest.approx(r_true * math.radians(140), rel=0.08)


@pytest.mark.parametrize("w", WIDTHS)
def test_x_crossing_gives_four_branches_sharing_one_junction(w):
    d1, d2 = ((30, 30), (170, 170)), ((30, 170), (170, 30))

    def f(d):
        d.line(list(d1), fill=255, width=w)
        d.line(list(d2), fill=255, width=w)

    paths = trace_centerlines(canvas(f), 1.0, min_length_mm=max(10.0, 2.0 * w), simplify_mm=0.3)
    assert len(paths) == 4 and not any(s.closed for s in paths)
    deg = endpoint_degrees(paths)
    junctions = [k for k, v in deg.items() if v > 1]
    assert len(junctions) == 1 and deg[junctions[0]] == 4  # exactly shared
    assert abs(junctions[0][0] - (100 + H)) < 1.0 and abs(junctions[0][1] - (100 + H)) < 1.0
    assert sum(1 for v in deg.values() if v == 1) == 4  # four free ends, no spurs
    mean, worst = deviation(paths, line_truth(d1, d2))
    assert mean < 1.0 and worst < 1.5
    for s in paths:
        assert s.length() > 0.6 * 70 * math.sqrt(2)  # each arm reaches out


@pytest.mark.parametrize("w", WIDTHS)
def test_t_junction_gives_three_branches_sharing_one_junction(w):
    bar, stem = ((30, 40), (170, 40)), ((100, 40), (100, 170))

    def f(d):
        d.line(list(bar), fill=255, width=w)
        d.line(list(stem), fill=255, width=w)

    paths = trace_centerlines(canvas(f), 1.0, min_length_mm=max(10.0, 2.0 * w), simplify_mm=0.3)
    assert len(paths) == 3
    deg = endpoint_degrees(paths)
    junctions = [k for k, v in deg.items() if v > 1]
    assert len(junctions) == 1 and deg[junctions[0]] == 3
    assert abs(junctions[0][0] - (100 + H)) < 1.0 and abs(junctions[0][1] - (40 + H)) < 1.0
    assert sum(1 for v in deg.values() if v == 1) == 3
    mean, worst = deviation(paths, line_truth(bar, stem))
    assert mean < 1.0 and worst < 1.5


def test_wide_strokes_do_not_grow_spurs_at_corners():
    # An L with a square corner and an open 'U': skeletons of thick strokes
    # sprout stubs at corners unless pruned.
    def f(d):
        d.line([(30, 30), (30, 170), (170, 170)], fill=255, width=15, joint="curve")
        d.line([(60, 30), (60, 100)], fill=255, width=15)

    paths = trace_centerlines(canvas(f), 1.0, min_length_mm=12.0, simplify_mm=0.3)
    deg = endpoint_degrees(paths)
    # the L is one path with two free ends; the bar is another stroke
    assert sum(1 for v in deg.values() if v == 1) == 4
    assert not any(v > 2 for v in deg.values())
    assert all(s.length() > 12.0 for s in paths)


# -------------------------------------------------------------- units, limits


def test_coordinates_are_millimetres_from_pixel_centres():
    mask = np.zeros((40, 100), dtype=bool)
    mask[20, 10:91] = True  # a one-pixel-wide horizontal line
    for ppm in (1.0, 4.0, 10.0):
        paths = trace_centerlines(mask, ppm, min_length_mm=1.0 / ppm, simplify_mm=0.0)
        assert len(paths) == 1
        p = paths[0].points
        assert np.allclose(p[:, 1], 20.5 / ppm)
        assert p[:, 0].min() == pytest.approx(10.5 / ppm)
        assert p[:, 0].max() == pytest.approx(90.5 / ppm)


def test_empty_and_degenerate_masks():
    assert trace_centerlines(np.zeros((30, 30), dtype=bool), 5.0) == []
    assert trace_centerlines(np.zeros((0, 0), dtype=bool), 5.0) == []
    with pytest.raises(ValueError):
        trace_centerlines(np.zeros((3, 3, 3), dtype=bool), 5.0)
    with pytest.raises(ValueError):
        trace_centerlines(np.ones((5, 5), dtype=bool), 0.0)
    # a single pixel is not a stroke
    dot = np.zeros((20, 20), dtype=bool)
    dot[10, 10] = True
    assert trace_centerlines(dot, 1.0, min_length_mm=1.0) == []


def test_min_length_drops_short_isolated_strokes_and_keeps_long_ones():
    mask = np.zeros((60, 200), dtype=bool)
    mask[10, 10:15] = True  # 4 px long
    mask[30, 20:120] = True  # 99 px long
    out = trace_centerlines(mask, 10.0, min_length_mm=1.0, simplify_mm=0.0)
    assert len(out) == 1  # 4 px = 0.4 mm dropped, 9.9 mm kept
    assert out[0].length() == pytest.approx(9.9)
    both = trace_centerlines(mask, 10.0, min_length_mm=0.3, simplify_mm=0.0)
    assert len(both) == 2


def test_blob_and_touching_pixels_do_not_crash_and_stay_inside():
    rng = np.random.default_rng(3)
    mask = ndimage.binary_opening(rng.random((120, 120)) > 0.35, iterations=1)
    paths = trace_centerlines(mask, 2.0, min_length_mm=2.0)
    near = ndimage.binary_dilation(mask, iterations=1)
    for s in paths:
        rc = np.floor(s.points * 2.0).astype(int)
        # sample vertices only; every vertex is a skeleton pixel centre
        assert near[np.clip(rc[:, 1], 0, 119), np.clip(rc[:, 0], 0, 119)].all()


# ----------------------------------------------------------------- photograph


def _components(paths) -> int:
    parent: dict[tuple[float, float], tuple[float, float]] = {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for s in paths:
        pts = [tuple(map(float, p)) for p in (s.points[0], s.points[-1])]
        for p in pts:
            parent.setdefault(p, p)
        parent[find(pts[0])] = find(pts[1])
    return len({find(p) for p in parent})


def test_horse_silhouette_gives_one_connected_pruned_skeleton():
    from skimage import data

    horse = ~data.horse()  # skimage stores the horse as False on a True page
    assert 0.25 < horse.mean() < 0.40
    ppm = 10.0
    min_mm = 2.0
    paths = trace_centerlines(horse, ppm, min_length_mm=min_mm, simplify_mm=0.1)
    assert len(paths) > 8

    # connected: the silhouette is one blob, so its skeleton must be one piece
    assert _components(paths) == 1

    # centre-line lies inside the silhouette, and far from its outline
    inside = ndimage.distance_transform_edt(horse)
    pts = np.vstack([densify(s, 0.2) for s in paths])
    cols = np.clip(np.floor(pts[:, 0] * ppm).astype(int), 0, horse.shape[1] - 1)
    rows = np.clip(np.floor(pts[:, 1] * ppm).astype(int), 0, horse.shape[0] - 1)
    assert horse[rows, cols].mean() > 0.995
    assert (inside[rows, cols] >= 0.8).mean() > 0.98

    # medial axis: each point is about as far from the outline as the local
    # half-thickness, so it is near a ridge of the distance transform
    ridge = ndimage.maximum_filter(inside, size=7)
    assert (inside[rows, cols] >= 0.6 * ridge[rows, cols]).mean() > 0.9

    # no spurs: every branch with a free end is at least the minimum length
    deg = endpoint_degrees(paths)
    for s in paths:
        if s.closed:
            continue
        ends = [deg[(float(p[0]), float(p[1]))] for p in (s.points[0], s.points[-1])]
        if min(ends) == 1:
            assert s.length() >= 0.7 * min_mm  # chain length shrinks when simplified

    # sensible: total length is of the order of the silhouette's skeleton
    area_px = horse.sum()
    total_px = sum(s.length() for s in paths) * ppm
    assert 0.02 * area_px ** 0.5 * 50 < total_px < area_px / 3.0
    # simplification really simplified
    assert sum(len(s.points) for s in paths) < 0.5 * total_px
