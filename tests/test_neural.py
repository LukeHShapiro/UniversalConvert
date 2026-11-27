"""Tests for the neural edge finder, against analytic pictures and real photographs.

They need the DexiNed model file; without it they are skipped (with the
reason), not failed. The tests that do not need it (the unavailable path)
always run.
"""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from universalconvert import neural

MODEL_DIR = Path(r"L:\_scratch\greylayers\models\dexined")
HAVE_MODEL = (MODEL_DIR / neural.MODEL_FILE).is_file()
needs_model = pytest.mark.skipif(
    not HAVE_MODEL, reason=f"the DexiNed model file is not at {MODEL_DIR / neural.MODEL_FILE}"
)


@pytest.fixture(scope="module")
def net():
    """The model folder named by the environment, a fresh session, and the
    session dropped again afterwards."""
    if not HAVE_MODEL:
        pytest.skip(f"the DexiNed model file is not at {MODEL_DIR / neural.MODEL_FILE}")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(neural.MODELS_ENV, str(MODEL_DIR))
        if not neural.available():
            pytest.skip(f"neural edge finder unavailable: {neural.unavailable_reason()}")
        neural._reset()
        yield neural
        neural._reset()


def _astronaut(w: int, h: int) -> np.ndarray:
    from skimage import data

    return np.asarray(Image.fromarray(data.astronaut()).resize((w, h), Image.LANCZOS))


def _disc_picture(w=640, h=480, r=100):
    img = Image.new("RGB", (w, h), (255, 255, 255))
    cx, cy = w / 2, h / 2
    ImageDraw.Draw(img).ellipse([cx - r, cy - r, cx + r, cy + r], fill=(0, 0, 0))
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy)
    return np.asarray(img), dist, r


# ---------------------------------------------------------------- no model


def test_unavailable_when_the_folder_is_empty(tmp_path, monkeypatch):
    monkeypatch.setenv(neural.MODELS_ENV, str(tmp_path))
    assert neural.model_path() is None
    assert neural.available() is False
    reason = neural.unavailable_reason()
    assert isinstance(reason, str) and neural.MODEL_FILE in reason and reason.endswith(".")
    neural._reset()  # a session loaded by an earlier test would still be the real device
    assert neural.device() == "processor"
    with pytest.raises(RuntimeError) as err:
        neural.edge_strength(np.zeros((40, 50, 3), dtype=np.uint8))
    assert neural.MODEL_FILE in str(err.value)


def test_model_path_finds_the_file_named_by_the_environment(tmp_path, monkeypatch):
    (tmp_path / neural.MODEL_FILE).write_bytes(b"not a real model")
    monkeypatch.setenv(neural.MODELS_ENV, str(tmp_path))
    assert neural.model_path() == tmp_path / neural.MODEL_FILE


def test_importing_does_not_import_onnxruntime():
    code = "import sys, universalconvert.neural, universalconvert.linedraw; sys.exit(1 if 'onnxruntime' in sys.modules else 0)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@needs_model
def test_bad_input_is_refused(net):
    with pytest.raises(ValueError):
        net.edge_strength(np.zeros((40, 50), dtype=np.uint8))
    with pytest.raises(ValueError):
        net.edge_strength(np.zeros((40, 50, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        net.edge_strength(np.zeros((40, 50, 3), dtype=np.uint8), quality="slow")


# ------------------------------------------------------------ with the model


@needs_model
def test_available_and_device(net):
    assert net.available() and net.unavailable_reason() is None
    assert net.device() in ("graphics card", "processor")


@needs_model
def test_shape_range_and_determinism_for_a_picture_smaller_than_a_tile(net):
    rgb = _astronaut(400, 300)
    net._clear_cache()
    a = net.edge_strength(rgb, "fast")
    assert a.shape == (300, 400) and a.dtype == np.float32
    assert a.min() >= 0.0 and a.max() <= 1.0
    assert a.max() > 0.5, "a photograph must have some clear lines"
    assert not a.flags.writeable
    net._clear_cache()
    b = net.edge_strength(rgb, "fast")
    assert b is not a
    np.testing.assert_allclose(a, b, atol=1e-6)
    # odd sizes and tiny pictures work too
    assert net.edge_strength(_astronaut(33, 17), "fast").shape == (17, 33)
    assert net.edge_strength(np.full((1, 1, 3), 128, dtype=np.uint8), "fast").shape == (1, 1)


@needs_model
def test_one_tile_picture_equals_a_direct_run(net):
    rgb = _astronaut(640, 480)
    direct = net._run_tile(rgb)
    assert direct.shape == (480, 640)
    tiled = net.edge_strength(rgb, "fast")
    np.testing.assert_allclose(tiled, direct, atol=1e-6)


def _join_roughness(m: np.ndarray, col_joins, row_joins) -> float:
    """How much rougher the picture is across tile joins than right beside
    them: for each join, the mean absolute difference between the two
    neighbouring columns (rows) divided by the same quantity over the four
    columns (rows) either side, averaged over all joins. About 1 when there
    is no seam; a hard cut between tiles gives 2 to 5."""
    ratios = []
    for axis, joins in ((1, col_joins), (0, row_joins)):
        d = np.abs(np.diff(m, axis=axis))
        d = d if axis == 1 else d.T
        for c in joins:
            near = [c + k for k in range(-4, 5) if k != 0 and 0 <= c + k < d.shape[1]]
            ratios.append(float(d[:, c].mean() / d[:, near].mean()))
    return float(np.mean(ratios))


@needs_model
def test_no_seam_at_tile_joins(net, monkeypatch):
    w, h = 1500, 1100
    rgb = _astronaut(w, h)
    m = net.edge_strength(rgb, "fast")
    th, tw = net._tile_hw
    xs, ys = net._starts(w, tw), net._starts(h, th)
    assert len(xs) >= 3 and len(ys) >= 3, "the picture must need several tiles each way"
    # Columns c where the step c -> c+1 crosses the edge of a tile.
    col_joins = sorted({x - 1 for x in xs[1:]} | {x + tw - 1 for x in xs[:-1]})
    row_joins = sorted({y - 1 for y in ys[1:]} | {y + th - 1 for y in ys[:-1]})
    blended = _join_roughness(m, col_joins, row_joins)
    # Typical value over ordinary columns is 1.0 with a spread of 0.3 per
    # column; the mean of the 16 joins stays well under 1.6.
    assert blended < 1.6, blended

    # The statistic must be able to see a seam: the same picture with the
    # blending ramp removed (hard overlap) is far rougher at the joins.
    monkeypatch.setattr(neural, "_ramp", lambda size, overlap=128: np.ones(size, dtype=np.float32))
    net._clear_cache()
    try:
        hard = net.edge_strength(rgb, "fast")
    finally:
        monkeypatch.undo()
        net._clear_cache()
    assert _join_roughness(hard, col_joins, row_joins) > 1.6 * blended


@needs_model
def test_graphics_card_and_processor_agree(net):
    rgb = _astronaut(640, 480)
    net._reset()
    if net.device() != "graphics card":
        pytest.skip("no graphics card session on this machine")
    gpu = net.edge_strength(rgb, "fast")
    net._reset(force_cpu=True)
    try:
        assert net.device() == "processor"
        cpu = net.edge_strength(rgb, "fast")
    finally:
        net._reset()
    assert np.abs(gpu - cpu).max() < 0.02
    assert gpu is not cpu


@needs_model
def test_best_differs_from_fast_but_both_mark_a_disc_outline(net):
    rgb, dist, r = _disc_picture()
    fast = net.edge_strength(rgb, "fast")
    best = net.edge_strength(rgb, "best")
    assert fast.shape == best.shape == rgb.shape[:2]
    assert np.abs(fast - best).mean() > 1e-3, "best must be a different (multi-scale) answer"
    h, w = dist.shape
    yy, xx = np.mgrid[0:h, 0:w]
    sector = ((np.arctan2(yy + 0.5 - h / 2, xx + 0.5 - w / 2) + np.pi) / (2 * np.pi) * 36).astype(int).clip(0, 35)
    band = np.abs(dist - r) <= 4
    inside = dist < r - 15
    outside = dist > r + 15
    for name, m in (("fast", fast), ("best", best)):
        # the outline is marked strongly in every one of 36 directions round the disc
        peaks = [float(m[band & (sector == s)].max()) for s in range(36)]
        assert min(peaks) > 0.7, (name, min(peaks))
        # and the flat interior and the flat paper are not marked
        assert m[inside].mean() < 0.05 and m[inside].max() < 0.1, (name, m[inside].mean(), m[inside].max())
        assert m[outside].mean() < 0.05, (name, m[outside].mean())


@needs_model
def test_a_flat_picture_has_no_lines(net):
    m = net.edge_strength(np.full((300, 400, 3), 200, dtype=np.uint8), "fast")
    assert m.max() < 0.3


@needs_model
def test_cache_returns_the_same_array_and_keeps_four(net):
    net._clear_cache()
    pics = [np.full((40, 50, 3), 30 * i + 20, dtype=np.uint8) for i in range(7)]
    for p in pics:
        p[5:20, 5:20] = 255 - p[5:20, 5:20]
    first = net.edge_strength(pics[0], "fast")
    assert net.edge_strength(pics[0], "fast") is first
    assert net.edge_strength(pics[0].copy(), "fast") is first, "keyed by pixels, not identity"
    other_quality = net.edge_strength(pics[0], "best")
    assert other_quality is not first
    assert net.edge_strength(pics[0], "best") is other_quality
    # three more pictures: first and other_quality stay (4 slots), a fifth distinct entry evicts the oldest
    for p in pics[1:3]:
        net.edge_strength(p, "fast")
    assert net.edge_strength(pics[0], "fast") is first
    for p in pics[3:]:
        net.edge_strength(p, "fast")
    assert net.edge_strength(pics[0], "fast") is not first, "evicted after four newer results"
    assert len(neural._cache) <= 4


@needs_model
def test_two_threads_get_the_same_answers_as_one(net):
    pics = [_astronaut(300 + 40 * i, 260) for i in range(4)]
    net._clear_cache()
    serial = [net.edge_strength(p, "fast").copy() for p in pics]
    net._clear_cache()
    results: dict[int, np.ndarray] = {}
    errors: list[BaseException] = []

    def work(i):
        try:
            results[i] = net.edge_strength(pics[i], "fast")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    for i in range(4):
        np.testing.assert_allclose(results[i], serial[i], atol=1e-6)


# ------------------------------------------------- falling back to the processor


def _needs_dml():
    ort = pytest.importorskip("onnxruntime")
    if "DmlExecutionProvider" not in ort.get_available_providers():
        pytest.skip("no DirectML provider on this machine")
    return ort


@needs_model
def test_falls_back_to_the_processor_when_the_card_cannot_run_it(net):
    _needs_dml()
    rgb = _astronaut(200, 150)
    net._reset()
    assert net.device() == "graphics card"
    reference = net.edge_strength(rgb, "fast").copy()
    net._reset()

    class Broken:
        def __init__(self, real):
            self.real = real

        def run(self, *a, **k):
            raise RuntimeError("simulated device loss")

        def __getattr__(self, name):
            return getattr(self.real, name)

    try:
        with net._lock:
            net._ensure_session()
            net._session = Broken(net._session)
        out = net.edge_strength(rgb, "fast")
        assert net.device() == "processor"
        assert net._gpu_failed is True
        assert np.abs(out - reference).max() < 0.02
    finally:
        net._reset()


@needs_model
def test_falls_back_to_the_processor_when_the_card_session_cannot_be_made(net, monkeypatch):
    ort = _needs_dml()
    real = ort.InferenceSession

    def refuse_dml(path, opts=None, providers=None, **kw):
        if providers and "DmlExecutionProvider" in providers:
            raise RuntimeError("simulated: no usable graphics card")
        return real(path, opts, providers=providers, **kw)

    monkeypatch.setattr(ort, "InferenceSession", refuse_dml)
    try:
        net._reset()
        assert net.device() == "processor"
        assert net._gpu_failed is True
        assert net.edge_strength(_astronaut(100, 80), "fast").shape == (80, 100)
        # remembered: asking again does not try the card again
        net._reset(force_cpu=True)
        assert net.device() == "processor"
    finally:
        monkeypatch.undo()
        net._reset()
