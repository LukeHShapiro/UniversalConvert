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

MODEL_DIR = Path(r"L:\_scratch\greylayers\models\all")  # holds dexined_half.onnx and dexined_float.onnx
OLD_MODEL_DIR = Path(r"L:\_scratch\greylayers\models\dexined")  # holds dexined_float.onnx only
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
    rgb = _astronaut(800, 608)  # both sides are already numbers of the padding series
    direct = net._run_tile(rgb)
    assert direct.shape == (608, 800)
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


def _wrap_sessions(net, monkeypatch, wrapper) -> None:
    """Make every graphics-card session (the shared one and the per-size ones)
    go through ``wrapper``."""
    with net._lock:
        net._ensure_session()
        net._session = wrapper(net._session)
    real = net._sized_session
    monkeypatch.setattr(net, "_sized_session", lambda h, w: wrapper(real(h, w)))


@needs_model
def test_falls_back_to_the_processor_when_the_card_cannot_run_it(net, monkeypatch):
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
        _wrap_sessions(net, monkeypatch, Broken)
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


@needs_model
def test_a_non_finite_answer_from_the_card_falls_back_to_the_processor(net, monkeypatch):
    _needs_dml()
    rgb = _astronaut(200, 150)
    net._reset()
    assert net.device() == "graphics card"
    reference = net.edge_strength(rgb, "fast").copy()
    net._reset()

    class NotANumber:
        def __init__(self, real):
            self.real = real

        def run(self, *a, **k):
            outs = list(self.real.run(*a, **k))
            outs[0] = np.full_like(outs[0], np.nan)
            return outs

        def __getattr__(self, name):
            return getattr(self.real, name)

    try:
        _wrap_sessions(net, monkeypatch, NotANumber)
        out = net.edge_strength(rgb, "fast")
        assert net._gpu_failed is True
        assert net.device() == "processor"
        assert np.isfinite(out).all()
        assert np.abs(out - reference).max() < 0.02
    finally:
        net._reset()


# ------------------------------------------- one pass, half precision, "auto"


def _count_runs(monkeypatch) -> list:
    """Record the shape of every run of the network."""
    calls: list = []
    real = neural._run_tile

    def counting(tile):
        calls.append(tile.shape[:2])
        return real(tile)

    monkeypatch.setattr(neural, "_run_tile", counting)
    return calls


def _fresh(net):
    net._reset()
    net._clear_cache()
    net.device()  # loads the session


@needs_model
def test_the_bundled_model_is_the_any_size_half_precision_one(net):
    _fresh(net)
    assert net.model_path().name == "dexined_half.onnx" == net.MODEL_FILE == net.MODEL_FILES[0]
    assert net.MODEL_FILES[1] == "dexined_float.onnx"
    assert net._any_size is True


@needs_model
def test_a_600_by_800_picture_is_read_in_one_run(net, monkeypatch):
    _fresh(net)
    calls = _count_runs(monkeypatch)
    out = net.edge_strength(_astronaut(800, 600), "fast")
    assert out.shape == (600, 800)
    assert calls == [(608, 800)]


@needs_model
def test_every_look_of_best_is_one_run_when_it_is_small_enough(net, monkeypatch):
    _fresh(net)
    calls = _count_runs(monkeypatch)
    out = net.edge_strength(_astronaut(200, 150), "best")
    assert out.shape == (150, 200)
    assert len(calls) == 8  # four zoom levels, each also mirrored; none needs windows


@needs_model
@pytest.mark.parametrize("h, w", [(601, 803), (37, 50), (1, 1), (2, 3), (16, 16)])
def test_sizes_that_are_not_multiples_of_16_keep_their_shape_and_lines_stay_put(net, h, w):
    _fresh(net)
    pic = np.full((h, w, 3), 255, dtype=np.uint8)
    if h >= 30 and w >= 30:
        pic[h - 12 : h - 9, :] = 0  # a 3 pixel line near the bottom
        pic[:, w - 12 : w - 9] = 0  # and one near the right edge
    m = net.edge_strength(pic, "fast")
    assert m.shape == (h, w) and m.dtype == np.float32 and np.isfinite(m).all()
    if h < 30 or w < 30:
        return
    rows = m[h // 2 :, w // 4 : 3 * w // 4].mean(axis=1)  # the line near the bottom
    cols = m[h // 8 : h - 16, w // 2 :].mean(axis=0)  # the line near the right edge
    row = int(np.argmax(rows)) + h // 2
    col = int(np.argmax(cols)) + w // 2
    assert h - 14 <= row <= h - 8, (row, h)
    assert w - 14 <= col <= w - 8, (col, w)
    assert rows.max() > 0.3 and cols.max() > 0.3


@needs_model
def test_snap_series():
    assert [neural._snap(n) for n in (1, 16, 128, 129, 224, 225, 600, 608, 609, 800, 801, 900, 1000)] == [
        128, 128, 128, 224, 224, 320, 608, 608, 704, 800, 896, 992, 1088,
    ]
    assert all(neural._snap(n) % 16 == 0 and neural._snap(n) >= n for n in range(1, 2000))
    assert neural._snap(neural._PROBE_SIZE[0]) == neural._PROBE_SIZE[0]
    assert neural._snap(neural._PROBE_SIZE[1]) == neural._PROBE_SIZE[1]


@needs_model
@pytest.mark.parametrize("w, h, padded", [(800, 600, (608, 800)), (600, 900, (992, 608))])
def test_pictures_are_padded_up_to_the_next_number_of_the_series(net, monkeypatch, w, h, padded):
    _fresh(net)
    calls = _count_runs(monkeypatch)
    out = net.edge_strength(_astronaut(w, h), "fast")
    assert out.shape == (h, w)
    assert calls == [padded]


@needs_model
def test_twenty_picture_sizes_share_a_handful_of_padded_sizes(net, monkeypatch):
    _fresh(net)
    calls = _count_runs(monkeypatch)
    rng = np.random.default_rng(3)
    sizes = [(int(w), int(h)) for w, h in rng.integers(580, 1001, size=(20, 2))]
    for w, h in sizes:
        out = net.edge_strength(np.full((h, w, 3), 128, dtype=np.uint8), "fast")
        assert out.shape == (h, w)
    distinct = set(calls)
    # sides 580..1000 snap to 608, 704, 800, 896, 992 or 1088: at most six each
    assert len(calls) == 20 and len(distinct) <= 6 * 6
    assert {s for hw in distinct for s in hw} <= {608, 704, 800, 896, 992, 1088}
    # multiples of 16 would have given nearly one size per picture
    assert len({(-(-h // 16), -(-w // 16)) for w, h in sizes}) > 1.5 * len(distinct)
    print("distinct padded sizes for 20 pictures:", len(distinct))


@needs_model
def test_a_line_near_the_bottom_right_corner_stays_in_place_after_snapping(net):
    _fresh(net)
    h, w = 600, 900  # padded by 8 rows and 92 columns
    pic = np.full((h, w, 3), 255, dtype=np.uint8)
    pic[h - 12 : h - 9, :] = 0
    pic[:, w - 12 : w - 9] = 0
    m = net.edge_strength(pic, "fast")
    assert m.shape == (h, w)
    row = int(np.argmax(m[h // 2 :, w // 4 : 3 * w // 4].mean(axis=1))) + h // 2
    col = int(np.argmax(m[h // 8 : h - 16, w // 2 :].mean(axis=0))) + w // 2
    assert h - 14 <= row <= h - 8 and w - 14 <= col <= w - 8, (row, col)


@needs_model
def test_a_padded_size_over_the_limit_goes_to_windows(net, monkeypatch):
    _fresh(net)
    calls = _count_runs(monkeypatch)
    # 1000 x 1000 is only 1,000,000 pixels but pads to 1088 x 1088
    net.edge_strength(_astronaut(1000, 1000), "fast")
    assert set(calls) == {net._tile_hw} and len(calls) > 1


def _spy_providers(monkeypatch):
    ort = pytest.importorskip("onnxruntime")
    seen: list = []

    class Spy:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    def fake(path, opts=None, providers=None, **kw):
        seen.append(providers)
        return Spy()

    monkeypatch.setattr(ort, "InferenceSession", fake)
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    return seen


@needs_model
@pytest.mark.parametrize(
    "value, expected",
    [("1", ("DmlExecutionProvider", {"device_id": 1})), ("0", ("DmlExecutionProvider", {"device_id": 0})),
     (" 2 ", ("DmlExecutionProvider", {"device_id": 2})), ("abc", "DmlExecutionProvider"),
     ("-1", "DmlExecutionProvider"), ("1.5", "DmlExecutionProvider"), ("", "DmlExecutionProvider"),
     (None, "DmlExecutionProvider")],
)
def test_the_environment_variable_picks_the_graphics_device(net, monkeypatch, value, expected):
    seen = _spy_providers(monkeypatch)
    if value is None:
        monkeypatch.delenv(neural.DML_DEVICE_ENV, raising=False)
    else:
        monkeypatch.setenv(neural.DML_DEVICE_ENV, value)
    try:
        neural._create_session(neural.model_path(), use_gpu=True)
    finally:
        monkeypatch.undo()
        net._reset()
    assert seen[0] == [expected, "CPUExecutionProvider"]


@needs_model
def test_a_picture_over_the_one_pass_limit_is_read_in_windows(net, monkeypatch):
    _fresh(net)
    assert net._WHOLE_PICTURE_PIXELS == 1_100_000
    calls = _count_runs(monkeypatch)
    # padded to 992 x 1088 = 1,079,296 pixels: under the limit, one run
    net.edge_strength(_astronaut(1000, 900), "fast")
    assert calls == [(992, 1088)]
    # padded to 1088 x 1088 = 1,183,744 pixels: over the limit, windows
    calls.clear()
    rgb = _astronaut(1000, 1000)
    out = net.edge_strength(rgb, "fast")
    th, tw = net._tile_hw
    expected = len(net._starts(1000, th)) * len(net._starts(1000, tw))
    assert out.shape == (1000, 1000)
    assert len(calls) == expected > 1
    assert set(calls) == {(th, tw)}


@needs_model
def test_one_pass_and_windows_agree_on_a_real_looking_picture(net, monkeypatch):
    _fresh(net)
    rgb = _astronaut(800, 600)
    one = net.edge_strength(rgb, "fast")
    monkeypatch.setattr(neural, "_any_size", False)  # read it in windows instead
    net._clear_cache()
    calls = _count_runs(monkeypatch)
    windows = net.edge_strength(rgb, "fast")
    assert len(calls) == 4
    assert np.abs(one - windows).mean() < 0.03


@needs_model
def test_half_precision_model_runs_on_the_processor_and_agrees_with_the_card(net):
    rgb = _astronaut(800, 600)
    net._reset(force_cpu=True)
    try:
        assert net.device() == "processor"
        assert net.model_path().name == "dexined_half.onnx"
        cpu = net.edge_strength(rgb, "fast")
    finally:
        net._reset()
    assert cpu.shape == (600, 800) and cpu.max() > 0.5 and np.isfinite(cpu).all()
    if net.device() != "graphics card":
        pytest.skip("no graphics card session on this machine, so nothing to compare the processor with")
    net._clear_cache()
    gpu = net.edge_strength(rgb, "fast")
    assert np.abs(gpu - cpu).max() < 0.02


@needs_model
def test_auto_follows_the_measured_speed(net, monkeypatch):
    def refuse():
        raise AssertionError("the speed must not be timed when it is already known")

    monkeypatch.setattr(neural, "_measure_speed", refuse)
    rgb = _astronaut(80, 60)
    for speed, expected in ((20, "best"), (2, "fast"), (8, "best"), (7.9, "fast")):
        _fresh(net)
        net._set_speed(speed)
        assert net.speed_megapixels_per_second() == speed
        net.edge_strength(rgb, "auto")
        assert {k[2] for k in net._cache} == {expected}, speed


@needs_model
def test_explicit_qualities_never_time_anything(net, monkeypatch):
    def refuse():
        raise AssertionError("an explicit quality must not time anything")

    monkeypatch.setattr(neural, "_measure_speed", refuse)
    _fresh(net)
    rgb = _astronaut(80, 60)
    net.edge_strength(rgb, "fast")
    net.edge_strength(rgb, "best")
    assert net.speed_megapixels_per_second() is None


@needs_model
def test_auto_times_one_pass_once_per_session(net, monkeypatch):
    _fresh(net)
    assert net.speed_megapixels_per_second() is None
    calls = _count_runs(monkeypatch)
    net.edge_strength(_astronaut(80, 60), "auto")
    speed = net.speed_megapixels_per_second()
    assert speed is not None and speed > 0
    timed = [c for c in calls if c == (320, 416)]
    assert len(timed) == 2, "one untimed warm-up and one timed pass of the 320 x 416 picture"
    calls.clear()
    net.edge_strength(_astronaut(90, 70), "auto")  # another picture, same session
    assert net.speed_megapixels_per_second() == speed
    assert (320, 416) not in calls
    net._reset()
    assert net.speed_megapixels_per_second() is None, "a new session is timed again"


@needs_model
def test_with_only_the_old_model_file_everything_works_in_windows(net, monkeypatch):
    if not (OLD_MODEL_DIR / "dexined_float.onnx").is_file():
        pytest.skip(f"no dexined_float.onnx in {OLD_MODEL_DIR}")
    assert not (OLD_MODEL_DIR / net.MODEL_FILE).exists()
    rgb = _astronaut(800, 600)
    try:
        _fresh(net)
        new_key = net._key(rgb, "fast")
        half_answer = net.edge_strength(rgb, "fast").copy()
        monkeypatch.setenv(net.MODELS_ENV, str(OLD_MODEL_DIR))
        _fresh(net)
        assert net.model_path().name == "dexined_float.onnx"
        assert net._any_size is False
        assert net._key(rgb, "fast") != new_key, "the cache must tell the two model files apart"
        calls = _count_runs(monkeypatch)
        out = net.edge_strength(rgb, "fast")
        assert out.shape == (600, 800)
        assert len(calls) == 4 and set(calls) == {(480, 640)}
        assert np.abs(out - half_answer).mean() < 0.03
        assert net.edge_strength(_astronaut(37, 50), "best").shape == (50, 37)
        net._reset()
        net._set_speed(None)
        net.edge_strength(_astronaut(60, 40), "auto")
        assert net.speed_megapixels_per_second() > 0
    finally:
        monkeypatch.undo()
        net._reset()


def test_model_path_prefers_the_half_precision_file(tmp_path, monkeypatch):
    monkeypatch.setenv(neural.MODELS_ENV, str(tmp_path))
    (tmp_path / "dexined_float.onnx").write_bytes(b"old")
    assert neural.model_path() == tmp_path / "dexined_float.onnx"
    (tmp_path / "dexined_half.onnx").write_bytes(b"new")
    assert neural.model_path() == tmp_path / "dexined_half.onnx"


# ------------------------- on the graphics card each picture size has its own session


@needs_model
def test_on_the_card_each_picture_size_runs_in_its_own_fixed_size_session(net):
    _needs_dml()
    _fresh(net)
    assert net.device() == "graphics card" and net._any_size
    net.edge_strength(_astronaut(200, 150), "fast")  # padded to 224 x 224
    net.edge_strength(_astronaut(400, 300), "fast")  # padded to 320 x 416
    assert set(net._sized) == {(224, 224), (320, 416)}
    for (h, w), session in net._sized.items():
        assert session.get_inputs()[0].shape == [1, 3, h, w]
    first = net._sized[(224, 224)]
    net._clear_cache()
    net.edge_strength(_astronaut(200, 150), "fast")
    assert net._sized[(224, 224)] is first, "the same size re-uses its session"


@needs_model
def test_the_card_keeps_only_a_few_size_sessions(net):
    _needs_dml()
    _fresh(net)
    for n in range(5):
        net.edge_strength(_astronaut(100 + 96 * n, 80), "fast")  # widths 128, 224, 320, 416, 512
    assert len(net._sized) == net._SIZED_KEEP
    assert (128, 128) not in net._sized  # the oldest went first


@needs_model
def test_the_speed_probe_has_its_own_session_whatever_ran_before(net):
    # Timing it directly is too noisy to assert; what made the figure depend on
    # the order of calls was the probe sharing one any-size session with
    # every other picture size.
    _needs_dml()
    _fresh(net)
    net.edge_strength(_astronaut(200, 150), "fast")
    net.edge_strength(_astronaut(200, 150), "best")
    with net._lock:
        assert net._measure_speed() > 0
    probe = net._sized[net._PROBE_SIZE]
    assert probe.get_inputs()[0].shape == [1, 3, *net._PROBE_SIZE]
    assert all(s is not probe for k, s in net._sized.items() if k != net._PROBE_SIZE)
