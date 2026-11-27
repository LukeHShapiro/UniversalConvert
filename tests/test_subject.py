"""Tests for the subject finder, against pictures with known answers and a real
photograph.

They need the model files (U2-Net "small" and IS-Net); without them they are
skipped (with the reason), not failed. The tests that do not need the network
(the unavailable path, and the clean-up of its answer) always run.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from universalconvert import subject

MODEL_DIR = Path(r"L:\_scratch\greylayers\models\all")
HAVE_MODEL = all((MODEL_DIR / name).is_file() for name in subject.MODEL_FILES)
#: Folders that each hold only one of the two models.
ONE_MODEL_DIRS = {
    "u2netp.onnx": Path(r"L:\_scratch\greylayers\models\subject\u2netp"),
    "isnet-general-use.onnx": Path(r"L:\_scratch\greylayers\models\subject\isnet"),
}


@pytest.fixture(scope="module")
def net():
    """The model folder named by the environment, fresh sessions, and the
    sessions dropped again afterwards."""
    if not HAVE_MODEL:
        pytest.skip(f"the subject-finder model files are not all in {MODEL_DIR}")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(subject.MODELS_ENV, str(MODEL_DIR))
        if not subject.available():
            pytest.skip(f"subject finder unavailable: {subject.unavailable_reason()}")
        subject._reset()
        yield subject
        subject._reset()


def _disc(bg: int, fg: int, w=400, h=300, r=80):
    """A disc on a flat background, and the true disc as a mask."""
    img = Image.new("RGB", (w, h), (bg, bg, bg))
    ImageDraw.Draw(img).ellipse([w / 2 - r, h / 2 - r, w / 2 + r, h / 2 + r], fill=(fg, fg, fg))
    yy, xx = np.mgrid[0:h, 0:w]
    truth = np.hypot(xx + 0.5 - w / 2, yy + 0.5 - h / 2) <= r
    return np.asarray(img), truth


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def _count_runs(monkeypatch):
    """Record every network run as (model file name, input shape)."""
    runs = []
    real = subject._run

    def spy(name, x):
        runs.append((name, x.shape))
        return real(name, x)

    monkeypatch.setattr(subject, "_run", spy)
    return runs


# ---------------------------------------------------------------- no model


def test_unavailable_when_the_folder_is_empty(tmp_path, monkeypatch):
    monkeypatch.setenv(subject.MODELS_ENV, str(tmp_path))
    monkeypatch.setattr(subject, "_find", lambda name: None)  # not even the program's own folder
    assert subject.model_path() is None
    assert subject.models_present() == []
    assert subject.available() is False
    reason = subject.unavailable_reason()
    assert isinstance(reason, str) and reason.endswith(".")
    assert all(name in reason for name in subject.MODEL_FILES)
    pic = np.full((40, 50, 3), 200, dtype=np.uint8)
    for call in (subject.subject_strength, subject.subject_mask):
        with pytest.raises(RuntimeError) as err:
            call(pic)
        assert all(name in str(err.value) for name in subject.MODEL_FILES)


def test_model_path_finds_the_file_named_by_the_environment(tmp_path, monkeypatch):
    (tmp_path / subject.MODEL_FILE).write_bytes(b"not a real model")
    monkeypatch.setenv(subject.MODELS_ENV, str(tmp_path))
    assert subject.model_path() == tmp_path / subject.MODEL_FILE
    assert subject.MODEL_FILE in subject.models_present()


def test_model_names_are_in_order():
    assert subject.MODEL_FILE == subject.MODEL_FILES[0] == "u2netp.onnx"
    assert subject.MODEL_FILES[1] == "isnet-general-use.onnx"


def test_importing_does_not_import_onnxruntime():
    code = "import sys; import universalconvert.subject; sys.exit(0 if 'onnxruntime' not in sys.modules else 1)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0


def test_bad_pictures_are_refused(monkeypatch, tmp_path):
    monkeypatch.setenv(subject.MODELS_ENV, str(tmp_path))
    for bad in (np.zeros((10, 10), dtype=np.uint8), np.zeros((10, 10, 3), dtype=np.float32),
                np.zeros((0, 10, 3), dtype=np.uint8)):
        with pytest.raises(ValueError):
            subject.subject_strength(bad)


# -------------------------------------------------- the clean-up of the answer
# These use a stand-in for the network's answer, so they always run.


def _fake_strength(monkeypatch, strength: np.ndarray):
    monkeypatch.setattr(subject, "subject_strength", lambda rgb: strength)
    return np.zeros(strength.shape + (3,), dtype=np.uint8)


def test_mask_keeps_the_biggest_piece_and_pieces_over_a_quarter_of_it(monkeypatch):
    s = np.zeros((120, 200), dtype=np.float32)
    s[10:70, 10:90] = 0.9    # 4800 px: the biggest
    s[10:50, 120:170] = 0.9  # 2000 px: 42 % of it, kept
    s[90:100, 120:170] = 0.9  # 500 px: 10 % of it, dropped
    s[75:115, 10:90] = 0.4   # 3200 px, but below the threshold
    mask = subject.subject_mask(_fake_strength(monkeypatch, s))
    assert mask.dtype == bool and mask.shape == s.shape
    assert mask[10:70, 10:90].all() and mask[10:50, 120:170].all()
    assert mask.sum() == 4800 + 2000
    # a lower threshold lets the weak piece in
    low = subject.subject_mask(_fake_strength(monkeypatch, s), threshold=0.3)
    assert low[75:115, 10:90].all() and low.sum() == 4800 + 2000 + 3200


def test_mask_fills_holes(monkeypatch):
    s = np.zeros((100, 100), dtype=np.float32)
    s[10:90, 10:90] = 1.0
    s[40:60, 40:60] = 0.0
    mask = subject.subject_mask(_fake_strength(monkeypatch, s))
    assert mask[10:90, 10:90].all()


def test_a_speck_is_not_a_subject(monkeypatch):
    s = np.zeros((1000, 1000), dtype=np.float32)
    s[500:520, 500:520] = 1.0  # 400 px of 1,000,000: 0.04 percent
    mask = subject.subject_mask(_fake_strength(monkeypatch, s))
    assert mask.shape == s.shape and mask.dtype == bool and not mask.any()
    s[500:540, 500:540] = 1.0  # 1,600 px: 0.16 percent, still a speck
    assert not subject.subject_mask(_fake_strength(monkeypatch, s)).any()
    s[500:560, 500:560] = 1.0  # 3,600 px: 0.36 percent, a subject
    assert subject.subject_mask(_fake_strength(monkeypatch, s)).sum() == 3600


def test_mask_is_all_false_when_nothing_is_found(monkeypatch):
    mask = subject.subject_mask(_fake_strength(monkeypatch, np.zeros((30, 40), dtype=np.float32)))
    assert mask.shape == (30, 40) and not mask.any()


# ---------------------------------- blending and zooming (stand-in answers)
# These replace the networks' answers with made-up ones, so they always run.


def _stand_in_models(monkeypatch, answers):
    """Two models whose whole-picture answer is answers[name]; ``answers`` may
    also hold a function (rgb -> answer) to answer the zoomed crop differently."""
    monkeypatch.setattr(subject, "unavailable_reason", lambda: None)
    monkeypatch.setattr(subject, "models_present", lambda: list(subject.MODEL_FILES))
    subject._reset()

    def fake(name, rgb):
        a = answers[name]
        return np.asarray(a(rgb) if callable(a) else a, dtype=np.float32)

    monkeypatch.setattr(subject, "_answer", fake)


def test_a_model_that_finds_nothing_does_not_veto_the_other(monkeypatch):
    h, w = 100, 100
    found = np.zeros((h, w), dtype=np.float32)
    found[10:60, 10:60] = 1.0
    def first(rgb):  # the zoomed crop (a smaller picture) is left empty here
        return found if rgb.shape[:2] == (h, w) else np.zeros(rgb.shape[:2], dtype=np.float32)

    _stand_in_models(monkeypatch, {
        subject.MODEL_FILES[0]: first,
        subject.MODEL_FILES[1]: np.zeros((h, w), dtype=np.float32),
    })
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    try:
        mask = subject.subject_mask(rgb)
    finally:
        subject._reset()
    assert mask[10:60, 10:60].all() and mask.sum() == 2500


def test_when_both_models_find_nothing_the_answer_is_empty(monkeypatch):
    zero = np.zeros((50, 60), dtype=np.float32)
    _stand_in_models(monkeypatch, {name: zero for name in subject.MODEL_FILES})
    try:
        s = subject.subject_strength(np.zeros((50, 60, 3), dtype=np.uint8))
    finally:
        subject._reset()
    assert s.shape == (50, 60) and not s.any()


def test_a_zoomed_look_that_finds_nothing_does_not_erase_the_first_look(monkeypatch):
    h, w = 400, 400
    first = np.zeros((h, w), dtype=np.float32)
    first[100:160, 100:160] = 1.0  # small enough to be zoomed on

    def answer(rgb):
        # the whole picture is 400 x 400; the zoomed crop is smaller and finds nothing
        return first if rgb.shape[:2] == (h, w) else np.zeros(rgb.shape[:2], dtype=np.float32)

    _stand_in_models(monkeypatch, {name: answer for name in subject.MODEL_FILES})
    try:
        mask = subject.subject_mask(np.zeros((h, w, 3), dtype=np.uint8))
    finally:
        subject._reset()
    assert mask[100:160, 100:160].all() and mask.sum() == 3600


def test_a_zoomed_look_that_agrees_refines_the_edge(monkeypatch):
    h, w = 400, 400
    first = np.zeros((h, w), dtype=np.float32)
    first[100:160, 100:160] = 1.0
    first[160:170, 100:160] = 0.6  # first look is a little too generous below

    def answer(rgb):
        if rgb.shape[:2] == (h, w):
            return first
        crop = np.zeros(rgb.shape[:2], dtype=np.float32)
        # the crop starts at the box's top-left; the true subject is the 60 x 60 square
        top, left = 100 - (int(0.12 * 70) + subject._ZOOM_PAD), 100 - (int(0.12 * 60) + subject._ZOOM_PAD)
        crop[100 - top:160 - top, 100 - left:160 - left] = 1.0
        return crop

    _stand_in_models(monkeypatch, {name: answer for name in subject.MODEL_FILES})
    try:
        mask = subject.subject_mask(np.zeros((h, w, 3), dtype=np.uint8))
    finally:
        subject._reset()
    assert mask[100:160, 100:160].all() and not mask[160:170, 100:160].any()


# ------------------------------------------------------------ the network


def test_strength_has_the_pictures_shape_and_range(net):
    rgb, _ = _disc(0, 255, w=300, h=200, r=60)
    s = net.subject_strength(rgb)
    assert s.shape == (200, 300) and s.dtype == np.float32
    assert float(s.min()) >= 0.0 and float(s.max()) <= 1.0
    assert float(s.max()) > 0.9 and float(s.min()) < 0.1  # rescaled to use the whole range
    assert not s.flags.writeable
    m = net.subject_mask(rgb)
    assert m.shape == (200, 300) and m.dtype == bool


def test_models_present_lists_both_in_order(net):
    assert net.models_present() == list(subject.MODEL_FILES)
    assert net.model_path() is not None and net.model_path().name == subject.MODEL_FILES[0]


@pytest.mark.parametrize("bg, fg", [(0, 255), (255, 0)])
def test_a_disc_is_found_whichever_way_round_the_tones_are(net, bg, fg):
    rgb, truth = _disc(bg, fg)
    mask = net.subject_mask(rgb)
    assert _iou(mask, truth) > 0.8, f"intersection over union {_iou(mask, truth):.3f}"


@pytest.mark.parametrize("level", [0, 128, 255])
def test_a_blank_picture_has_no_subject(net, level):
    mask = net.subject_mask(np.full((200, 300, 3), level, dtype=np.uint8))
    assert mask.shape == (200, 300) and not mask.any()


def test_a_small_disc_is_found_and_the_zoomed_answer_lands_in_the_right_place(net):
    w, h, r = 1600, 1200, 90
    rgb, truth = _disc(40, 220, w=w, h=h, r=r)
    mask = net.subject_mask(rgb)
    ys, xs = np.nonzero(mask)
    assert len(ys) > 0, "the disc was not found"
    cy, cx = ys.mean() + 0.5, xs.mean() + 0.5
    assert abs(cx - w / 2) <= 4 and abs(cy - h / 2) <= 4, f"centre ({cx:.1f}, {cy:.1f})"
    area = float(truth.sum())
    assert abs(mask.sum() - area) <= 0.2 * area, f"area {mask.sum()} against {area:.0f}"


def test_the_zoom_is_taken_for_a_small_subject_and_skipped_for_a_big_one(net, monkeypatch):
    present = len(net.models_present())
    assert present >= 1
    net._reset()
    runs = _count_runs(monkeypatch)
    small, _ = _disc(40, 220, w=1600, h=1200, r=90)
    net.subject_strength(small)
    assert len(runs) == 2 * present, runs
    # the whole-picture look comes first, each model once, then the zoomed look
    assert [n for n, _ in runs[:present]] == net.models_present()
    assert [n for n, _ in runs[present:]] == net.models_present()
    # a disc that fills the picture: the subject's box covers well over 80 percent
    runs.clear()
    big, _ = _disc(40, 220, w=400, h=300, r=148)
    net.subject_strength(big)
    assert len(runs) == present, runs
    # a blank picture runs no network at all
    runs.clear()
    net.subject_strength(np.full((200, 300, 3), 90, dtype=np.uint8))
    assert runs == []


def test_repeated_calls_return_the_cached_array(net, monkeypatch):
    rgb, _ = _disc(0, 255)
    a = net.subject_strength(rgb)
    runs = _count_runs(monkeypatch)
    b = net.subject_strength(rgb.copy())  # same pixels, different array
    assert a is b
    assert runs == []  # and no network was run for it
    other, _ = _disc(255, 0)
    assert net.subject_strength(other) is not a


@pytest.mark.parametrize("name", list(ONE_MODEL_DIRS))
def test_one_model_alone_still_finds_a_disc(name, monkeypatch):
    folder = ONE_MODEL_DIRS[name]
    if not (folder / name).is_file():
        pytest.skip(f"{folder / name} is missing")
    monkeypatch.setenv(subject.MODELS_ENV, str(folder))
    monkeypatch.setattr(subject, "_find", lambda n, _real=subject._find: _real(n) if n == name else None)
    subject._reset()
    try:
        if not subject.available():
            pytest.skip(f"subject finder unavailable: {subject.unavailable_reason()}")
        assert subject.models_present() == [name]
        assert subject.model_path() == folder / name
        rgb, truth = _disc(40, 220, w=800, h=600, r=120)
        runs = _count_runs(monkeypatch)
        mask = subject.subject_mask(rgb)
        assert runs and all(n == name for n, _ in runs)
        assert _iou(mask, truth) > 0.8, f"intersection over union {_iou(mask, truth):.3f}"
    finally:
        subject._reset()


def test_graphics_card_and_processor_agree(net):
    from skimage import data

    rgb = np.asarray(Image.fromarray(data.astronaut()).resize((300, 300), Image.LANCZOS))
    net._reset()
    first = net.subject_strength(rgb)
    device = net.device()
    net._reset(force_cpu=True)
    try:
        assert net.device() == "processor"
        cpu = net.subject_strength(rgb)
    finally:
        net._reset()
    mean_diff = float(np.abs(first - cpu).mean())
    assert mean_diff < 0.02, f"differ by {mean_diff:.4f} on average ({device})"
    assert _iou(first > 0.5, cpu > 0.5) > 0.97


def test_the_astronaut_is_most_of_the_picture_but_not_all(net):
    from skimage import data

    rgb = np.asarray(Image.fromarray(data.astronaut()).resize((300, 300), Image.LANCZOS))
    mask = net.subject_mask(rgb)
    assert 0.3 < mask.mean() < 0.9
    # the head is in it
    assert mask[30:80, 110:150].mean() > 0.9
