"""The sketch style: a soft pencil-like picture, not a layered drawing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from universalconvert import neural, sketch
from universalconvert.cli import main
from universalconvert.convert import ConvertOptions, convert_file
from universalconvert.pipeline import engrave
from universalconvert.settings import (
    DEFAULT_LASER_MODE,
    MODES,
    PICTURE_MODES,
    EngraveSettings,
    PrepSettings,
    SettingsError,
    SketchSettings,
)

MODEL_DIR = Path(r"L:\_scratch\greylayers\models\all")
HAVE_MODEL = (MODEL_DIR / neural.MODEL_FILE).is_file()
needs_model = pytest.mark.skipif(not HAVE_MODEL, reason=f"the edge-finder model file is not in {MODEL_DIR}")


@pytest.fixture(autouse=True)
def _models(monkeypatch):
    monkeypatch.setenv(neural.MODELS_ENV, str(MODEL_DIR if HAVE_MODEL else Path(__file__).parent / "no-models"))
    neural._clear_cache()
    yield
    neural._clear_cache()


def picture(w: int = 400, h: int = 300) -> Image.Image:
    """A light page with one dark disc: one clear edge, a ring of radius 70."""
    yy, xx = np.mgrid[0:h, 0:w]
    disc = (xx - w / 2) ** 2 + (yy - h / 2) ** 2 <= 70 ** 2
    grey = np.where(disc, 60, 220).astype(np.uint8)
    return Image.fromarray(np.repeat(grey[..., None], 3, axis=2), "RGB")


def ring_and_far(img: Image.Image) -> tuple[float, float]:
    """Mean value on the disc's edge and well away from it, in the sketch."""
    a = np.asarray(img, dtype=np.float32)
    h, w = a.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx - w / 2, yy - h / 2) * (400.0 / w)   # in the picture's own 400 px scale
    return float(a[np.abs(r - 70) < 1.5].mean()), float(a[(r < 40) | (r > 110)].mean())


# ------------------------------------------------------------------ settings


def test_sketch_is_a_style_and_the_one_the_front_ends_start_with():
    assert MODES[0] == "sketch" and DEFAULT_LASER_MODE == "sketch" and PICTURE_MODES == ("sketch",)
    assert EngraveSettings().mode == "clean"   # a bare settings object is unchanged
    s = EngraveSettings(mode="sketch")
    s.validate()
    again = EngraveSettings.from_json(s.to_json())
    assert again.mode == "sketch" and again.sketch == SketchSettings(short_side_px=600, resolution=10.0)


@pytest.mark.parametrize("bad", [{"short_side_px": 100}, {"short_side_px": 800.5}, {"resolution": 0.5}])
def test_bad_sketch_settings_are_refused(bad):
    with pytest.raises(SettingsError):
        EngraveSettings(mode="sketch", sketch=SketchSettings(**bad)).validate()


def test_the_layer_tracer_refuses_the_sketch_style():
    with pytest.raises(SettingsError, match="picture"):
        engrave(picture(), EngraveSettings(mode="sketch"))


# ------------------------------------------------------------------- picture


@needs_model
def test_a_sketch_is_a_grey_picture_of_the_page_with_dark_lines_on_white():
    s = EngraveSettings(mode="sketch", prep=PrepSettings(width_mm=80.0))
    made = sketch.make_sketch(picture(), s)
    assert made.meta == {"mode": "sketch", "engine": "neural"}
    assert made.image.mode == "L" and made.image.size == (800, 600)   # 80 x 60 mm at 10 px/mm
    assert (made.width_mm, made.height_mm) == pytest.approx((80.0, 60.0))
    assert made.dpi == pytest.approx(254.0)
    on, off = ring_and_far(made.image)
    assert on < 120 and off > 235, (on, off)     # dark on the disc's edge, white paper elsewhere


@needs_model
def test_invert_gives_white_lines_on_black_without_changing_what_is_drawn():
    plain = sketch.make_sketch(picture(), EngraveSettings(mode="sketch", prep=PrepSettings(width_mm=80.0)))
    flipped = sketch.make_sketch(picture(), EngraveSettings(mode="sketch", prep=PrepSettings(width_mm=80.0, invert=True)))
    a, b = np.asarray(plain.image, dtype=int), np.asarray(flipped.image, dtype=int)
    assert np.abs((255 - a) - b).max() <= 1


@needs_model
def test_a_smaller_working_picture_draws_bolder_lines():
    yy, xx = np.mgrid[0:1200, 0:1600]
    grey = np.where((xx - 800) ** 2 + (yy - 600) ** 2 <= 280 ** 2, 60, 220).astype(np.uint8)
    big = Image.fromarray(np.repeat(grey[..., None], 3, axis=2), "RGB")

    def dark_share(short_side: int) -> float:
        s = EngraveSettings(mode="sketch", prep=PrepSettings(width_mm=80.0), sketch=SketchSettings(short_side_px=short_side))
        return float((np.asarray(sketch.make_sketch(big, s).image) < 128).mean())

    bold, fine = dark_share(300), dark_share(1200)
    assert bold > 1.5 * fine > 0, (bold, fine)


@needs_model
def test_the_shorter_side_sets_the_working_size_so_a_tall_photo_is_not_starved(monkeypatch):
    seen = []
    real = neural.edge_strength

    def spy(rgb, quality="best"):
        seen.append((rgb.shape[:2], quality))
        return real(rgb, quality)

    monkeypatch.setattr(neural, "edge_strength", spy)
    tall = picture(300, 900)
    made = sketch.make_sketch(tall, EngraveSettings(mode="sketch", prep=PrepSettings(width_mm=50.0)))
    assert seen == [((1800, 600), "fast")]            # 600 px across the short side, read once
    assert made.image.size == (500, 1500)


def test_without_the_network_a_simpler_sketch_is_made_and_says_so(monkeypatch):
    monkeypatch.setattr(neural, "unavailable_reason", lambda: "The neural edge finder is not available.")
    made = sketch.make_sketch(picture(), EngraveSettings(mode="sketch", prep=PrepSettings(width_mm=80.0)))
    assert made.meta["engine"] == "classic"
    assert made.meta["engine_note"] == "The neural edge finder is not available. A simpler sketch was made instead."
    assert made.image.mode == "L" and made.image.size == (800, 600)
    on, off = ring_and_far(made.image)
    assert on < 150 and off > 240, (on, off)


def test_a_blank_picture_gives_blank_paper(monkeypatch):
    monkeypatch.setattr(neural, "unavailable_reason", lambda: "No network.")
    blank = Image.new("RGB", (200, 100), (128, 128, 128))
    made = sketch.make_sketch(blank, EngraveSettings(mode="sketch", prep=PrepSettings(width_mm=40.0)))
    assert np.asarray(made.image).min() == 255


def test_a_page_too_large_is_refused():
    s = EngraveSettings(mode="sketch", prep=PrepSettings(width_mm=5000.0), sketch=SketchSettings(resolution=50.0))
    with pytest.raises(SettingsError, match="too large"):
        sketch.make_sketch(picture(), s)


# --------------------------------------------------------------------- files


def test_write_sketch_saves_a_png_with_its_size_and_follows_the_overwrite_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(neural, "unavailable_reason", lambda: "No network.")
    s = EngraveSettings(mode="sketch", prep=PrepSettings(width_mm=50.8))
    made = sketch.make_sketch(picture(), s)
    first = sketch.write_sketch(made, tmp_path / "out", "boat", s.export)
    assert [p.name for p in first] == ["boat.png"]
    with Image.open(first[0]) as im:
        assert im.mode == "L" and im.size == (508, 381)
        assert im.info["dpi"] == pytest.approx((254.0, 254.0), abs=0.5)   # so it imports 50.8 mm (2 in) wide
    second = sketch.write_sketch(made, tmp_path / "out", "boat", s.export)   # "rename": a free name
    assert [p.name for p in second] == ["boat (2).png"]
    s.export.overwrite = "skip"
    assert sketch.write_sketch(made, tmp_path / "out", "boat", s.export) == []
    assert not list((tmp_path / "out").glob("*.part"))


# -------------------------------------------------------------- command line


def test_engrave_with_no_mode_makes_a_sketch_png_and_nothing_else(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(neural, "unavailable_reason", lambda: "The neural edge finder is not available.")
    src = tmp_path / "disc.png"
    picture().save(src)
    out = tmp_path / "out"
    assert main(["engrave", str(src), "--width", "2in", "-o", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["disc.png"]
    with Image.open(out / "disc.png") as im:
        assert im.mode == "L" and im.size == (508, 381)
    printed = capsys.readouterr().out
    assert f"wrote {out / 'disc.png'}" in printed
    assert "note: disc.png: The neural edge finder is not available. A simpler sketch was made instead." in printed


def test_engrave_with_a_mode_still_makes_layers(tmp_path):
    src = tmp_path / "disc.png"
    picture().save(src)
    out = tmp_path / "out"
    assert main(["engrave", str(src), "--mode", "tone", "--width", "2in", "-o", str(out)]) == 0
    assert (out / "disc.svg").is_file() and not (out / "disc.png").exists()


def test_a_preset_keeps_its_own_style(tmp_path):
    preset = tmp_path / "p.json"
    EngraveSettings(mode="tone").save(preset)
    src = tmp_path / "disc.png"
    picture().save(src)
    out = tmp_path / "out"
    assert main(["engrave", str(src), "--preset", str(preset), "--width", "2in", "-o", str(out)]) == 0
    assert (out / "disc.svg").is_file() and not (out / "disc.png").exists()


def test_converting_a_picture_to_svg_with_sketch_settings_still_draws_a_drawing(tmp_path):
    src = tmp_path / "disc.png"
    picture().save(src)
    opts = ConvertOptions()
    opts.engrave = EngraveSettings(mode="sketch", prep=PrepSettings(width_mm=40.0))
    opts.engrave.clean.subject_only = False
    result = convert_file(src, "svg", tmp_path / "out", opts)
    assert [p.suffix for p in result.outputs] == [".svg"]
