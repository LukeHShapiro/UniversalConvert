"""The calibration card must look, to laser software, exactly like a real job
made with the same settings."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from universalconvert.calibration import LABEL_HEIGHT_MM, calibration_card, digit_strokes
from universalconvert.importers.svg_in import read_svg
from universalconvert.palette import layer_colors
from universalconvert.pipeline import engrave, export_document
from universalconvert.settings import EngraveSettings, ExportSettings, PrepSettings


def _gradient() -> Image.Image:
    ramp = np.tile(np.linspace(0, 255, 256, dtype=np.uint8), (64, 1))
    return Image.fromarray(ramp).convert("RGB")


def _length(layer) -> float:
    return sum(s.length() for s in layer.subpaths)


# --------------------------------------------------------------------------
# digits
# --------------------------------------------------------------------------
def test_digit_strokes_segment_counts_and_extent():
    # seven-segment facts: 1 uses two segments, 7 three, 8 all seven
    assert [len(digit_strokes(d, 0, 0, 10)) for d in "0123456789"] == [6, 2, 5, 5, 4, 5, 6, 3, 7, 6]
    strokes = digit_strokes("8", 5.0, 7.0, 10.0)
    pts = np.vstack([s.points for s in strokes])
    assert pts[:, 0].min() == pytest.approx(5.0) and pts[:, 0].max() == pytest.approx(10.0)  # half as wide
    assert pts[:, 1].min() == pytest.approx(7.0) and pts[:, 1].max() == pytest.approx(17.0)
    assert all(not s.closed and not s.curved and len(s.points) == 2 for s in strokes)
    assert sum(s.length() for s in strokes) == pytest.approx(5 * 3 + 5 * 4)  # 3 horizontals + 4 verticals


def test_digit_strokes_two_digits_pitch_and_errors():
    strokes = digit_strokes("11", 0.0, 0.0, 8.0)
    xs = np.vstack([s.points for s in strokes])[:, 0]
    # width 4, gap 2 (a quarter height): second digit's right edge at 4 + 2 + 4
    assert xs.max() == pytest.approx(10.0)
    assert digit_strokes("", 0, 0, 3) == []
    for bad in ("a", "1.5", "-", " "):
        with pytest.raises(ValueError):
            digit_strokes(bad, 0, 0, 3)


# --------------------------------------------------------------------------
# tone card
# --------------------------------------------------------------------------
def test_tone_card_matches_a_real_engraving_layer_for_layer():
    s = EngraveSettings(mode="tone", prep=PrepSettings(width_mm=40.0, auto_levels=False))
    # the card shows even steps of grey, so compare with a job that uses them
    # (natural and balanced thresholds depend on the picture, which a card has not got)
    s.tone.thresholds = "even"
    card = calibration_card(s)
    real = engrave(_gradient(), s)  # a gradient uses every band; "even" thresholds need no picture
    swatches = card.layers[:-1]
    assert len(swatches) == len(real.layers) == 5
    for a, b in zip(swatches, real.layers):
        assert a.name == b.name
        assert a.color == b.color
        assert a.mode == b.mode == "fill"
        assert a.meta == b.meta
    assert [l.color for l in swatches] == layer_colors(5)
    assert card.meta["thresholds"] == pytest.approx(real.meta["thresholds"])


def test_tone_card_geometry_and_page_size():
    s = EngraveSettings(mode="tone")
    card = calibration_card(s, swatch_mm=10.0, gap_mm=4.0)
    n = 5
    assert card.width_mm == pytest.approx(n * 10 + (n - 1) * 4 + 2 * 4)
    assert card.height_mm == pytest.approx(4 + 10 + 2 + LABEL_HEIGHT_MM + 4)
    for i, layer in enumerate(card.layers[:-1]):
        assert len(layer.subpaths) == 1
        sq = layer.subpaths[0]
        assert sq.closed and abs(sq.signed_area()) == pytest.approx(100.0)
        x0, y0, x1, y1 = sq.bbox()
        assert (x0, y0, x1, y1) == pytest.approx((4 + i * 14, 4, 14 + i * 14, 14))
    box = card.bbox()
    assert box[0] >= 4 - 1e-9 and box[2] <= card.width_mm - 4 + 1e-9  # margin all round
    assert box[3] <= card.height_mm - 4 + 1e-9
    assert card.problems() == []


def test_labels_layer_is_distinct_and_numbered_left_to_right():
    s = EngraveSettings(mode="tone")
    s.tone.levels = 4
    card = calibration_card(s)
    labels = card.layers[-1]
    assert labels.name == "Labels" and labels.mode == "line"
    assert labels.color not in {l.color for l in card.layers[:-1]}
    # one single digit under each of the 3 swatches, 3 mm tall, centred on it
    by_swatch = [[] for _ in range(3)]
    for sub in labels.subpaths:
        cx = sub.points[:, 0].mean()
        for k, sw in enumerate(card.layers[:-1]):
            x0, _y0, x1, _y1 = sw.subpaths[0].bbox()
            if x0 <= cx <= x1:
                by_swatch[k].append(sub)
    assert [len(g) for g in by_swatch] == [len(digit_strokes(str(k), 0, 0, 3)) for k in (1, 2, 3)]
    for k, group in enumerate(by_swatch):
        pts = np.vstack([g.points for g in group])
        sw = card.layers[k].subpaths[0].bbox()
        assert pts[:, 1].min() > sw[3]  # below the swatch
        assert pts[:, 1].max() - pts[:, 1].min() == pytest.approx(LABEL_HEIGHT_MM)
        # the 1.5 mm wide digit cell is centred; every digit here has a right-hand segment
        assert pts[:, 0].max() - 0.75 == pytest.approx((sw[0] + sw[2]) / 2)
        # the right digit: same segments as digit_strokes(str(k+1))
        want = sorted(round(float(s.length()), 6) for s in digit_strokes(str(k + 1), 0, 0, 3))
        assert sorted(round(float(s.length()), 6) for s in group) == want


def test_card_levels_and_explicit_thresholds_are_honoured():
    s = EngraveSettings(mode="tone")
    s.tone.levels = 3
    s.tone.thresholds = [0.2, 0.6]
    card = calibration_card(s)
    assert len(card.layers) == 3  # two swatches + labels
    assert card.meta["thresholds"] == [0.2, 0.6]
    # band 0 tone = 0.1 -> 90% dark; band 1 tone = 0.4 -> 60% dark (lightest layer first)
    assert card.layers[0].meta["tone"] == pytest.approx(0.4)
    assert card.layers[1].meta["tone"] == pytest.approx(0.1)
    assert card.layers[1].name.endswith("90% dark")


def test_balanced_thresholds_fall_back_to_even_steps():
    s = EngraveSettings(mode="tone")
    s.tone.thresholds = "balanced"
    card = calibration_card(s)
    assert card.meta["thresholds"] == pytest.approx([k / 6 for k in range(1, 6)])


# --------------------------------------------------------------------------
# hatch card
# --------------------------------------------------------------------------
def test_hatch_card_density_matches_each_layers_spacing_and_angle():
    s = EngraveSettings(mode="hatch", prep=PrepSettings(width_mm=40.0, auto_levels=False))
    s.hatch.angle_step_deg = 15
    s.hatch.crosshatch_levels = 1
    s.hatch.thresholds = "even"  # the card shows even steps of grey
    card = calibration_card(s, swatch_mm=12.0)
    real = engrave(_gradient(), s)
    swatches = card.layers[:-1]
    assert len(swatches) == len(real.layers)
    for a, b in zip(swatches, real.layers):
        assert a.name == b.name and a.color == b.color and a.mode == "line"
        assert a.meta == b.meta
    for layer in swatches:
        spacing = layer.meta["spacing_mm"]
        passes = 2 if layer.meta["crosshatch"] else 1
        # drawn length per area is passes / spacing (the swatch is 12 x 12 mm)
        assert _length(layer) / 144.0 == pytest.approx(passes / spacing, rel=0.05)
    spacings = [l.meta["spacing_mm"] for l in swatches]
    assert spacings == sorted(spacings, reverse=True)
    assert swatches[-1].meta["crosshatch"] is True and swatches[0].meta["crosshatch"] is False
    # every hatch line stays inside its own swatch
    for layer in swatches:
        x0, y0, x1, y1 = layer.bbox()
        assert x1 - x0 <= 12.0 + 1e-6 and y1 - y0 <= 12.0 + 1e-6


def test_hatch_card_lines_follow_the_angle():
    s = EngraveSettings(mode="hatch")
    s.hatch.angle_deg = 0.0
    s.hatch.angle_step_deg = 0.0
    card = calibration_card(s)
    for layer in card.layers[:-1]:
        for sub in layer.subpaths:
            assert sub.points[0, 1] == pytest.approx(sub.points[-1, 1])  # horizontal


# --------------------------------------------------------------------------
# refusals and export
# --------------------------------------------------------------------------
def test_outline_mode_has_no_card():
    with pytest.raises(ValueError, match="single layer"):
        calibration_card(EngraveSettings(mode="outline"))


def test_clean_mode_has_no_card():
    with pytest.raises(ValueError, match="grey levels"):
        calibration_card(EngraveSettings(mode="clean"))
    # clean is the default style, so default settings have no card either
    assert EngraveSettings().mode == "clean"
    with pytest.raises(ValueError, match="grey levels"):
        calibration_card(EngraveSettings())


def test_bad_sizes_and_settings_are_refused():
    s = EngraveSettings(mode="tone")
    with pytest.raises(ValueError):
        calibration_card(s, swatch_mm=0)
    with pytest.raises(ValueError):
        calibration_card(s, gap_mm=-1)
    s.tone.levels = 40
    with pytest.raises(ValueError):  # SettingsError is a ValueError
        calibration_card(s)


def test_card_with_maximum_levels_has_distinct_colours():
    s = EngraveSettings(mode="tone")
    s.tone.levels = 16
    card = calibration_card(s)
    colours = [l.color for l in card.layers]
    assert len(colours) == 16 and len(set(colours)) == 16


def test_card_exports_and_rereads(tmp_path):
    card = calibration_card(EngraveSettings(mode="tone"))
    export_document(card, tmp_path, "card", ExportSettings(formats=["svg"], sidecar=False))
    back = read_svg(tmp_path / "card.svg")
    assert (back.width_mm, back.height_mm) == pytest.approx((card.width_mm, card.height_mm), abs=0.01)
    assert len(back.non_empty_layers()) == len(card.layers)
    assert [l.color for l in back.non_empty_layers()] == [l.color for l in card.layers]
