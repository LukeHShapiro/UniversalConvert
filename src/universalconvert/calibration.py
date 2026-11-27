"""Calibration card: one small swatch per layer, for finding the right speed
and power on a scrap of the real material.

The card is made with the same thresholds, colours, layer order, names and
metadata an engraving with the same settings would have, so what is learned on
the card carries straight over to the real job.
"""

from __future__ import annotations

import numpy as np

from .hatch import hatch_region
from .model import Document, Layer, Subpath
from .palette import LIGHTBURN_LAYERS, layer_colors
from .settings import EngraveSettings
from .tone import band_tones

# Segments of a seven-segment digit: a top, b upper right, c lower right,
# d bottom, e lower left, f upper left, g middle.
_DIGIT_SEGMENTS = {
    "0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc",
    "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg",
}

#: Height of the number labels under the swatches.
LABEL_HEIGHT_MM = 3.0


def digit_strokes(text: str, x_mm: float, y_mm: float, height_mm: float) -> list[Subpath]:
    """Open polyline strokes drawing ``text`` (digits 0-9 only) in a simple
    seven-segment style, left edge at ``x_mm``, top at ``y_mm``, each digit
    ``height_mm`` tall and half as wide, with a gap of a quarter height
    between digits. Raises ValueError for any other character."""
    for ch in text:
        if ch not in _DIGIT_SEGMENTS:
            raise ValueError(f"only the digits 0-9 can be drawn, got {ch!r}")
    h = float(height_mm)
    w = h / 2.0
    pitch = w + h / 4.0
    out: list[Subpath] = []
    for index, ch in enumerate(text):
        x0 = x_mm + index * pitch
        x1 = x0 + w
        top, mid, bot = y_mm, y_mm + h / 2.0, y_mm + h
        ends = {
            "a": ((x0, top), (x1, top)),
            "b": ((x1, top), (x1, mid)),
            "c": ((x1, mid), (x1, bot)),
            "d": ((x0, bot), (x1, bot)),
            "e": ((x0, mid), (x0, bot)),
            "f": ((x0, top), (x0, mid)),
            "g": ((x0, mid), (x1, mid)),
        }
        for seg in _DIGIT_SEGMENTS[ch]:
            out.append(Subpath(np.array(ends[seg], dtype=np.float64), closed=False, curved=False))
    return out


def _label_width(text: str, height_mm: float) -> float:
    w = height_mm / 2.0
    return len(text) * w + (len(text) - 1) * height_mm / 4.0


def _square(x: float, y: float, size: float) -> Subpath:
    pts = [(x, y), (x + size, y), (x + size, y + size), (x, y + size)]
    return Subpath(np.array(pts, dtype=np.float64), closed=True, curved=False)


def calibration_card(settings: EngraveSettings, swatch_mm: float = 12.0, gap_mm: float = 3.0) -> Document:
    """A row of square swatches, one per engraved layer, LIGHTEST first (left),
    in exactly the colours and layer order an engraving made with ``settings``
    would have (palette.layer_colors), so settings found on the card carry
    straight over to the real job.

    mode "tone": each swatch is a filled square in its own "fill" layer, with
    the same layer names and meta as tone.trace_tones would give.
    mode "hatch": each swatch is the square hatched with that band's spacing,
    angle and crosshatch (pipeline.band_hatch_params, hatch.hatch_region) in
    its own "line" layer, named and described as pipeline.trace_hatch would.
    mode "outline": raises ValueError (an outline has a single layer).
    mode "clean": raises ValueError (clean lines have no grey levels).
    Other modes ("lines", "regions") are not cards either; they use the
    settings of the hatch style.

    Under each swatch its number (1 = lightest) is drawn with digit_strokes,
    3 mm tall, on one extra "line" layer named "Labels" whose colour differs
    from every swatch colour. The page fits the card with a ``gap_mm`` margin
    all round.
    """
    from .pipeline import _hatch_layer, _percent_dark, band_hatch_params

    settings.validate()
    if settings.mode == "outline":
        raise ValueError("an outline has a single layer, so it needs no calibration card")
    if settings.mode == "clean":
        raise ValueError(
            "clean lines have no grey levels, so there is nothing to calibrate; "
            "choose the tone or hatch style for a calibration card"
        )
    if not (swatch_mm > 0 and gap_mm > 0):
        raise ValueError("swatch_mm and gap_mm must be positive")
    band = settings.tone if settings.mode == "tone" else settings.hatch
    levels = band.levels
    n = levels - 1
    if isinstance(band.thresholds, str):
        # No picture to take quantiles from: "balanced" falls back to even steps.
        thresholds = [k / levels for k in range(1, levels)]
    else:
        thresholds = [float(v) for v in band.thresholds]
    tones = band_tones(thresholds)
    colors = layer_colors(n)
    params = band_hatch_params(settings.hatch) if settings.mode == "hatch" else []

    label_gap = gap_mm * 0.5
    width = n * swatch_mm + (n - 1) * gap_mm + 2 * gap_mm
    height = gap_mm + swatch_mm + label_gap + LABEL_HEIGHT_MM + gap_mm

    layers: list[Layer] = []
    labels: list[Subpath] = []
    for i in range(1, n + 1):
        band_index = n - i
        x = gap_mm + (i - 1) * (swatch_mm + gap_mm)
        y = gap_mm
        square = _square(x, y, swatch_mm)
        tone = tones[band_index]
        if settings.mode == "tone":
            layers.append(Layer(
                name=f"Tone {i} of {n} - {_percent_dark(tone)}% dark",
                color=colors[i - 1],
                mode="fill",
                subpaths=[square],
                meta={"kind": "tone", "band": band_index, "tone": tone, "stacking": band.stacking},
            ))
        else:
            spacing, angle, cross = params[band_index]
            kw = dict(inset_mm=settings.hatch.inset_mm, min_segment_mm=settings.hatch.min_segment_mm)
            segs = list(hatch_region([square], spacing, angle, **kw))
            if cross:
                segs += list(hatch_region([square], spacing, angle + 90.0, **kw))
            layers.append(_hatch_layer(i, n, band_index, tone, params[band_index],
                                       band.stacking, colors[i - 1], segs))
        text = str(i)
        lx = x + (swatch_mm - _label_width(text, LABEL_HEIGHT_MM)) / 2.0
        labels.extend(digit_strokes(text, lx, y + swatch_mm + label_gap, LABEL_HEIGHT_MM))

    used = set(colors)
    label_color = next(c for c in LIGHTBURN_LAYERS.values() if c not in used)
    layers.append(Layer(name="Labels", color=label_color, mode="line", subpaths=labels,
                        meta={"kind": "labels"}))
    return Document(
        width_mm=width,
        height_mm=height,
        layers=layers,
        title="Calibration card",
        meta={"mode": settings.mode, "thresholds": list(thresholds), "levels": levels, "card": True},
    )
