"""Sketch: the photo as a soft pencil-like picture.

This is the neural edge finder's own picture of the photo (how strongly each
pixel belongs to a line), shown as dark lines on white paper, before any line
tracing. Unlike every other engraving style it is a greyscale image, not a
layered drawing: the laser software engraves it as an image, and speed and
power are set for the whole picture.

How it is made:

1. The photo is prepared like for any style (crop, rotation, flips,
   brightness and so on, from PrepSettings) and sized so its shorter side is
   ``SketchSettings.short_side_px`` pixels (600 by default, so a 4:3 photo is worked at 800 x 600). That working
   size sets the look: the network draws lines a few pixels wide, so a
   smaller working picture gives bolder, softer lines.
2. ``neural.edge_strength(rgb, "fast")`` reads it once.
3. The result is enlarged smoothly to the page size at
   ``SketchSettings.resolution`` pixels per millimetre and written as
   white (255) where there is no line down to black (0) on the strongest
   lines. ``PrepSettings.invert`` gives white lines on black instead.

Without the neural edge finder (model file or onnxruntime missing) a simpler
sketch is made from how quickly the grey changes at each pixel, and
``Sketch.meta["engine_note"]`` says so in a plain sentence.

``write_sketch`` saves the picture as ``<name>.png`` with its physical size
recorded, so laser software imports it at the page size.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from . import neural
from .prep import page_size_mm, prepare, prepare_rgb
from .settings import EngraveSettings, ExportSettings, SettingsError

#: Largest picture, in pixels, that will be written.
MAX_PIXELS = 150_000_000
#: Longest side, in pixels, of the picture the network is shown.
_MAX_WORK_LONG_SIDE_PX = 4000
_FALLBACK_SIGMA_PX = 1.2
_FALLBACK_QUANTILE = 0.995


@dataclass
class Sketch:
    """A finished sketch: ``image`` is mode "L" (white paper, dark lines)."""

    image: Image.Image
    width_mm: float
    height_mm: float
    meta: dict = field(default_factory=dict)

    @property
    def dpi(self) -> float:
        return self.image.width / self.width_mm * 25.4


def _simple_strength(grey: np.ndarray) -> np.ndarray:
    """Line strength without the network: how fast the grey changes."""
    g = ndimage.gaussian_filter(np.asarray(grey, dtype=np.float32), _FALLBACK_SIGMA_PX)
    mag = np.hypot(ndimage.sobel(g, axis=1), ndimage.sobel(g, axis=0))
    top = float(np.quantile(mag, _FALLBACK_QUANTILE)) if mag.size else 0.0
    if top <= 1e-6:
        return np.zeros(mag.shape, dtype=np.float32)
    return np.clip(mag / top, 0.0, 1.0).astype(np.float32) ** 0.8


def make_sketch(image: Image.Image, settings: EngraveSettings) -> Sketch:
    """The sketch of ``image`` for these settings (only ``settings.prep`` and
    ``settings.sketch`` are used)."""
    sk = settings.sketch
    sk.validate()
    wmm, hmm = page_size_mm(image.width, image.height, settings.prep)
    out_w, out_h = max(1, int(round(wmm * sk.resolution))), max(1, int(round(hmm * sk.resolution)))
    if out_w * out_h > MAX_PIXELS:
        raise SettingsError(
            f"a {wmm:.0f} x {hmm:.0f} mm page at {sk.resolution:g} pixels per millimetre is too large "
            "for a sketch; lower the resolution or the page size"
        )
    # The picture's own tones are kept for the network; inverting applies to
    # the finished sketch, not to what the network is shown.
    prep = dataclasses.replace(settings.prep, invert=False)
    # the shorter side sets the look; a very long, thin picture is capped so it stays workable
    work_ppm = min(sk.short_side_px / min(wmm, hmm), _MAX_WORK_LONG_SIDE_PX / max(wmm, hmm))
    meta: dict = {"mode": "sketch"}
    reason = neural.unavailable_reason()
    if reason is None:
        rgb = prepare_rgb(image, prep, work_ppm)
        try:
            strength = neural.edge_strength(rgb, "fast")
            meta["engine"] = "neural"
        except RuntimeError as exc:
            reason = str(exc)
    if reason is not None:
        strength = _simple_strength(prepare(image, prep, work_ppm).grey)
        meta["engine"] = "classic"
        meta["engine_note"] = f"{reason} A simpler sketch was made instead."
    paper = 1.0 - np.clip(np.asarray(strength, dtype=np.float32), 0.0, 1.0)
    if settings.prep.invert:
        paper = 1.0 - paper
    small = Image.fromarray((paper * 255.0 + 0.5).astype(np.uint8), "L")
    big = small if small.size == (out_w, out_h) else small.resize((out_w, out_h), Image.Resampling.BICUBIC)
    return Sketch(big, wmm, hmm, meta)


def write_sketch(sketch: Sketch, folder: str | Path, stem: str, export: ExportSettings) -> list[Path]:
    """Save the sketch as ``<folder>/<stem>.png`` (following
    ``export.overwrite``: a free name, replace, or skip). Returns the paths
    written: one, or none when skipped."""
    from .pipeline import resolve_output

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    target = resolve_output(folder / f"{stem}.png", export.overwrite)
    if target is None:
        return []
    part = target.with_name(target.name + ".part")
    dpi = sketch.dpi
    sketch.image.save(part, format="PNG", dpi=(dpi, dpi), optimize=False)
    part.replace(target)
    return [target]
