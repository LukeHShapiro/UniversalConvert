"""Engraving jobs from start to finish: picture in, layered vector files out.

The window and the batch command both call these functions and nothing lower.

* :func:`engrave` turns a picture into a layered :class:`Document` in one of
  six modes (clean lines of the main subject, tone fills, hatch lines, outline
  strokes, a photo line drawing, flat regions).
* :func:`export_document` writes a document in the chosen vector formats, with
  optional per-layer files, a plain-text layer sheet and a preview picture.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
from scipy import ndimage

from . import clean as _clean
from . import filters
from . import hatch as _hatch
from . import linedraw as _linedraw
from . import logo as _logo
from .curves import fit_bezier
from .fileio import atomic_write_text
from .model import Color, Document, Layer, Subpath
from .palette import hex_color, layer_colors, lightburn_layer
from .prep import Prepared, prepare, prepare_rgb
from .settings import (
    BandSettings,
    EngraveSettings,
    ExportSettings,
    HatchSettings,
    OutlineSettings,
    SettingsError,
)
from .tone import (
    band_regions,
    band_tones,
    compute_thresholds,
    outline_color,
    outline_layer,
    threshold_contours,
    trace_tones,
)

#: Largest working picture, in pixels, that engrave() will build.
MAX_WORK_PIXELS = 150_000_000

#: Pixels per millimetre of the layer preview picture.
PREVIEW_PX_PER_MM = 10.0


# --------------------------------------------------------------------------
# hatch
# --------------------------------------------------------------------------
def band_hatch_params(settings: HatchSettings) -> list[tuple[float, float, bool]]:
    """(spacing_mm, angle_deg, crosshatch) for each engraved band, DARKEST
    first. With n = levels - 1 bands, band k has
    spacing = spacing_dark + (k / (n - 1)) * (spacing_light - spacing_dark)
    (spacing_dark when n == 1), angle = angle_deg + (n - 1 - k) * angle_step_deg
    (so the lightest band has the base angle), crosshatch = k < crosshatch_levels.
    """
    n = settings.levels - 1
    out: list[tuple[float, float, bool]] = []
    for k in range(n):
        if n == 1:
            spacing = settings.spacing_dark_mm
        else:
            spacing = settings.spacing_dark_mm + (k / (n - 1)) * (
                settings.spacing_light_mm - settings.spacing_dark_mm
            )
        angle = settings.angle_deg + (n - 1 - k) * settings.angle_step_deg
        out.append((float(spacing), float(angle), k < settings.crosshatch_levels))
    return out


def _percent_dark(tone: float) -> int:
    return int(round((1.0 - tone) * 100))


def _hatch_segments(
    contours: Sequence[Subpath], settings: HatchSettings, spacing: float, angle: float, cross: bool
) -> list[Subpath]:
    kwargs = dict(
        inset_mm=settings.inset_mm,
        min_segment_mm=settings.min_segment_mm,
    )
    segs = list(_hatch.hatch_region(contours, spacing, angle, **kwargs))
    if cross:
        segs += list(_hatch.hatch_region(contours, spacing, angle + 90.0, **kwargs))
    return segs


def _hatch_layer(
    i: int,
    n: int,
    band: int,
    tone: float,
    params: tuple[float, float, bool],
    stacking: str,
    color: Color,
    segments: list[Subpath],
) -> Layer:
    """One hatch layer; ``i`` = 1 for the lightest engraved band."""
    spacing, angle, cross = params
    return Layer(
        name=f"Hatch {i} of {n} - {_percent_dark(tone)}% dark",
        color=color,
        mode="line",
        subpaths=segments,
        meta={
            "kind": "hatch",
            "band": band,
            "band_tone": tone,
            "spacing_mm": spacing,
            "angle_deg": angle,
            "crosshatch": cross,
            "stacking": stacking,
        },
    )


def trace_hatch(prepared: Prepared, settings: HatchSettings, colors: Sequence[Color]) -> Document:
    """Hatch-layer document: one "line" Layer per engraved band, ordered
    LIGHTEST first (``colors`` in that order), built from
    tone.compute_thresholds, tone.threshold_contours, tone.band_regions and
    hatch.hatch_region with band_hatch_params. A crosshatched band gets a
    second hatch_region pass at angle + 90 in the same layer.

    Layer name "Hatch {i} of {n} - {p}% dark"; meta {"kind": "hatch",
    "band": k (0 = darkest), "band_tone": representative grey,
    "spacing_mm": ..., "angle_deg": ..., "crosshatch": bool, "stacking": ...}.
    No "tone" key: hatch lines themselves are burned fully dark.
    Document.meta {"mode": "hatch", "thresholds": [...], "levels": N}.
    When ``settings.outline`` is true, one more "line" Layer "Outlines" comes
    last (tone.outline_layer, from the same contours) in a colour no hatch
    layer uses, and Document.meta gains "outline": True.
    """
    thresholds = compute_thresholds(prepared.grey, settings)
    n = len(thresholds)
    if len(colors) < n:
        raise ValueError(f"{n} layers need {n} colours, got {len(colors)}")
    params = band_hatch_params(settings)
    if len(params) != n:
        raise ValueError(f"{n} thresholds do not match {len(params)} bands")
    contours = threshold_contours(prepared, thresholds, settings)
    regions = band_regions(contours, settings.stacking)
    tones = band_tones(thresholds)
    layers: list[Layer] = []
    for i in range(1, n + 1):
        band = n - i
        spacing, angle, cross = params[band]
        segs = _hatch_segments(regions[band], settings, spacing, angle, cross)
        layers.append(
            _hatch_layer(i, n, band, tones[band], params[band], settings.stacking, colors[i - 1], segs)
        )
    meta = {"mode": "hatch", "thresholds": list(thresholds), "levels": n + 1}
    if settings.outline:
        layers.append(outline_layer(contours, prepared, settings, outline_color([l.color for l in layers])))
        meta["outline"] = True
    return Document(
        width_mm=prepared.width_mm,
        height_mm=prepared.height_mm,
        layers=layers,
        meta=meta,
    )


# --------------------------------------------------------------------------
# outline
# --------------------------------------------------------------------------
def _ink_threshold(grey: np.ndarray, setting) -> float:
    if not isinstance(setting, str):
        return float(setting)
    lo, hi = float(grey.min()), float(grey.max())
    if hi - lo < 1e-6:
        return 0.5
    from skimage.filters import threshold_otsu

    value = float(threshold_otsu(np.asarray(grey, dtype=np.float64)))
    # Keep strictly inside the picture's range so both sides exist.
    return min(max(value, 1e-3), 1.0 - 1e-3)


def _clip_to_page(sub: Subpath, width_mm: float, height_mm: float) -> Subpath:
    np.clip(sub.points[:, 0], 0.0, width_mm, out=sub.points[:, 0])
    np.clip(sub.points[:, 1], 0.0, height_mm, out=sub.points[:, 1])
    return sub


def _curve_fit(sub: Subpath, tolerance: float, width_mm: float, height_mm: float) -> Subpath:
    if sub.curved or len(sub.points) < 3 or tolerance <= 0:
        return sub
    fitted = fit_bezier(sub.points, tolerance, closed=sub.closed)
    return _clip_to_page(fitted, width_mm, height_mm)


def _centerline_paths(prepared: Prepared, settings: OutlineSettings, threshold: float) -> list[Subpath]:
    from .centerline import trace_centerlines

    ppm = prepared.px_per_mm
    grey = np.asarray(prepared.grey, dtype=np.float32)
    if settings.smooth_mm > 0:
        grey = ndimage.gaussian_filter(grey, settings.smooth_mm * ppm, mode="nearest")
    ink = grey < threshold
    min_px = settings.min_area_mm2 * ppm * ppm
    if min_px > 1 and ink.any():
        labels, count = ndimage.label(ink, structure=np.ones((3, 3), dtype=bool))
        sizes = ndimage.sum(ink, labels, index=np.arange(1, count + 1))
        keep = np.concatenate([[False], sizes >= min_px])
        ink = keep[labels]
    return list(
        trace_centerlines(
            ink, ppm, min_length_mm=settings.min_length_mm, simplify_mm=settings.simplify_mm
        )
    )


def trace_outline(prepared: Prepared, settings: OutlineSettings, color: Color = (0, 0, 0)) -> Document:
    """Outline document with a single "line" Layer named "Outline" (or
    "Centre lines").

    The ink/paper threshold is ``settings.threshold``, or Otsu's method
    (skimage.filters.threshold_otsu) when "auto"; a flat image uses 0.5.
    Outline: tone.threshold_contours at that one threshold (ink is the dark
    side), each contour through curves.fit_bezier when ``settings.curves``.
    Centre-line: smooth by ``smooth_mm``, threshold, drop ink specks below
    ``min_area_mm2``, then centerline.trace_centerlines; with ``curves`` each
    path through curves.fit_bezier.
    Document.meta {"mode": "outline", "threshold": value, "centerline": bool}.
    """
    threshold = _ink_threshold(prepared.grey, settings.threshold)
    w, h = prepared.width_mm, prepared.height_mm
    fit_tol = settings.simplify_mm * 0.5 if settings.curves else 0.0
    if settings.centerline:
        paths = _centerline_paths(prepared, settings, threshold)
        subs = [_curve_fit(s, fit_tol, w, h) for s in paths]
        name = "Centre lines"
    else:
        band = BandSettings(
            smoothing="blur",  # line art keeps its corners; no photo clean-up
            min_feature_mm=0.0,
            smooth_mm=settings.smooth_mm,
            resolution=settings.resolution,
            min_area_mm2=settings.min_area_mm2,
            simplify_mm=settings.simplify_mm,
        )
        contours = threshold_contours(prepared, [threshold], band)[0]
        subs = [_curve_fit(s, fit_tol, w, h) for s in contours]
        name = "Outline"
    layer = Layer(
        name=name,
        color=color,
        mode="line",
        subpaths=subs,
        meta={"kind": "outline", "threshold": threshold, "centerline": bool(settings.centerline)},
    )
    return Document(
        width_mm=w,
        height_mm=h,
        layers=[layer],
        meta={"mode": "outline", "threshold": threshold, "centerline": bool(settings.centerline)},
    )


# --------------------------------------------------------------------------
# the whole job
# --------------------------------------------------------------------------
def _mode_resolution(settings: EngraveSettings) -> float:
    if settings.mode == "clean":
        return settings.clean.resolution
    if settings.mode == "tone":
        return settings.tone.resolution
    if settings.mode == "hatch":
        return settings.hatch.resolution
    if settings.mode == "lines":
        return settings.lines.resolution
    if settings.mode == "regions":
        return settings.regions.resolution
    return settings.outline.resolution


def _distinct_colors(doc: Document) -> None:
    """Make sure no two layers of ``doc`` share a colour: a layer that repeats
    an earlier one's colour gets the next palette colour nobody uses."""
    pool = [tuple(c) for c in layer_colors(len(doc.layers) + 1)]
    taken = {tuple(layer.color) for layer in doc.layers}
    seen: set[tuple] = set()
    for layer in doc.layers:
        color = tuple(layer.color)
        if color in seen:
            color = next(c for c in pool if c not in taken)
            taken.add(color)
            layer.color = color
        seen.add(color)


def _trace_regions(prepared: Prepared, settings: EngraveSettings) -> Document:
    """Flatten the picture into patches (filters.flatten_regions), then trace
    the flat result as tone layers."""
    r = settings.regions
    flat = filters.flatten_regions(prepared.grey, r.region_mm * prepared.px_per_mm, r.merge)
    flat_prepared = dataclasses.replace(prepared, grey=flat)
    doc = trace_tones(flat_prepared, r, layer_colors(r.levels - 1))
    doc.meta["mode"] = "regions"
    return doc


def engrave(image: Image.Image, settings: EngraveSettings, title: str = "") -> Document:
    """Validate ``settings``, prepare the picture at the resolution of the
    chosen mode, and trace it in that mode with palette.layer_colors.

    "clean" (the default) draws the main subject only, as its outline, the
    outlines of its features and its main lines, with no shading (see
    clean.py); its line layers have no darkness figure. "tone" splits the
    picture by brightness, except a logo (flat artwork on a plain background;
    ToneSettings.picture says, or "auto" looks), which is traced from its own
    pixels and split by how strongly each colour should burn (see logo.py).
    "regions" flattens the
    picture into patches first and traces those as tone
    layers (Document.meta["mode"] is "regions"); "lines" draws the picture's
    edges as strokes, and when the document has several layers each gets its
    own colour.

    The "sketch" style makes a picture, not a layered drawing, so it is not
    traced here: use sketch.make_sketch. Asking for it raises SettingsError."""
    settings.validate()
    if settings.mode == "sketch":
        raise SettingsError(
            "the sketch style makes a picture, not a layered drawing; it has no layers to trace"
        )
    if settings.mode == "tone" and _logo.is_logo(image, settings.tone):
        # flat artwork: traced from the picture's own pixels, before the picture is
        # prepared at the page resolution
        doc = _logo.trace_logo(image, settings.prep, settings.tone)
        doc.title = title
        return doc
    ppm = _mode_resolution(settings)
    from .prep import page_size_mm

    wmm, hmm = page_size_mm(image.width, image.height, settings.prep)
    if wmm * ppm * hmm * ppm > MAX_WORK_PIXELS:
        raise SettingsError(
            f"a {wmm:.0f} x {hmm:.0f} mm page at {ppm:g} pixels per millimetre is too large "
            "to trace; lower the resolution or the page size"
        )
    prepared = prepare(image, settings.prep, ppm)
    if settings.mode == "clean":
        # Lightest-first palette: the darkest colour (black) draws the outline.
        rgb = prepare_rgb(image, settings.prep, ppm)
        doc = _clean.trace_clean(prepared, settings.clean, rgb, layer_colors(3))
    elif settings.mode == "tone":
        colors = layer_colors(settings.tone.levels - 1)
        doc = trace_tones(prepared, settings.tone, colors)
    elif settings.mode == "hatch":
        colors = layer_colors(settings.hatch.levels - 1)
        doc = trace_hatch(prepared, settings.hatch, colors)
    elif settings.mode == "regions":
        doc = _trace_regions(prepared, settings)
    elif settings.mode == "lines":
        # Lightest-first palette: the darkest colour (black) draws the lines.
        shadow_color, line_color = layer_colors(2)
        rgb = prepare_rgb(image, settings.prep, ppm)
        doc = _linedraw.trace_line_drawing(
            prepared, settings.lines, color=line_color, shadow_color=shadow_color, rgb=rgb
        )
        _distinct_colors(doc)
    else:
        doc = trace_outline(prepared, settings.outline, layer_colors(1)[0])
    doc.title = title
    return doc


# --------------------------------------------------------------------------
# writing files
# --------------------------------------------------------------------------
def resolve_output(path: str | os.PathLike, policy: str) -> Path | None:
    """Where to really write: "overwrite" -> the path; "skip" -> None if it
    exists; "rename" -> the path if free, else "name (2).ext", "name (3).ext"..."""
    target = Path(path)
    if policy == "overwrite":
        return target
    if policy == "skip":
        return None if target.exists() else target
    if policy == "rename":
        if not target.exists():
            return target
        n = 2
        while True:
            candidate = target.with_name(f"{target.stem} ({n}){target.suffix}")
            if not candidate.exists():
                return candidate
            n += 1
    raise ValueError(f"overwrite policy must be 'rename', 'overwrite' or 'skip', got {policy!r}")


def _layer_row_facts(layer: Layer) -> tuple[str, str, str]:
    """(percent darkness, spacing, angle) texts, "-" where not relevant."""
    tone = layer.meta.get("tone", layer.meta.get("band_tone"))
    dark = f"{_percent_dark(float(tone))}%" if tone is not None else "-"
    spacing = layer.meta.get("spacing_mm")
    angle = layer.meta.get("angle_deg")
    sp = f"{spacing:.3g} mm" if spacing is not None else "-"
    if angle is not None:
        an = f"{angle:g} deg" + (" + 90 deg" if layer.meta.get("crosshatch") else "")
    else:
        an = "-"
    return dark, sp, an


def layer_sheet(doc: Document, source_name: str = "") -> str:
    """Plain-text sheet to keep beside an exported file: the source name, page
    size in inches and millimetres, then one row per non-empty layer in
    engraving order with its number, name, colour as #rrggbb, LightBurn layer
    number when the colour is one of LightBurn's (palette.lightburn_layer),
    Fill or Line, percent darkness, hatch spacing and angle where relevant,
    and node count. Ends with one line reminding the reader that speed and
    power are set per colour in the laser software."""
    lines: list[str] = []
    if source_name:
        lines.append(f"Source: {source_name}")
    lines.append(
        f"Page: {doc.width_mm / 25.4:.2f} x {doc.height_mm / 25.4:.2f} in "
        f"({doc.width_mm:.1f} x {doc.height_mm:.1f} mm)"
    )
    layers = doc.non_empty_layers()
    lines.append(f"Layers: {len(layers)} (lightest first)")
    lines.append("")
    header = ["No", "Name", "Colour", "LightBurn", "Type", "Dark", "Spacing", "Angle", "Nodes"]
    rows: list[list[str]] = []
    for number, layer in enumerate(layers, start=1):
        lb = lightburn_layer(layer.color)
        dark, spacing, angle = _layer_row_facts(layer)
        rows.append([
            f"{number:02d}",
            layer.name,
            hex_color(layer.color),
            lb if lb is not None else "-",
            "Fill" if layer.mode == "fill" else "Line",
            dark,
            spacing,
            angle,
            str(layer.node_count),
        ])
    widths = [max(len(header[c]), *(len(r[c]) for r in rows)) if rows else len(header[c]) for c in range(len(header))]
    def fmt(row: list[str]) -> str:
        return "  ".join(cell.ljust(widths[c]) for c, cell in enumerate(row)).rstrip()
    lines.append(fmt(header))
    lines.append(fmt(["-" * w for w in widths]))
    lines.extend(fmt(r) for r in rows)
    lines.append("")
    lines.append("Speed and power are set per colour in the laser software, not in these files.")
    return "\n".join(lines) + "\n"


def _write_one(doc: Document, path: Path, fmt: str, settings: ExportSettings, distinct_colors: bool) -> Path:
    if fmt == "svg":
        from .export.svg import write_svg

        return write_svg(
            doc, path, stroke_mm=settings.stroke_mm, precision=settings.precision,
            fill_style=settings.svg_fill_style, distinct_colors=distinct_colors,
        )
    if fmt == "dxf":
        from .export.dxf import write_dxf

        return write_dxf(
            doc, path, curves=settings.dxf_curves, flatten_mm=settings.flatten_mm,
            distinct_colors=distinct_colors,
        )
    if fmt == "pdf":
        from .export.pdf import write_pdf

        return write_pdf(
            doc, path, stroke_mm=settings.stroke_mm, precision=settings.precision,
            distinct_colors=distinct_colors,
        )
    raise ValueError(f"unknown vector format {fmt!r}")


def export_document(
    doc: Document,
    out_dir: str | os.PathLike,
    stem: str,
    settings: ExportSettings,
    *,
    distinct_colors: bool = True,
    source_name: str = "",
) -> list[Path]:
    """Write ``doc`` in every format in ``settings.formats`` as
    ``{stem}.{ext}`` in ``out_dir`` (created if needed), honouring
    ``settings.overwrite`` through resolve_output, and return the files
    actually written, main files first.

    Also, when asked: one file per non-empty layer in each format, named
    ``{stem}.layer{NN}.{ext}`` (NN from 01, lightest first) on the same page
    size so they line up; ``{stem}.layers.txt`` (layer_sheet); and
    ``{stem}.preview.png`` (rasterize.render_tone at 10 px/mm).
    """
    settings.validate()
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    main: list[Path] = []
    extra: list[Path] = []
    formats = list(dict.fromkeys(settings.formats))

    for fmt in formats:
        target = resolve_output(folder / f"{stem}.{fmt}", settings.overwrite)
        if target is not None:
            main.append(_write_one(doc, target, fmt, settings, distinct_colors))

    if settings.split_layers:
        for number, layer in enumerate(doc.non_empty_layers(), start=1):
            single = doc.with_layers([layer])
            for fmt in formats:
                target = resolve_output(folder / f"{stem}.layer{number:02d}.{fmt}", settings.overwrite)
                if target is not None:
                    extra.append(_write_one(single, target, fmt, settings, distinct_colors))

    if settings.sidecar:
        target = resolve_output(folder / f"{stem}.layers.txt", settings.overwrite)
        if target is not None:
            extra.append(atomic_write_text(target, layer_sheet(doc, source_name)))

    if settings.preview_png:
        from .raster_io import save_image
        from .rasterize import render_tone, to_image

        target = resolve_output(folder / f"{stem}.preview.png", settings.overwrite)
        if target is not None:
            preview = to_image(render_tone(doc, PREVIEW_PX_PER_MM, stroke_mm=settings.stroke_mm))
            extra.append(save_image(preview, target, format="png"))

    return main + extra
