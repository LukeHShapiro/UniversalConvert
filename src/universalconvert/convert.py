"""General file conversion: one file in, one or more files out.

CONTRACT (to be implemented; signatures are fixed, helpers may be added)

Inputs are classified by extension into four kinds: "image" (every
raster_io.READ_EXTENSIONS["image"] type), "pdf", "svg" and "dxf".
Targets are the names in TARGETS. What each kind can become, and how:

  image -> png jpeg webp bmp tiff gif avif ico : raster_io.save_image
  image -> pdf                                  : raster_io.images_to_pdf
  image -> svg dxf                              : pipeline.engrave + exporter
                                                  (``options.engrave``, default
                                                  tone layers)
  pdf   -> png jpeg webp bmp tiff gif avif ico : each page rendered at
                                                  ``options.dpi``
  pdf   -> svg dxf                              : each page rendered, then
                                                  engraved as an image
  svg   -> png jpeg webp bmp tiff gif avif ico : raster_io.render_svg at
                                                  ``options.dpi``
  svg   -> pdf dxf                              : importers.svg_in.read_svg,
                                                  then the vector exporter
                                                  (geometry stays vector)
  dxf   -> svg pdf                              : importers.dxf_in.read_dxf,
                                                  then the vector exporter
  dxf   -> png jpeg webp bmp tiff gif avif ico : read_dxf, then
                                                  rasterize.render_colors at
                                                  ``options.dpi``

A file is never converted to its own format (jpg and jpeg are the same
format; tif and tiff likewise).

Naming: outputs go to ``out_dir`` (default: beside the source) as
``{source stem}.{ext}``. A multi-page or multi-frame source converted with
``frames="all"`` to a single-image format gives ``{stem}-{NNN}.{ext}`` (NNN
from 001); with ``frames="first"`` only the first page/frame is converted.
image -> pdf with ``frames="all"`` puts every frame in one PDF.
Existing files are handled by pipeline.resolve_output with
``options.overwrite``; when the policy is "skip" and nothing was written the
result has ``skipped=True``.

Resizing (raster outputs only), applied in this order: ``scale`` multiplies
both sides; then ``max_width_px`` / ``max_height_px`` shrink to fit, keeping
the aspect ratio and never enlarging. ``grey`` converts raster output to
greyscale.

Vector imports pass ``distinct_colors=False`` to exporters. Anything a reader
could not convert (text, images, assumed units...) is reported as plain
sentences in ``ConvertResult.warnings``, e.g. "3 text objects were not
converted" or "The DXF did not state its units; millimetres were assumed".
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from PIL import Image

from . import raster_io
from .settings import EngraveSettings, ExportSettings

#: Every output format name, in menu order.
TARGETS = ("png", "jpeg", "webp", "bmp", "tiff", "gif", "avif", "ico", "pdf", "svg", "dxf")

_RASTER_TARGETS = ("png", "jpeg", "webp", "bmp", "tiff", "gif", "avif", "ico")
_VECTOR_TARGETS = ("svg", "dxf")
_TARGET_ALIASES = {"jpg": "jpeg", "tif": "tiff"}
_OWN_FORMAT = {".jpg": "jpeg", ".jpeg": "jpeg", ".tif": "tiff", ".tiff": "tiff"}
_UNIT_WORDS = {"mm": "millimetres", "cm": "centimetres", "m": "metres", "in": "inches", "ft": "feet"}
_OVERWRITE = ("rename", "overwrite", "skip")


class ConvertError(Exception):
    """A conversion could not be done. The message is fit to show a user."""


@dataclass
class ConvertOptions:
    quality: int = 90
    lossless: bool = False
    #: Render resolution for pdf, svg and dxf sources going to raster output,
    #: and the dpi stored in raster files / used for image -> pdf page size.
    dpi: float = 300.0
    scale: float | None = None
    max_width_px: int | None = None
    max_height_px: int | None = None
    grey: bool = False
    background: tuple[int, int, int] = (255, 255, 255)
    frames: str = "first"            # "first" or "all"
    overwrite: str = "rename"        # "rename", "overwrite" or "skip"
    dxf_unit: str = "mm"             # assumed when a DXF does not state its units
    #: Settings used when a picture is turned into svg or dxf.
    engrave: EngraveSettings = field(default_factory=EngraveSettings)


@dataclass
class ConvertResult:
    source: Path
    target: str
    outputs: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    skipped: bool = False


# --------------------------------------------------------------------------
# classification
# --------------------------------------------------------------------------
def input_kind(path: str | os.PathLike) -> str | None:
    """"image", "pdf", "svg", "dxf", or None when the extension is unsupported."""
    if Path(path).suffix.lower() == ".dxf":
        return "dxf"
    return raster_io.kind_of(path)


def targets_for_kind(kind: str | None, own_format: str | None = None) -> list[str]:
    """The targets a kind of file can become, in menu order, without
    ``own_format`` (a file is never converted to its own format)."""
    if kind == "image":
        allowed = TARGETS
    elif kind == "pdf":
        allowed = _RASTER_TARGETS + ("svg", "dxf")
    elif kind == "svg":
        allowed = _RASTER_TARGETS + ("pdf", "dxf")
    elif kind == "dxf":
        allowed = _RASTER_TARGETS + ("svg", "pdf")
    else:
        return []
    return [t for t in TARGETS if t in allowed and t != own_format]


def _own_format(path: Path) -> str:
    ext = path.suffix.lower()
    return _OWN_FORMAT.get(ext, ext.lstrip("."))


def targets_for(path: str | os.PathLike) -> list[str]:
    """The TARGETS this file can be converted to, in menu order; [] if the
    file type is unsupported."""
    p = Path(path)
    kind = input_kind(p)
    return targets_for_kind(kind, _own_format(p))


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _plain(exc: BaseException) -> str:
    text = str(exc).strip() or exc.__class__.__name__
    return text


def _check_options(options: ConvertOptions) -> None:
    if options.frames not in ("first", "all"):
        raise ConvertError(f"frames must be 'first' or 'all', not {options.frames!r}.")
    if options.overwrite not in _OVERWRITE:
        raise ConvertError(f"overwrite must be 'rename', 'overwrite' or 'skip', not {options.overwrite!r}.")
    if not (options.dpi and options.dpi > 0):
        raise ConvertError(f"The resolution (dpi) must be positive, not {options.dpi!r}.")
    if options.scale is not None and not options.scale > 0:
        raise ConvertError(f"The scale must be positive, not {options.scale!r}.")
    for name in ("max_width_px", "max_height_px"):
        value = getattr(options, name)
        if value is not None and not value > 0:
            raise ConvertError(f"{name.replace('_', ' ')} must be positive, not {value!r}.")
    if options.dxf_unit not in _UNIT_WORDS:
        raise ConvertError(f"The DXF unit must be one of {', '.join(_UNIT_WORDS)}, not {options.dxf_unit!r}.")


def _resized(image: Image.Image, options: ConvertOptions) -> Image.Image:
    w, h = image.size
    nw, nh = float(w), float(h)
    if options.scale is not None:
        nw, nh = nw * options.scale, nh * options.scale
    factor = 1.0
    if options.max_width_px is not None:
        factor = min(factor, options.max_width_px / nw)
    if options.max_height_px is not None:
        factor = min(factor, options.max_height_px / nh)
    nw, nh = max(1, int(round(nw * factor))), max(1, int(round(nh * factor)))
    if (nw, nh) != (w, h):
        image = image.resize((nw, nh), Image.Resampling.LANCZOS)
    return image


def _finish_raster(image: Image.Image, options: ConvertOptions) -> Image.Image:
    image = _resized(image, options)
    if options.grey:
        has_alpha = image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info
        image = image.convert("LA" if has_alpha else "L")
    return image


def _skipped_sentences(skipped: dict) -> list[str]:
    out = []
    for kind, count in skipped.items():
        noun = str(kind)
        if count == 1:
            out.append(f"1 {noun} object was not converted")
        else:
            out.append(f"{count} {noun} objects were not converted")
    return out


def _vector_export_settings(options: ConvertOptions, fmt: str) -> ExportSettings:
    base = options.engrave.export
    return dataclasses.replace(
        base,
        formats=[fmt],
        split_layers=False,
        sidecar=False,
        preview_png=False,
        overwrite=options.overwrite,
    )


def _frame_stem(stem: str, index: int, count: int, options: ConvertOptions) -> str:
    if options.frames == "all" and count > 1:
        return f"{stem}-{index + 1:03d}"
    return stem


def _load_frames(src: Path, options: ConvertOptions):
    """Yield (index, count, LoadedImage) for the frames to convert."""
    count = raster_io.frame_count(src)
    wanted = range(count) if options.frames == "all" else range(1)
    for i in wanted:
        yield i, count, raster_io.load_image(src, frame=i, render_dpi=options.dpi)


def _write_raster(img: Image.Image, base: Path, target: str, options: ConvertOptions) -> Path | None:
    from .pipeline import resolve_output

    path = resolve_output(base.with_name(base.name + raster_io.WRITE_FORMATS[target]), options.overwrite)
    if path is None:
        return None
    return raster_io.save_image(
        img, path, format=target, quality=options.quality, lossless=options.lossless,
        dpi=options.dpi, background=options.background,
    )


def _to_raster(src: Path, kind: str, target: str, out_dir: Path, options: ConvertOptions, result: ConvertResult) -> None:
    stem = src.stem
    if kind == "dxf":
        from .importers.dxf_in import read_dxf
        from .rasterize import raster_size, render_colors, to_image

        doc = read_dxf(src, default_unit=options.dxf_unit)
        _vector_warnings(doc, result)
        ppm = options.dpi / 25.4
        w, h = raster_size(doc.width_mm, doc.height_mm, ppm)
        if w * h > raster_io.MAX_PIXELS:
            raise ConvertError(
                f"At {options.dpi:g} dpi the drawing would be {w} x {h} pixels, which is too large. "
                "Lower the resolution."
            )
        image = to_image(render_colors(doc, ppm, background=options.background), "RGB")
        frames = [(0, 1, image)]
    else:
        frames = ((i, n, loaded.image) for i, n, loaded in _load_frames(src, options))
    for i, n, image in frames:
        out = _write_raster(_finish_raster(image, options), out_dir / _frame_stem(stem, i, n, options), target, options)
        if out is not None:
            result.outputs.append(out)


def _to_pdf_from_images(images: list[Image.Image], path: Path, options: ConvertOptions, result: ConvertResult) -> None:
    from .pipeline import resolve_output

    out = resolve_output(path, options.overwrite)
    if out is None:
        return
    prepared = [_finish_raster(im, options) for im in images]
    result.outputs.append(raster_io.images_to_pdf(prepared, out, dpi=options.dpi, background=options.background))


def _engrave_to_vector(src: Path, kind: str, target: str, out_dir: Path, options: ConvertOptions, result: ConvertResult) -> None:
    from .pipeline import engrave, export_document

    settings = options.engrave
    if settings.mode == "sketch":
        # A sketch is a picture; a vector file needs a drawing, so use clean lines.
        settings = dataclasses.replace(settings, mode="clean")
    export = _vector_export_settings(options, target)
    for i, n, loaded in _load_frames(src, options):
        s = settings
        if kind == "pdf" and s.prep.width_mm is None and s.prep.height_mm is None:
            # A PDF page has a physical size; keep it instead of the 4 inch default.
            s = dataclasses.replace(
                s, prep=dataclasses.replace(s.prep, width_mm=loaded.image.width * 25.4 / options.dpi)
            )
        doc = engrave(loaded.image, s, title=src.stem)
        stem = _frame_stem(src.stem, i, n, options)
        result.outputs.extend(export_document(doc, out_dir, stem, export, source_name=src.name))


def _vector_warnings(doc, result: ConvertResult) -> None:
    result.warnings.extend(_skipped_sentences(doc.meta.get("skipped") or {}))
    if doc.meta.get("unit_assumed"):
        unit = doc.meta.get("unit", "mm")
        result.warnings.append(
            f"The DXF did not state its units; {_UNIT_WORDS.get(unit, unit)} were assumed"
        )


def _vector_to_vector(src: Path, kind: str, target: str, out_dir: Path, options: ConvertOptions, result: ConvertResult) -> None:
    from .importers.dxf_in import read_dxf
    from .importers.svg_in import read_svg
    from .pipeline import export_document

    doc = read_svg(src) if kind == "svg" else read_dxf(src, default_unit=options.dxf_unit)
    _vector_warnings(doc, result)
    export = _vector_export_settings(options, target)
    result.outputs.extend(
        export_document(doc, out_dir, src.stem, export, distinct_colors=False, source_name=src.name)
    )


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def convert_file(
    src: str | os.PathLike,
    target: str,
    out_dir: str | os.PathLike | None = None,
    options: ConvertOptions | None = None,
) -> ConvertResult:
    """Convert one file. Raises ConvertError (wrapping reader/writer errors
    with a plain message) for a missing file, an unsupported input, a target
    not in targets_for(src), or a failed read or write."""
    from .importers import VectorReadError
    from .settings import SettingsError

    options = options or ConvertOptions()
    source = Path(src)
    if not source.is_file():
        if source.is_dir():
            raise ConvertError(f"'{source}' is a folder, not a file.")
        raise ConvertError(f"The file '{source}' does not exist.")
    kind = input_kind(source)
    if kind is None:
        ext = source.suffix or "(no extension)"
        raise ConvertError(f"'{source.name}' is not a supported file type ({ext}).")
    name = str(target).lower().lstrip(".")
    name = _TARGET_ALIASES.get(name, name)
    if name not in TARGETS:
        raise ConvertError(f"'{target}' is not a known output format. Choose from: {', '.join(TARGETS)}.")
    if name not in targets_for(source):
        if name == _own_format(source):
            raise ConvertError(f"'{source.name}' is already a {name.upper()} file.")
        raise ConvertError(
            f"A {kind.upper() if kind != 'image' else 'picture'} file cannot be converted to {name.upper()}. "
            f"It can become: {', '.join(targets_for(source))}."
        )
    _check_options(options)
    folder = Path(out_dir) if out_dir is not None else source.parent
    result = ConvertResult(source=source, target=name)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if name in _RASTER_TARGETS:
            _to_raster(source, kind, name, folder, options, result)
        elif name == "pdf" and kind == "image":
            images = [loaded.image for _i, _n, loaded in _load_frames(source, options)]
            _to_pdf_from_images(images, folder / f"{source.stem}.pdf", options, result)
        elif kind in ("image", "pdf"):
            _engrave_to_vector(source, kind, name, folder, options, result)
        else:
            _vector_to_vector(source, kind, name, folder, options, result)
    except ConvertError:
        raise
    except (raster_io.ImageReadError, raster_io.ImageWriteError, VectorReadError, SettingsError) as exc:
        raise ConvertError(_plain(exc)) from exc
    except OSError as exc:
        raise ConvertError(f"Could not read or write files for '{source.name}': {_plain(exc)}") from exc
    except ValueError as exc:
        raise ConvertError(f"Could not convert '{source.name}': {_plain(exc)}") from exc
    result.skipped = not result.outputs
    return result


def merge_to_pdf(
    sources: Sequence[str | os.PathLike],
    out_path: str | os.PathLike,
    options: ConvertOptions | None = None,
) -> ConvertResult:
    """Many pictures (any "image" kind, all frames) into one PDF, one page
    each, in the order given."""
    options = options or ConvertOptions()
    paths = [Path(s) for s in sources]
    if not paths:
        raise ConvertError("There are no pictures to put in the PDF.")
    _check_options(options)
    result = ConvertResult(source=paths[0], target="pdf")
    images: list[Image.Image] = []
    try:
        for p in paths:
            if not p.is_file():
                raise ConvertError(f"The file '{p}' does not exist.")
            if input_kind(p) != "image":
                raise ConvertError(f"'{p.name}' is not a picture, so it cannot be merged into a PDF.")
            images.extend(loaded.image for loaded in raster_io.iter_frames(p, render_dpi=options.dpi))
        _to_pdf_from_images(images, Path(out_path), options, result)
    except ConvertError:
        raise
    except (raster_io.ImageReadError, raster_io.ImageWriteError) as exc:
        raise ConvertError(_plain(exc)) from exc
    except OSError as exc:
        raise ConvertError(f"Could not write '{Path(out_path).name}': {_plain(exc)}") from exc
    result.skipped = not result.outputs
    return result


def find_inputs(paths: Sequence[str | os.PathLike], recursive: bool = False) -> list[Path]:
    """Expand files and folders into the supported files they contain, sorted
    within each folder, without duplicates. A named file that does not exist
    or is unsupported is still returned so the caller can report it."""
    out: list[Path] = []
    seen: set[str] = set()

    def add(p: Path) -> None:
        try:
            key = os.path.normcase(str(p.resolve()))
        except OSError:
            key = os.path.normcase(os.path.abspath(p))
        if key not in seen:
            seen.add(key)
            out.append(p)

    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            children = p.rglob("*") if recursive else p.iterdir()
            files = sorted(
                (c for c in children if c.is_file() and input_kind(c) is not None),
                key=lambda c: str(c).casefold(),
            )
            for c in files:
                add(c)
        else:
            add(p)
    return out
