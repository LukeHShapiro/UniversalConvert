"""The batch command: ``universalconvert`` (alias ``uconvert``).

  uconvert convert INPUT... --to FORMAT [-o DIR] [--recursive]
        [--quality N] [--lossless] [--dpi N] [--scale F] [--max-width PX]
        [--max-height PX] [--grey] [--all-frames]
        [--overwrite {rename,overwrite,skip}] [--dxf-unit {mm,cm,m,in,ft}]
        [--preset FILE]

  uconvert engrave INPUT... [-o DIR] [--recursive] [--preset FILE]
        [--mode {clean,tone,hatch,outline,lines,regions}] [--width LEN] [--height LEN]
        [--levels N] [--stacking {separate,cumulative}]
        [--thresholds {even,balanced,natural}] [--smoothing {blur,edge}]
        [--min-feature LEN] [--outline-regions] [--local-contrast F]
        [--invert] [--centerline]
        [--whole-picture] [--fill-features] [--no-outline] [--keep-doubles]
        [--no-straighten] [--logo | --photo] [--fill-letters]
        [--detail F] [--line-engine {auto,classic,neural}] [--shadows F]
        [--region-size LEN] [--merge F]
        [--formats svg,dxf,pdf] [--split-layers] [--preview] [--no-sheet]
        [--overwrite {rename,overwrite,skip}] [--save-preset FILE]

  uconvert card [-o FILE] [--preset FILE] [--mode {tone,hatch}] [--levels N]
        [--formats svg,dxf,pdf]

  uconvert formats
  uconvert info FILE

Rules
* With no --mode and no preset, ``engrave`` makes a "sketch": a soft
  pencil-like greyscale picture written as one PNG, which the laser software
  engraves as an image (no layers, so --formats, --split-layers, --preview
  and the layer sheet do not apply to it). A preset's own mode is kept unless
  --mode says otherwise. ``convert`` of a picture to svg/dxf needs a drawing,
  so it uses "clean": the main subject only, as its outline, the outlines of
  its features and its main lines, with no shading.
* In "tone" mode a logo (flat artwork on a plain background) is recognised
  by looking at the picture and split by how strongly each colour should
  burn instead of by brightness: dark colours, greens, blues and pure strong
  colours burn, and white, pale tints, greys and warm fills stay bare
  material. With 2 greys that is one black layer; with more, lighter layers
  hold the weaker colours. --logo says the picture is a logo, --photo says it
  is not (so it is split by brightness); give at most one of them. With more
  than 2 greys the large fills of a logo (its letters) stay empty; --fill-letters
  burns them too.
* LEN values need a unit ("4in", "100mm", "10cm"); a bare number is an error
  whose message says to add a unit, because guessing inches versus millimetres
  ruins material.
* One line is printed per output file written ("wrote PATH"), warnings are
  printed as "note: ..." and failures as "error: FILE: message" on stderr.
  One bad file never stops the rest of a batch.
* Exit code 0 when everything converted, 1 when any input failed, 2 for a
  usage error (argparse's own behaviour). No traceback for an expected failure.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path
from typing import Sequence

from . import raster_io
from .convert import (
    TARGETS,
    ConvertError,
    ConvertOptions,
    convert_file,
    find_inputs,
    input_kind,
    targets_for,
    targets_for_kind,
)
from .importers import VectorReadError
from .settings import EngraveSettings, SettingsError
from .units import LengthError, parse_length_mm

PROG = "uconvert"
_UNIT_WORDS = ("mm", "cm", "m", "in", "ft")


def _parse_length(text: str) -> float:
    """A length with a unit, in millimetres; a bare number is an error."""
    try:
        float(text)
    except ValueError:
        pass
    else:
        raise argparse.ArgumentTypeError(
            f"{text!r} has no unit; add one, for example {text}mm, {text}cm or {text}in"
        )
    try:
        return parse_length_mm(text)
    except LengthError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _length(text: str) -> float:
    """argparse type for a length with a unit; returns millimetres."""
    value = _parse_length(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"{text!r} must be a positive length")
    return value


def _length_or_zero(text: str) -> float:
    """Like :func:`_length` but 0 is allowed (with a unit, e.g. "0mm")."""
    value = _parse_length(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} cannot be negative")
    return value


def _formats_list(text: str) -> list[str]:
    parts = [p.strip().lower().lstrip(".") for p in text.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("give at least one format, for example svg,dxf")
    return parts


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Convert pictures, PDFs and drawings, and make layered files for laser engraving.",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add_overwrite(p, default=None):
        p.add_argument("--overwrite", choices=("rename", "overwrite", "skip"), default=default,
                       help="what to do when an output file exists (default: rename)")

    c = sub.add_parser("convert", help="convert files to another format")
    c.add_argument("inputs", nargs="+", metavar="INPUT", help="files and/or folders")
    c.add_argument("--to", required=True, metavar="FORMAT", help="target format: " + ", ".join(TARGETS))
    c.add_argument("-o", "--out-dir", metavar="DIR", help="output folder (default: beside each input)")
    c.add_argument("--recursive", action="store_true", help="look inside sub-folders")
    c.add_argument("--quality", type=int, default=90, help="jpeg/webp/avif quality 1-100")
    c.add_argument("--lossless", action="store_true", help="lossless webp/avif")
    c.add_argument("--dpi", type=float, default=300.0, help="resolution for rendering and metadata")
    c.add_argument("--scale", type=float, help="multiply picture size by this factor")
    c.add_argument("--max-width", type=int, metavar="PX", help="shrink to at most this many pixels wide")
    c.add_argument("--max-height", type=int, metavar="PX", help="shrink to at most this many pixels high")
    c.add_argument("--grey", action="store_true", help="make raster output greyscale")
    c.add_argument("--all-frames", action="store_true", help="convert every page or frame")
    add_overwrite(c, "rename")
    c.add_argument("--dxf-unit", choices=_UNIT_WORDS, default="mm", help="units assumed for a DXF that gives none")
    c.add_argument("--preset", metavar="FILE", help="engraving preset used for picture -> svg/dxf")

    e = sub.add_parser("engrave", help="turn pictures into layered files for a laser")
    e.add_argument("inputs", nargs="+", metavar="INPUT", help="files and/or folders")
    e.add_argument("-o", "--out-dir", metavar="DIR", help="output folder (default: beside each input)")
    e.add_argument("--recursive", action="store_true", help="look inside sub-folders")
    e.add_argument("--preset", metavar="FILE", help="start from saved settings")
    e.add_argument("--mode", choices=("sketch", "clean", "tone", "hatch", "outline", "lines", "regions"),
                   help="engraving style (default: sketch, a soft pencil-like picture written as one PNG)")
    e.add_argument("--width", type=_length, metavar="LEN", help="page width with a unit, e.g. 100mm or 4in")
    e.add_argument("--height", type=_length, metavar="LEN", help="page height with a unit, e.g. 80mm or 3in")
    e.add_argument("--levels", type=int, help="number of greys, 2-16")
    e.add_argument("--stacking", choices=("separate", "cumulative"))
    e.add_argument("--thresholds", choices=("even", "balanced", "natural"))
    e.add_argument("--smoothing", choices=("blur", "edge"),
                   help="how the picture is simplified: plain blur, or edge-keeping")
    e.add_argument("--min-feature", type=_length_or_zero, metavar="LEN",
                   help="remove features thinner than this, e.g. 0.3mm (0mm keeps everything)")
    e.add_argument("--outline-regions", action="store_true",
                   help="also draw a line around every grey region, on a layer of its own")
    e.add_argument("--local-contrast", type=float, metavar="F",
                   help="bring out detail in shadows and highlights, 0 (off) to 1")
    e.add_argument("--detail", type=float, metavar="F",
                   help="clean and lines modes: how many lines are drawn, 0 to 1")
    e.add_argument("--whole-picture", action="store_true",
                   help="clean mode: trace the whole picture, not just its main subject")
    e.add_argument("--fill-features", action="store_true",
                   help="clean mode: fill dark features (windows, openings) solid instead of outlining them")
    e.add_argument("--no-outline", action="store_true", help="clean mode: leave out the subject's outline")
    e.add_argument("--keep-doubles", action="store_true",
                   help="clean mode: keep lines that run side by side instead of merging them")
    e.add_argument("--no-straighten", action="store_true",
                   help="clean mode: keep nearly straight lines as they are instead of straightening them")
    kind = e.add_mutually_exclusive_group()
    kind.add_argument("--logo", action="store_true",
                      help="tone mode: the picture is a logo (flat artwork); split it by how strongly each colour should burn")
    kind.add_argument("--photo", action="store_true",
                      help="tone mode: the picture is a photograph, not a logo; split it by brightness")
    e.add_argument("--fill-letters", action="store_true",
                   help="tone mode: burn the large fills of a logo (its letters) too, instead of leaving them empty")
    e.add_argument("--line-engine",choices=("auto", "classic", "neural"),
                   help="lines mode: what finds the lines")
    e.add_argument("--shadows", type=float, metavar="F",
                   help="lines mode: also fill areas darker than this grey, 0 (off) to below 1")
    e.add_argument("--region-size", type=_length, metavar="LEN",
                   help="regions mode: typical patch size, e.g. 1.5mm")
    e.add_argument("--merge", type=float, metavar="F",
                   help="regions mode: how readily similar neighbouring patches join, 0 to 1")
    e.add_argument("--invert", action="store_true", help="swap light and dark")
    e.add_argument("--centerline", action="store_true", help="outline mode: trace stroke centres")
    e.add_argument("--formats", type=_formats_list, metavar="LIST", help="svg,dxf,pdf")
    e.add_argument("--split-layers", action="store_true", help="also write one file per layer")
    e.add_argument("--preview", action="store_true", help="also write a preview picture")
    e.add_argument("--no-sheet", action="store_true", help="do not write the layer sheet")
    add_overwrite(e)
    e.add_argument("--save-preset", metavar="FILE", help="write the final settings to FILE")

    k = sub.add_parser("card", help="write a calibration card")
    k.add_argument("-o", "--out", metavar="FILE", default="calibration-card", help="output name")
    k.add_argument("--preset", metavar="FILE")
    k.add_argument("--mode", choices=("tone", "hatch"))
    k.add_argument("--levels", type=int)
    k.add_argument("--formats", type=_formats_list, metavar="LIST", help="svg,dxf,pdf")

    sub.add_parser("formats", help="list what can be read and converted")

    i = sub.add_parser("info", help="describe a file")
    i.add_argument("file", metavar="FILE")
    return parser


# --------------------------------------------------------------------------
def _out(text: str) -> None:
    print(text)


def _err(text: str) -> None:
    print(text, file=sys.stderr)


def _load_preset(path: str | None) -> EngraveSettings:
    if not path:
        return EngraveSettings()
    try:
        return EngraveSettings.load(path)
    except FileNotFoundError:
        raise SettingsError(f"preset file not found: {path}") from None
    except OSError as exc:
        raise SettingsError(f"cannot read preset {path}: {exc}") from None


def _report_failure(name: object, exc: BaseException) -> None:
    _err(f"error: {name}: {str(exc).strip() or exc.__class__.__name__}")


def _no_inputs(paths: Sequence[str]) -> int:
    _err(f"error: {', '.join(paths)}: no supported files found")
    return 1


def _cmd_convert(args) -> int:
    try:
        settings = _load_preset(args.preset)
        settings.validate()
    except SettingsError as exc:
        _report_failure(args.preset or "settings", exc)
        return 1
    options = ConvertOptions(
        quality=args.quality, lossless=args.lossless, dpi=args.dpi, scale=args.scale,
        max_width_px=args.max_width, max_height_px=args.max_height, grey=args.grey,
        frames="all" if args.all_frames else "first", overwrite=args.overwrite,
        dxf_unit=args.dxf_unit, engrave=settings,
    )
    inputs = find_inputs(args.inputs, recursive=args.recursive)
    if not inputs:
        return _no_inputs(args.inputs)
    failed = False
    for path in inputs:
        try:
            result = convert_file(path, args.to, args.out_dir, options)
        except ConvertError as exc:
            _report_failure(path, exc)
            failed = True
            continue
        except Exception as exc:  # keep the batch going; never a traceback
            _report_failure(path, RuntimeError(f"unexpected problem: {exc}"))
            failed = True
            continue
        for out in result.outputs:
            _out(f"wrote {out}")
        if result.skipped:
            _out(f"skipped {path} (output already exists)")
        for note in result.warnings:
            _out(f"note: {path.name}: {note}")
    return 1 if failed else 0


def _apply_engrave_flags(settings: EngraveSettings, args) -> None:
    if args.mode:
        settings.mode = args.mode
    if args.width is not None:
        settings.prep.width_mm = args.width
    if args.height is not None:
        settings.prep.height_mm = args.height
    banded = (settings.tone, settings.hatch, settings.regions)
    for part in banded:
        if args.levels is not None:
            part.levels = args.levels
        if args.stacking:
            part.stacking = args.stacking
        if args.thresholds:
            part.thresholds = args.thresholds
        if args.smoothing:
            part.smoothing = args.smoothing
        if args.min_feature is not None:
            part.min_feature_mm = args.min_feature
        if args.outline_regions:
            part.outline = True
    if args.local_contrast is not None:
        settings.prep.local_contrast = args.local_contrast
    if args.detail is not None:
        settings.lines.detail = args.detail
        settings.clean.detail = args.detail
    if args.whole_picture:
        settings.clean.subject_only = False
    if args.fill_features:
        settings.clean.fill_features = True
    if args.no_outline:
        settings.clean.outline = False
    if args.keep_doubles:
        settings.clean.merge_doubles_mm = 0.0
    if args.no_straighten:
        settings.clean.straighten_mm = 0.0
    if args.logo:
        settings.tone.picture = "logo"
    if args.photo:
        settings.tone.picture = "photo"
    if args.fill_letters:
        settings.tone.keep_letters_empty = False
    if args.line_engine:
        settings.lines.engine = args.line_engine
    if args.shadows is not None:
        settings.lines.shadows = args.shadows
    if args.region_size is not None:
        settings.regions.region_mm = args.region_size
    if args.merge is not None:
        settings.regions.merge = args.merge
    if args.invert:
        settings.prep.invert = True
    if args.centerline:
        settings.outline.centerline = True
    if args.formats:
        settings.export.formats = list(args.formats)
    if args.split_layers:
        settings.export.split_layers = True
    if args.preview:
        settings.export.preview_png = True
    if args.no_sheet:
        settings.export.sidecar = False
    if args.overwrite:
        settings.export.overwrite = args.overwrite


def _cmd_engrave(args) -> int:
    from . import sketch as sketch_style
    from .pipeline import engrave, export_document
    from .settings import DEFAULT_LASER_MODE

    try:
        settings = _load_preset(args.preset)
        if not args.preset and not args.mode:
            settings.mode = DEFAULT_LASER_MODE
        _apply_engrave_flags(settings, args)
        settings.validate()
        if args.save_preset:
            _out(f"wrote {settings.save(args.save_preset)}")
    except (SettingsError, OSError) as exc:
        _report_failure(args.preset or "settings", exc)
        return 1
    inputs = find_inputs(args.inputs, recursive=args.recursive)
    if not inputs:
        return _no_inputs(args.inputs)
    failed = False
    for path in inputs:
        try:
            kind = input_kind(path)
            if not path.is_file():
                raise ConvertError(f"The file '{path}' does not exist.")
            if kind not in ("image", "pdf", "svg"):
                raise ConvertError(f"'{path.name}' is not a picture that can be engraved.")
            loaded = raster_io.load_image(path)
            folder = Path(args.out_dir) if args.out_dir else path.parent
            note = None
            if settings.mode == "sketch":
                made = sketch_style.make_sketch(loaded.image, settings)
                written = sketch_style.write_sketch(made, folder, path.stem, settings.export)
                note = made.meta.get("engine_note")
            else:
                doc = engrave(loaded.image, settings, title=path.stem)
                written = export_document(doc, folder, path.stem, settings.export, source_name=path.name)
                if settings.mode == "clean" and settings.clean.subject_only:
                    note = doc.meta.get("subject_note")
        except (ConvertError, SettingsError, raster_io.ImageReadError, raster_io.ImageWriteError,
                VectorReadError, ValueError, OSError) as exc:
            _report_failure(path, exc)
            failed = True
            continue
        except Exception as exc:
            _report_failure(path, RuntimeError(f"unexpected problem: {exc}"))
            failed = True
            continue
        for out in written:
            _out(f"wrote {out}")
        if not written:
            _out(f"skipped {path} (output already exists)")
        if note:
            _out(f"note: {path.name}: {note}")
    return 1 if failed else 0


def _cmd_card(args) -> int:
    from .calibration import calibration_card
    from .pipeline import export_document

    try:
        settings = _load_preset(args.preset)
        if args.mode:
            settings.mode = args.mode
        elif settings.mode in ("outline", "clean", "sketch"):  # these have no grey levels to calibrate
            settings.mode = "tone"
        if args.levels is not None:
            settings.tone.levels = args.levels
            settings.hatch.levels = args.levels
        if args.formats:
            settings.export.formats = list(args.formats)
        settings.validate()
        doc = calibration_card(settings)
        target = Path(args.out)
        stem = target.stem if target.suffix.lower() in (".svg", ".dxf", ".pdf") else target.name
        written = export_document(doc, target.parent, stem, settings.export, source_name="calibration card")
    except (SettingsError, ValueError, OSError) as exc:
        _report_failure(args.out, exc)
        return 1
    for out in written:
        _out(f"wrote {out}")
    return 0


def _cmd_formats(args) -> int:
    _out("Readable input types:")
    for kind, exts in raster_io.READ_EXTENSIONS.items():
        _out(f"  {kind}: {' '.join(exts)}")
    _out("  dxf: .dxf")
    _out("")
    _out("Each kind can be converted to (never to its own format):")
    for kind in ("image", "pdf", "svg", "dxf"):
        _out(f"  {kind}: {', '.join(targets_for_kind(kind))}")
    return 0


def _cmd_info(args) -> int:
    path = Path(args.file)
    try:
        if not path.is_file():
            raise ConvertError(f"The file '{path}' does not exist.")
        kind = input_kind(path)
        if kind is None:
            raise ConvertError(f"'{path.name}' is not a supported file type.")
        lines = [f"File: {path}", f"Kind: {kind}"]
        if kind == "dxf":
            from .importers.dxf_in import read_dxf

            doc = read_dxf(path)
            lines.append("Format: DXF")
            lines.append(_physical(doc.width_mm, doc.height_mm))
            lines.append(f"Layers: {len(doc.layers)}")
            if doc.meta.get("unit_assumed"):
                lines.append("Units: not stated in the file (millimetres assumed)")
        else:
            loaded = raster_io.load_image(path, render_dpi=254.0) if kind != "image" else raster_io.load_image(path)
            lines.append(f"Format: {loaded.format}")
            if kind == "image":
                lines.append(f"Size: {loaded.image.width} x {loaded.image.height} px")
                if loaded.dpi:
                    lines.append(f"Resolution: {loaded.dpi[0]:g} x {loaded.dpi[1]:g} dpi")
            else:
                lines.append(_physical(loaded.image.width / 10.0, loaded.image.height / 10.0))
            label = "Pages" if kind == "pdf" else "Frames"
            lines.append(f"{label}: {loaded.frame_count}")
        lines.append("Converts to: " + ", ".join(targets_for(path)))
    except (ConvertError, raster_io.ImageReadError, VectorReadError, ValueError, OSError) as exc:
        _report_failure(path, exc)
        return 1
    for line in lines:
        _out(line)
    return 0


def _physical(w_mm: float, h_mm: float) -> str:
    return f"Size: {w_mm:.1f} x {h_mm:.1f} mm ({w_mm / 25.4:.2f} x {h_mm / 25.4:.2f} in)"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; returns the exit code (does not call sys.exit
    itself except through argparse for usage errors and --help)."""
    parser = _build_parser()
    args = parser.parse_args(None if argv is None else list(argv))
    handler = {
        "convert": _cmd_convert,
        "engrave": _cmd_engrave,
        "card": _cmd_card,
        "formats": _cmd_formats,
        "info": _cmd_info,
    }[args.command]
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
