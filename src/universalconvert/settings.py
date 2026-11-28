"""Every user-adjustable setting, as plain dataclasses that round-trip through
JSON. The window, the batch command and saved presets all speak this one
vocabulary. Lengths are millimetres; the window converts for display.
"""

from __future__ import annotations

import dataclasses
import json
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

#: Output width used when neither a width nor a height is given (4 inches).
DEFAULT_WIDTH_MM = 101.6


class SettingsError(ValueError):
    """A setting has a value that cannot work. The message names the setting."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SettingsError(message)


@dataclass
class PrepSettings:
    """How a picture is turned into the greyscale image that gets traced."""

    #: Physical output size. Give one and the other follows the aspect ratio;
    #: give neither for DEFAULT_WIDTH_MM wide; give both to force a size
    #: (the image is fitted inside and centred, never stretched).
    width_mm: float | None = None
    height_mm: float | None = None
    #: Crop box as fractions of the image: (left, top, right, bottom), each 0..1.
    crop: tuple[float, float, float, float] | None = None
    #: Clockwise rotation in degrees: 0, 90, 180 or 270.
    rotate: int = 0
    flip_h: bool = False
    flip_v: bool = False
    #: -1 (black) .. 0 (unchanged) .. 1 (white).
    brightness: float = 0.0
    #: -1 (flat grey) .. 0 (unchanged) .. 1 (hard).
    contrast: float = 0.0
    #: Midtone curve; above 1 lightens midtones, below 1 darkens them.
    gamma: float = 1.0
    #: Stretch the darkest and lightest 1% of pixels to pure black and white.
    auto_levels: bool = True
    #: Unsharp-mask strength, 0 (off) .. 1.
    sharpen: float = 0.0
    #: Local contrast boost, 0 (off) .. 1: brings out detail inside shadows
    #: and highlights so it survives the cut to a few greys.
    local_contrast: float = 0.0
    #: Swap light and dark, for materials that mark lighter where engraved.
    invert: bool = False
    #: Colour placed under transparent pixels.
    background: tuple[int, int, int] = (255, 255, 255)

    def validate(self) -> None:
        for name in ("width_mm", "height_mm"):
            value = getattr(self, name)
            _check(value is None or value > 0, f"{name} must be positive, got {value}")
        if self.crop is not None:
            self.crop = tuple(float(v) for v in self.crop)  # type: ignore[assignment]
            _check(len(self.crop) == 4, "crop needs four numbers: left, top, right, bottom")
            left, top, right, bottom = self.crop
            _check(
                0 <= left < right <= 1 and 0 <= top < bottom <= 1,
                f"crop must satisfy 0 <= left < right <= 1 and 0 <= top < bottom <= 1, got {self.crop}",
            )
        _check(self.rotate in (0, 90, 180, 270), f"rotate must be 0, 90, 180 or 270, got {self.rotate}")
        _check(-1 <= self.brightness <= 1, f"brightness must be between -1 and 1, got {self.brightness}")
        _check(-1 <= self.contrast <= 1, f"contrast must be between -1 and 1, got {self.contrast}")
        _check(0.1 <= self.gamma <= 10, f"gamma must be between 0.1 and 10, got {self.gamma}")
        _check(0 <= self.sharpen <= 1, f"sharpen must be between 0 and 1, got {self.sharpen}")
        _check(0 <= self.local_contrast <= 1,
               f"local_contrast must be between 0 and 1, got {self.local_contrast}")
        self.background = tuple(int(v) for v in self.background)  # type: ignore[assignment]
        _check(
            len(self.background) == 3 and all(0 <= v <= 255 for v in self.background),
            f"background must be three integers 0-255, got {self.background}",
        )


@dataclass
class BandSettings:
    """How a greyscale image is split into tone bands. Shared by tone layers
    and hatch layers."""

    #: Number of greys, counting bare material as the lightest. 2..16.
    #: The file gets ``levels - 1`` engraved layers.
    levels: int = 6
    #: Where the splits fall: "even" (equal steps of grey), "balanced" (each
    #: band covers a similar area of this picture), "natural" (the splits that
    #: best separate this picture's own tones), or an explicit ascending list
    #: of ``levels - 1`` grey values in (0, 1), 0 = black.
    thresholds: str | list[float] = "natural"
    #: "separate": each band is its own non-overlapping region, burned once.
    #: "cumulative": each layer covers everything at least that dark, so dark
    #: areas are burned by several layers.
    stacking: Literal["separate", "cumulative"] = "separate"
    #: How the picture is simplified before tracing: "blur" (plain Gaussian
    #: blur, which also softens edges and rounds corners) or "edge" (flattens
    #: texture and noise but keeps real edges sharp and in place).
    smoothing: Literal["blur", "edge"] = "edge"
    #: Strength of that simplification: detail smaller than about this is
    #: smoothed away. Larger = simpler shapes.
    smooth_mm: float = 0.25
    #: Also draw a line around every grey region, on one extra layer of its
    #: own (so it can have its own speed and power). Each boundary between two
    #: regions is drawn once.
    outline: bool = False
    #: Light and dark features narrower than this are removed, because a laser
    #: cannot engrave a sliver thinner than its own spot. 0 = keep everything.
    min_feature_mm: float = 0.3
    #: Tracing resolution in pixels per millimetre.
    resolution: float = 10.0
    #: Islands and holes smaller than this are removed.
    min_area_mm2: float = 0.15
    #: Maximum distance a traced edge may move when nodes are reduced.
    simplify_mm: float = 0.03

    def validate(self) -> None:
        _check(isinstance(self.levels, int) and 2 <= self.levels <= 16,
               f"levels must be a whole number from 2 to 16, got {self.levels}")
        if isinstance(self.thresholds, str):
            _check(self.thresholds in ("even", "balanced", "natural"),
                   f"thresholds must be 'even', 'balanced', 'natural' or a list, got {self.thresholds!r}")
        else:
            values = [float(v) for v in self.thresholds]
            _check(len(values) == self.levels - 1,
                   f"{self.levels} levels need {self.levels - 1} thresholds, got {len(values)}")
            _check(all(0 < v < 1 for v in values), "thresholds must lie strictly between 0 and 1")
            _check(all(a < b for a, b in zip(values, values[1:])), "thresholds must be ascending")
            self.thresholds = values
        _check(self.stacking in ("separate", "cumulative"),
               f"stacking must be 'separate' or 'cumulative', got {self.stacking!r}")
        _check(self.smoothing in ("blur", "edge"),
               f"smoothing must be 'blur' or 'edge', got {self.smoothing!r}")
        _check(0 <= self.min_feature_mm <= 5,
               f"min_feature_mm must be between 0 and 5, got {self.min_feature_mm}")
        _check(0 <= self.smooth_mm <= 10, f"smooth_mm must be between 0 and 10, got {self.smooth_mm}")
        _check(1 <= self.resolution <= 50, f"resolution must be between 1 and 50 px/mm, got {self.resolution}")
        _check(self.min_area_mm2 >= 0, f"min_area_mm2 cannot be negative, got {self.min_area_mm2}")
        _check(self.simplify_mm >= 0, f"simplify_mm cannot be negative, got {self.simplify_mm}")


@dataclass
class _FilledBandSettings(BandSettings):
    """What Tone layers and Flat regions share: each band becomes filled shapes."""

    #: Fit smooth curves through traced edges (fewer nodes). Off = polylines.
    curves: bool = True


@dataclass
class ToneSettings(_FilledBandSettings):
    """Tone layers: each band becomes filled shapes."""

    #: What kind of picture this is. "photo": split it by brightness. "logo":
    #: flat artwork (a logo, a sign, clip art), split by how strongly each
    #: colour should burn instead: dark colours, greens, blues and pure strong
    #: colours burn, while white, pale tints, greys and warm fills stay bare
    #: material. 2 greys then give one black layer. "auto" decides by looking
    #: at the picture.
    picture: str = "auto"
    #: A logo with more than 2 greys: leave the large fills (the letters) as
    #: bare material, so only the small light details keep their grey.
    keep_letters_empty: bool = True

    def validate(self) -> None:
        super().validate()
        _check(self.picture in ("auto", "photo", "logo"),
               f"picture must be 'auto', 'photo' or 'logo', got {self.picture!r}")


@dataclass
class HatchSettings(BandSettings):
    """Hatch layers: each band becomes parallel lines; darker bands are denser."""

    # Hatching reads best over simpler regions than filled tones do: fine
    # texture turns into a scatter of very short dashes. So smooth more and
    # drop smaller fragments by default.
    smooth_mm: float = 0.5
    min_area_mm2: float = 0.5
    # Edge-keeping smoothing leaves thin ribbons between flat patches; hatch
    # lines across a ribbon are too short to keep, and measured mid-tones lost
    # 15-25 % of their lines. Plain blur gives hatching fuller, even bands.
    smoothing: Literal["blur", "edge"] = "blur"

    #: Line spacing in the darkest band.
    spacing_dark_mm: float = 0.25
    #: Line spacing in the lightest engraved band.
    spacing_light_mm: float = 1.2
    #: Direction of the lines, degrees anticlockwise from the x axis.
    angle_deg: float = 45.0
    #: Added to the angle for each successive band (0 = all parallel).
    angle_step_deg: float = 0.0
    #: The darkest N bands get a second set of lines at right angles.
    crosshatch_levels: int = 0
    #: Keep lines this far inside each region's edge.
    inset_mm: float = 0.0
    #: Lines shorter than this are dropped.
    min_segment_mm: float = 0.6

    def validate(self) -> None:
        super().validate()
        _check(0.02 <= self.spacing_dark_mm <= 50,
               f"spacing_dark_mm must be between 0.02 and 50, got {self.spacing_dark_mm}")
        _check(self.spacing_dark_mm <= self.spacing_light_mm <= 50,
               "spacing_light_mm must be at least spacing_dark_mm and at most 50, "
               f"got {self.spacing_light_mm}")
        _check(0 <= self.crosshatch_levels <= self.levels - 1,
               f"crosshatch_levels must be between 0 and {self.levels - 1}, got {self.crosshatch_levels}")
        _check(self.inset_mm >= 0, f"inset_mm cannot be negative, got {self.inset_mm}")
        _check(self.min_segment_mm >= 0, f"min_segment_mm cannot be negative, got {self.min_segment_mm}")


@dataclass
class RegionSettings(_FilledBandSettings):
    """Flat regions ("paint by numbers"): the picture is first divided into
    patches that follow its real edges, each patch takes one flat tone, and
    the result is traced as tone layers."""

    #: Typical size of a patch. Larger = fewer, bigger shapes.
    region_mm: float = 1.5
    #: How readily neighbouring patches of similar tone are joined, 0 .. 1.
    merge: float = 0.5

    def validate(self) -> None:
        super().validate()
        _check(0.2 <= self.region_mm <= 50, f"region_mm must be between 0.2 and 50, got {self.region_mm}")
        _check(0 <= self.merge <= 1, f"merge must be between 0 and 1, got {self.merge}")


@dataclass
class LineSettings:
    """Line drawing: the edges in a photo as single-line strokes."""

    #: What finds the lines: "classic" (edge detection), "neural" (a small
    #: pretrained network that draws object outlines and ignores texture) or
    #: "auto" (neural when its model is installed, classic otherwise).
    engine: Literal["auto", "classic", "neural"] = "auto"
    #: Neural engine only: "best" looks at the picture at several zoom
    #: levels and mirrored, and combines them; "fast" looks once.
    #: "auto" is best on a graphics card and fast on a processor, where best
    #: takes about a minute.
    quality: Literal["auto", "fast", "best"] = "auto"
    #: Put strong outlines and fine detail on two separate layers, so they
    #: can be given different speed and power.
    two_layers: bool = True
    #: How many edges are drawn, 0 (only the strongest) .. 1 (fine detail).
    detail: float = 0.5
    #: Texture smaller than this is ignored when looking for edges.
    smooth_mm: float = 0.3
    resolution: float = 10.0
    #: Strokes shorter than this are dropped.
    min_length_mm: float = 2.0
    simplify_mm: float = 0.05
    curves: bool = True
    #: 0 = lines only. Otherwise areas darker than this grey value (0 .. 1)
    #: are also filled solid, on a second layer, which gives hair and deep
    #: shadows some weight.
    shadows: float = 0.0

    def validate(self) -> None:
        _check(self.engine in ("auto", "classic", "neural"),
               f"engine must be 'auto', 'classic' or 'neural', got {self.engine!r}")
        _check(self.quality in ("auto", "fast", "best"),
               f"quality must be 'auto', 'fast' or 'best', got {self.quality!r}")
        _check(0 <= self.detail <= 1, f"detail must be between 0 and 1, got {self.detail}")
        _check(0 <= self.smooth_mm <= 10, f"smooth_mm must be between 0 and 10, got {self.smooth_mm}")
        _check(1 <= self.resolution <= 50, f"resolution must be between 1 and 50 px/mm, got {self.resolution}")
        _check(self.min_length_mm >= 0, f"min_length_mm cannot be negative, got {self.min_length_mm}")
        _check(self.simplify_mm >= 0, f"simplify_mm cannot be negative, got {self.simplify_mm}")
        _check(0 <= self.shadows < 1, f"shadows must be at least 0 and below 1, got {self.shadows}")


@dataclass
class CleanSettings:
    """Clean lines: the main subject only, drawn as its outline, the outlines
    of its features (windows, openings) and its main lines. No shading."""

    resolution: float = 10.0
    #: Leave out everything that is not the main subject (sky, water,
    #: background). Needs the subject-finder model; without it the whole
    #: picture is traced.
    subject_only: bool = True
    #: Draw the subject's outer outline.
    outline: bool = True
    #: Draw the subject's dark features (windows, openings) as shapes.
    features: bool = True
    #: Fill those features solid instead of outlining them.
    fill_features: bool = False
    #: An area darker than this grey value (0 = black .. 1) is a dark feature.
    feature_darkness: float = 0.36
    #: Dark features smaller than this are ignored.
    min_feature_mm2: float = 1.5
    #: How many of the subject's own lines are drawn, 0 (none: outline and
    #: features only) .. 1 (fine detail).
    detail: float = 0.3
    #: Lines shorter than this are dropped (small closed shapes such as
    #: portholes are kept regardless).
    min_length_mm: float = 8.0
    #: Where two lines run side by side closer than this, only the longer is
    #: kept. 0 keeps both.
    merge_doubles_mm: float = 0.9
    #: A line that strays less than this from a straight line becomes
    #: straight. 0 never straightens.
    straighten_mm: float = 0.45
    simplify_mm: float = 0.2

    def validate(self) -> None:
        _check(1 <= self.resolution <= 50, f"resolution must be between 1 and 50 px/mm, got {self.resolution}")
        _check(0 < self.feature_darkness < 1,
               f"feature_darkness must lie strictly between 0 and 1, got {self.feature_darkness}")
        _check(self.min_feature_mm2 >= 0, f"min_feature_mm2 cannot be negative, got {self.min_feature_mm2}")
        _check(0 <= self.detail <= 1, f"detail must be between 0 and 1, got {self.detail}")
        _check(self.min_length_mm >= 0, f"min_length_mm cannot be negative, got {self.min_length_mm}")
        _check(0 <= self.merge_doubles_mm <= 10,
               f"merge_doubles_mm must be between 0 and 10, got {self.merge_doubles_mm}")
        _check(0 <= self.straighten_mm <= 5, f"straighten_mm must be between 0 and 5, got {self.straighten_mm}")
        _check(self.simplify_mm >= 0, f"simplify_mm cannot be negative, got {self.simplify_mm}")


@dataclass
class OutlineSettings:
    """Outline tracing of logos and line art into strokes."""

    #: Grey value separating ink from paper, 0..1, or "auto" to pick it from
    #: the picture (Otsu's method).
    threshold: float | str = "auto"
    #: Trace the middle of each stroke as a single line, not its outline.
    centerline: bool = False
    smooth_mm: float = 0.08
    resolution: float = 12.0
    min_area_mm2: float = 0.1
    simplify_mm: float = 0.03
    curves: bool = True
    #: For centre-line tracing: branches shorter than this are pruned.
    min_length_mm: float = 1.0

    def validate(self) -> None:
        if isinstance(self.threshold, str):
            _check(self.threshold == "auto", f"threshold must be 'auto' or a number, got {self.threshold!r}")
        else:
            _check(0 < self.threshold < 1, f"threshold must lie strictly between 0 and 1, got {self.threshold}")
        _check(0 <= self.smooth_mm <= 10, f"smooth_mm must be between 0 and 10, got {self.smooth_mm}")
        _check(1 <= self.resolution <= 50, f"resolution must be between 1 and 50 px/mm, got {self.resolution}")
        _check(self.min_area_mm2 >= 0, f"min_area_mm2 cannot be negative, got {self.min_area_mm2}")
        _check(self.simplify_mm >= 0, f"simplify_mm cannot be negative, got {self.simplify_mm}")
        _check(self.min_length_mm >= 0, f"min_length_mm cannot be negative, got {self.min_length_mm}")


@dataclass
class SketchSettings:
    """Sketch: the photo as a soft pencil-like picture (a greyscale image, not
    layers), made from the neural edge finder's own picture of the photo. The
    laser software engraves it as an image."""

    #: The photo is worked at this many pixels along its shorter side (a 4:3 photo is worked at 800 x 600). Smaller
    #: gives bolder, softer lines; larger gives thinner, more detailed ones.
    short_side_px: int = 600
    #: Pixels per millimetre of the picture that is written.
    resolution: float = 10.0

    def validate(self) -> None:
        _check(isinstance(self.short_side_px, int) and 200 <= self.short_side_px <= 4000,
               f"short_side_px must be a whole number from 200 to 4000, got {self.short_side_px}")
        _check(1 <= self.resolution <= 50, f"resolution must be between 1 and 50 px/mm, got {self.resolution}")


VECTOR_FORMATS = ("svg", "dxf", "pdf")
#: Every engraving style.
MODES = ("sketch", "clean", "tone", "hatch", "outline", "lines", "regions")
#: The style the window and the ``engrave`` command start with. It makes a
#: picture, not layers (see sketch.py).
DEFAULT_LASER_MODE = "sketch"
#: Styles that make a picture file instead of a layered drawing.
PICTURE_MODES = ("sketch",)


@dataclass
class ExportSettings:
    """How a traced document is written to disk."""

    #: Any of "svg", "dxf", "pdf".
    formats: list[str] = field(default_factory=lambda: ["svg"])
    #: Also write one file per layer, all on the same page so they line up.
    split_layers: bool = False
    #: Write ``<name>.layers.txt`` listing each layer's colour and grey level.
    sidecar: bool = True
    #: Write ``<name>.preview.png`` simulating the engraving.
    preview_png: bool = False
    #: Stroke width drawn for line layers.
    stroke_mm: float = 0.1
    #: Decimal places for coordinates.
    precision: int = 3
    #: How fills are written to SVG: "fill" (filled, no stroke), "outline"
    #: (stroke only; the laser software fills it) or "both".
    svg_fill_style: Literal["fill", "outline", "both"] = "fill"
    #: DXF has no reliable curves across laser software: "polyline" flattens
    #: them to short straight segments, "spline" writes exact SPLINE entities.
    dxf_curves: Literal["polyline", "spline"] = "polyline"
    #: Maximum error when curves are flattened to straight segments.
    flatten_mm: float = 0.02
    #: When the output file exists: "rename" picks a free name, "overwrite"
    #: replaces it, "skip" leaves it alone.
    overwrite: Literal["rename", "overwrite", "skip"] = "rename"

    def validate(self) -> None:
        self.formats = [str(f).lower().lstrip(".") for f in self.formats]
        _check(bool(self.formats), "formats cannot be empty")
        for fmt in self.formats:
            _check(fmt in VECTOR_FORMATS, f"unknown vector format {fmt!r}; use one of {', '.join(VECTOR_FORMATS)}")
        _check(0 < self.stroke_mm <= 10, f"stroke_mm must be between 0 and 10, got {self.stroke_mm}")
        _check(isinstance(self.precision, int) and 0 <= self.precision <= 6,
               f"precision must be a whole number from 0 to 6, got {self.precision}")
        _check(self.svg_fill_style in ("fill", "outline", "both"),
               f"svg_fill_style must be 'fill', 'outline' or 'both', got {self.svg_fill_style!r}")
        _check(self.dxf_curves in ("polyline", "spline"),
               f"dxf_curves must be 'polyline' or 'spline', got {self.dxf_curves!r}")
        _check(0 < self.flatten_mm <= 1, f"flatten_mm must be between 0 and 1, got {self.flatten_mm}")
        _check(self.overwrite in ("rename", "overwrite", "skip"),
               f"overwrite must be 'rename', 'overwrite' or 'skip', got {self.overwrite!r}")


@dataclass
class EngraveSettings:
    """A complete engraving job description; also the preset file format."""

    #: "sketch" (a soft pencil-like picture, not layers), "clean" (the subject
    #: as clean lines, no shading), "tone" (filled tone layers), "hatch" (line
    #: layers), "outline", "lines" (a line drawing of the whole photo) or
    #: "regions" (flat regions). A settings object starts as "clean"; the
    #: window and the ``engrave`` command start with DEFAULT_LASER_MODE.
    mode: Literal["sketch", "clean", "tone", "hatch", "outline", "lines", "regions"] = "clean"
    sketch: SketchSettings = field(default_factory=SketchSettings)
    clean: CleanSettings = field(default_factory=CleanSettings)
    prep: PrepSettings = field(default_factory=PrepSettings)
    tone: ToneSettings = field(default_factory=ToneSettings)
    hatch: HatchSettings = field(default_factory=HatchSettings)
    outline: OutlineSettings = field(default_factory=OutlineSettings)
    lines: LineSettings = field(default_factory=LineSettings)
    regions: RegionSettings = field(default_factory=RegionSettings)
    export: ExportSettings = field(default_factory=ExportSettings)

    def validate(self) -> None:
        _check(self.mode in MODES, f"mode must be one of {', '.join(MODES)}, got {self.mode!r}")
        for part in (self.sketch, self.clean, self.prep, self.tone, self.hatch, self.outline, self.lines,
                     self.regions, self.export):
            part.validate()

    # -- JSON ----------------------------------------------------------

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "EngraveSettings":
        settings = _build(cls, data, "settings")
        settings.validate()
        return settings

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "EngraveSettings":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SettingsError(f"preset is not valid JSON: {exc}") from None
        return cls.from_dict(data)

    def save(self, path: str | Path) -> Path:
        from .fileio import atomic_write_text

        return atomic_write_text(path, self.to_json() + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "EngraveSettings":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def _build(cls, data, where: str):
    """Build a settings dataclass from a dict, rejecting unknown keys so a
    typo in a preset is reported instead of silently ignored."""
    if not isinstance(data, dict):
        raise SettingsError(f"{where} must be an object, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise SettingsError(
            f"unknown setting(s) in {where}: {', '.join(unknown)}; "
            f"known settings are: {', '.join(sorted(known))}"
        )
    kwargs = {}
    for name, value in data.items():
        hint = hints.get(name)
        if dataclasses.is_dataclass(hint):
            kwargs[name] = _build(hint, value, f"{where}.{name}")
        else:
            kwargs[name] = value
    try:
        return cls(**kwargs)
    except TypeError as exc:
        raise SettingsError(f"bad {where}: {exc}") from None
