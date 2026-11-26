"""Length units. Internally everything is millimetres."""

from __future__ import annotations

import re

MM_PER_INCH = 25.4
#: CSS reference pixel: 96 px per inch. This is what SVG means by "px".
CSS_DPI = 96.0
PT_PER_INCH = 72.0

_MM_PER_UNIT = {
    "mm": 1.0,
    "cm": 10.0,
    "m": 1000.0,
    "in": MM_PER_INCH,
    '"': MM_PER_INCH,
    "pt": MM_PER_INCH / PT_PER_INCH,
    "pc": MM_PER_INCH / 6.0,
    "px": MM_PER_INCH / CSS_DPI,
}

_LENGTH_RE = re.compile(
    r"""^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*([a-zA-Z"%]*)\s*$"""
)


class LengthError(ValueError):
    """A length string could not be understood."""


def parse_length_mm(text: str | float | int, default_unit: str = "mm") -> float:
    """Turn ``"150mm"``, ``"6in"``, ``"2.5 cm"`` or a bare number into mm.

    A bare number takes ``default_unit``. Percentages are rejected because a
    length on its own has nothing to be a percentage of.
    """
    if isinstance(text, (int, float)):
        value, unit = float(text), default_unit
    else:
        match = _LENGTH_RE.match(str(text))
        if not match:
            raise LengthError(f"cannot read {text!r} as a length")
        value = float(match.group(1))
        unit = match.group(2).lower() or default_unit
    if unit == "%":
        raise LengthError(f"{text!r} is a percentage, not a length")
    try:
        factor = _MM_PER_UNIT[unit]
    except KeyError:
        known = ", ".join(sorted(k for k in _MM_PER_UNIT if k != '"'))
        raise LengthError(f"unknown unit {unit!r} in {text!r}; use one of: {known}") from None
    return value * factor


def mm_to_px(mm: float, dpi: float) -> float:
    return mm * dpi / MM_PER_INCH


def px_to_mm(px: float, dpi: float) -> float:
    return px * MM_PER_INCH / dpi


def mm_to_pt(mm: float) -> float:
    return mm * PT_PER_INCH / MM_PER_INCH


def pt_to_mm(pt: float) -> float:
    return pt * MM_PER_INCH / PT_PER_INCH


def format_mm(value: float, places: int = 3) -> str:
    """Compact decimal text for a coordinate: no exponent, no trailing zeros,
    never ``-0``."""
    text = f"{value:.{places}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("-0", ""):
        text = "0"
    return text
