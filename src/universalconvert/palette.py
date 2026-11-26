"""Colours given to layers in exported files.

Laser software separates operations by colour, so each layer needs a colour
that is unmistakably different from every other. The list below is LightBurn's
own layer palette (layers 00-29, from LightBurn's documentation), so in
LightBurn each of our layers lands exactly on one of its layers; in any other
program they are simply 30 well-separated colours. LightBurn's two tool-layer
colours are deliberately absent because tool layers are never sent to the laser.
"""

from __future__ import annotations

from .model import Color

#: LightBurn layer number -> colour.
LIGHTBURN_LAYERS: dict[str, Color] = {
    "00": (0, 0, 0), "01": (0, 0, 255), "02": (255, 0, 0), "03": (0, 224, 0),
    "04": (208, 208, 0), "05": (255, 128, 0), "06": (0, 224, 224), "07": (255, 0, 255),
    "08": (180, 180, 180), "09": (0, 0, 160), "10": (160, 0, 0), "11": (0, 160, 0),
    "12": (160, 160, 0), "13": (192, 128, 0), "14": (0, 160, 255), "15": (160, 0, 160),
    "16": (128, 128, 128), "17": (125, 135, 185), "18": (187, 119, 132), "19": (74, 111, 227),
    "20": (211, 63, 106), "21": (140, 215, 140), "22": (240, 185, 141), "23": (246, 196, 225),
    "24": (250, 158, 212), "25": (80, 10, 120), "26": (180, 90, 0), "27": (0, 71, 84),
    "28": (134, 250, 136), "29": (255, 219, 102),
}

# Order in which colours are handed out, lightest band first. Strong, mutually
# distinct colours come first; the pale and grey ones are kept for last.
_ORDER = [
    "14", "03", "04", "05", "07", "02", "01", "15", "11", "10", "09", "13", "06", "12",
    "19", "20", "25", "26", "27", "21", "17", "18", "22", "24", "28", "29", "23", "16", "08",
]


def layer_colors(count: int) -> list[Color]:
    """``count`` distinct colours for layers ordered lightest to darkest.

    The darkest layer is always black (LightBurn layer 00), which is the layer
    people expect to hold the heaviest burn.
    """
    if count < 0:
        raise ValueError("count cannot be negative")
    if count > len(_ORDER) + 1:
        raise ValueError(f"at most {len(_ORDER) + 1} distinct layer colours are available, asked for {count}")
    if count == 0:
        return []
    return [LIGHTBURN_LAYERS[key] for key in _ORDER[: count - 1]] + [LIGHTBURN_LAYERS["00"]]


def hex_color(color: Color) -> str:
    return "#{:02x}{:02x}{:02x}".format(*color)


def lightburn_layer(color: Color) -> str | None:
    """LightBurn's layer number for a colour, or None if it is not one of its
    palette colours."""
    for key, value in LIGHTBURN_LAYERS.items():
        if value == tuple(color):
            return key
    return None
