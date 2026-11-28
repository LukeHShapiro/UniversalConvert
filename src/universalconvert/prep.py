"""Turn a picture into the greyscale array that gets traced.

Order of operations in :func:`prepare`: crop, rotate, flips, greyscale
conversion, resampling to the working resolution, auto levels, local
contrast, brightness, contrast, gamma, sharpening, inversion. Every
adjustment is clipped back to [0, 1] as it is applied, so a later step always
sees a valid tone. :func:`prepare_rgb` gives the same picture in colour,
aligned pixel for pixel, with no tonal adjustment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

from . import filters
from .settings import DEFAULT_WIDTH_MM, PrepSettings

_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


@dataclass
class Prepared:
    """A greyscale image with a physical size.

    ``grey`` is float32, shape (height_px, width_px), values in [0, 1] with
    0 = black and 1 = white. Pixel (row r, column c) covers the square
    [c, c+1) x [r, r+1) px, and ``px_per_mm`` converts: x_mm = x_px / px_per_mm.
    ``width_mm`` and ``height_mm`` are the page size; the array covers the
    whole page exactly (width_px == round(width_mm * px_per_mm), likewise
    height), so when a forced page size leaves margins around the picture they
    are filled with white (bare material).
    """

    grey: np.ndarray
    width_mm: float
    height_mm: float
    px_per_mm: float


def _rgba_array(image: Image.Image) -> np.ndarray:
    """Float64 (h, w, 4) array in [0, 1] of any Pillow image."""
    return np.asarray(image.convert("RGBA"), dtype=np.float64) / 255.0


def to_grey(image: Image.Image, background=(255, 255, 255)) -> np.ndarray:
    """Greyscale float32 array in [0, 1] from any Pillow image.

    Transparency is composited onto ``background`` first. Colour is weighted
    by Rec. 709 luma (0.2126 R + 0.7152 G + 0.0722 B) on the sRGB-encoded
    values, which keeps tones looking as they do on screen.
    """
    mode = image.mode
    # High bit depth greyscale would be crushed to 8 bits by convert("RGBA").
    if mode in ("I;16", "I;16L", "I;16B", "I;16N"):
        return np.clip(np.asarray(image, dtype=np.float64) / 65535.0, 0, 1).astype(np.float32)
    if mode == "I":
        arr = np.asarray(image, dtype=np.float64)
        scale = 65535.0 if arr.size and arr.max() > 255 else 255.0
        return np.clip(arr / scale, 0, 1).astype(np.float32)
    if mode == "F":
        arr = np.asarray(image, dtype=np.float64)
        scale = 1.0 if arr.size and arr.max() <= 1.0 else 255.0
        return np.clip(arr / scale, 0, 1).astype(np.float32)

    rgba = _rgba_array(image)
    alpha = rgba[..., 3:4]
    bg = np.asarray(background, dtype=np.float64).reshape(1, 1, 3) / 255.0
    rgb = rgba[..., :3] * alpha + bg * (1.0 - alpha)
    grey = rgb @ _LUMA
    return np.clip(grey, 0.0, 1.0).astype(np.float32)


def _crop_box(w: int, h: int, settings: PrepSettings) -> tuple[int, int, int, int]:
    """Pixel crop box (left, top, right, bottom), at least 1 px each way."""
    if settings.crop is None:
        return 0, 0, w, h
    l, t, r, b = settings.crop
    left = min(max(int(round(l * w)), 0), w - 1)
    top = min(max(int(round(t * h)), 0), h - 1)
    right = min(max(int(round(r * w)), left + 1), w)
    bottom = min(max(int(round(b * h)), top + 1), h)
    return left, top, right, bottom


def _oriented_size(w: int, h: int, settings: PrepSettings) -> tuple[int, int]:
    left, top, right, bottom = _crop_box(w, h, settings)
    cw, ch = right - left, bottom - top
    if settings.rotate in (90, 270):
        cw, ch = ch, cw
    return cw, ch


def page_size_mm(
    image_width_px: int, image_height_px: int, settings: PrepSettings
) -> tuple[float, float]:
    """Physical page size after crop and rotation, following the rules
    documented on PrepSettings.width_mm."""
    cw, ch = _oriented_size(image_width_px, image_height_px, settings)
    wmm, hmm = settings.width_mm, settings.height_mm
    if wmm is not None and hmm is not None:
        return float(wmm), float(hmm)
    if wmm is not None:
        return float(wmm), float(wmm) * ch / cw
    if hmm is not None:
        return float(hmm) * cw / ch, float(hmm)
    return float(DEFAULT_WIDTH_MM), float(DEFAULT_WIDTH_MM) * ch / cw


def _resample(grey: np.ndarray, width: int, height: int, clip: bool = True) -> np.ndarray:
    h, w = grey.shape
    if (w, h) == (width, height):
        return grey
    shrinking = width * height < w * h
    method = Image.LANCZOS if shrinking else Image.BICUBIC
    img = Image.fromarray(np.ascontiguousarray(grey, dtype=np.float32), "F")
    out = np.asarray(img.resize((width, height), method), dtype=np.float32)
    return np.clip(out, 0.0, 1.0) if clip else out


def _orient(image: Image.Image, settings: PrepSettings) -> Image.Image:
    """Crop, rotate and flip, in that order."""
    w0, h0 = image.size
    box = _crop_box(w0, h0, settings)
    if box != (0, 0, w0, h0):
        image = image.crop(box)
    if settings.rotate == 90:
        image = image.transpose(Image.Transpose.ROTATE_270)  # Pillow's 90 is anticlockwise
    elif settings.rotate == 180:
        image = image.transpose(Image.Transpose.ROTATE_180)
    elif settings.rotate == 270:
        image = image.transpose(Image.Transpose.ROTATE_90)
    if settings.flip_h:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if settings.flip_v:
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    return image


#: A photo far larger than the picture being made is first shrunk by a whole
#: factor (Pillow averages blocks of pixels, which is quick and does not
#: alias), leaving at least this many times the size wanted for the careful
#: resampling that follows. Without it a 20-megapixel photo is turned into
#: floating-point numbers at full size just to make an 800-pixel picture.
_PRESHRINK_KEEP = 2.0
_PRESHRINK_MODES = ("L", "LA", "RGB", "RGBA")


def _preshrink(image: Image.Image, pic_w: int, pic_h: int) -> Image.Image:
    """``image`` reduced by a whole factor when it is at least twice
    ``_PRESHRINK_KEEP`` times larger than ``pic_w`` x ``pic_h`` both ways;
    otherwise unchanged. Used identically by prepare() and prepare_rgb(), so
    the grey and the colour picture stay aligned."""
    if image.mode not in _PRESHRINK_MODES:
        return image
    factor = int(min(image.width / (pic_w * _PRESHRINK_KEEP), image.height / (pic_h * _PRESHRINK_KEEP)))
    return image.reduce(factor) if factor >= 2 else image


def _layout(
    w0: int, h0: int, oriented: tuple[int, int], settings: PrepSettings, px_per_mm: float
) -> tuple[float, float, int, int, int, int]:
    """(page_w_mm, page_h_mm, page_w_px, page_h_px, pic_w_px, pic_h_px) for a
    picture of ``w0`` x ``h0`` px, whose cropped and rotated size is ``oriented``."""
    iw, ih = oriented
    wmm, hmm = page_size_mm(w0, h0, settings)
    page_w = max(1, int(round(wmm * px_per_mm)))
    page_h = max(1, int(round(hmm * px_per_mm)))
    if settings.width_mm is not None and settings.height_mm is not None:
        s = min(page_w / iw, page_h / ih)
        pic_w = min(page_w, max(1, int(round(iw * s))))
        pic_h = min(page_h, max(1, int(round(ih * s))))
    else:
        pic_w, pic_h = page_w, page_h
    return wmm, hmm, page_w, page_h, pic_w, pic_h


def prepare(image: Image.Image, settings: PrepSettings, px_per_mm: float) -> Prepared:
    """Apply, in this order: crop, rotate, flips, greyscale conversion,
    resampling to ``px_per_mm`` (antialiased when shrinking; a photo far larger
    than needed is first reduced by a whole factor, see _preshrink), auto levels,
    local contrast, brightness, contrast, gamma, sharpening, inversion.

    Definitions, with v in [0, 1]:
      auto levels: stretch the 1st..99th percentile to 0..1 (no-op on a flat image)
      local contrast: filters.local_contrast with strength ``settings.local_contrast``
      brightness b: v + b
      contrast c:   (v - 0.5) * tan((c + 1) * pi / 4) + 0.5   (c = 0 leaves v unchanged)
      gamma g:      v ** (1 / g)
      invert:       1 - v
    The result is clipped to [0, 1]. ``settings`` is assumed validated.

    Sharpening is an unsharp mask, v + 2 * s * (v - blur(v)), with a 1 px
    Gaussian.
    """
    if not px_per_mm > 0:
        raise ValueError(f"px_per_mm must be positive, got {px_per_mm}")
    w0, h0 = image.size
    image = _orient(image, settings)
    wmm, hmm, page_w, page_h, pic_w, pic_h = _layout(w0, h0, image.size, settings, px_per_mm)
    image = _preshrink(image, pic_w, pic_h)

    grey = to_grey(image, settings.background)
    v = _resample(grey, pic_w, pic_h).astype(np.float64)

    if settings.auto_levels:
        lo, hi = np.percentile(v, [1.0, 99.0])
        if hi - lo > 1e-6:
            v = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
    if settings.local_contrast > 0:
        v = filters.local_contrast(v, settings.local_contrast).astype(np.float64)
    if settings.brightness:
        v = np.clip(v + settings.brightness, 0.0, 1.0)
    if settings.contrast:
        slope = math.tan((settings.contrast + 1.0) * math.pi / 4.0)
        v = np.clip((v - 0.5) * slope + 0.5, 0.0, 1.0)
    if settings.gamma != 1.0:
        v = np.clip(v, 0.0, 1.0) ** (1.0 / settings.gamma)
    if settings.sharpen > 0:
        blurred = ndimage.gaussian_filter(v, 1.0, mode="nearest")
        v = np.clip(v + 2.0 * settings.sharpen * (v - blurred), 0.0, 1.0)
    if settings.invert:
        v = 1.0 - v
    v = np.clip(v, 0.0, 1.0)

    if (pic_w, pic_h) == (page_w, page_h):
        out = v.astype(np.float32)
    else:
        out = np.ones((page_h, page_w), dtype=np.float32)  # bare material
        x0 = (page_w - pic_w) // 2
        y0 = (page_h - pic_h) // 2
        out[y0 : y0 + pic_h, x0 : x0 + pic_w] = v
    return Prepared(grey=out, width_mm=wmm, height_mm=hmm, px_per_mm=float(px_per_mm))


def _to_uint8_keeping_luma(rgb: np.ndarray) -> np.ndarray:
    """Resampling overshoots at hard edges, so some channels leave [0, 1].
    Clipping each channel on its own would change the pixel's luma, and with it
    the alignment with the clipped greyscale picture. Instead the pixel is
    pulled towards its own grey just far enough to fit, which keeps the luma
    (to within one grey level) and changes the colour only where it overshot."""
    y = rgb @ _LUMA
    yc = np.clip(y, 0.0, 1.0)
    d = rgb - y[..., None]  # colour offset, zero luma
    with np.errstate(divide="ignore", invalid="ignore"):
        room = np.where(d > 0, (1.0 - yc[..., None]) / d, np.where(d < 0, -yc[..., None] / d, np.inf))
    k = np.clip(room.min(axis=2), 0.0, 1.0)
    out = yc[..., None] + k[..., None] * d
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def prepare_rgb(image: Image.Image, settings: PrepSettings, px_per_mm: float) -> np.ndarray:
    """The picture in colour, uint8 (height, width, 3), aligned pixel for pixel
    with ``prepare(image, settings, px_per_mm).grey``: the same crop, rotation,
    flips, resampling and placement on the page (bare white where a forced page
    size leaves margins), with transparency composited onto
    ``settings.background``. Where resampling overshoots a hard edge, the pixel
    is desaturated just enough to fit, so its luma still matches the grey. No tonal adjustment is applied (no auto levels,
    brightness, contrast, gamma, sharpening, local contrast or inversion).
    A greyscale source gives three equal channels."""
    if not px_per_mm > 0:
        raise ValueError(f"px_per_mm must be positive, got {px_per_mm}")
    w0, h0 = image.size
    image = _orient(image, settings)
    _, _, page_w, page_h, pic_w, pic_h = _layout(w0, h0, image.size, settings, px_per_mm)
    image = _preshrink(image, pic_w, pic_h)

    if image.mode in ("I;16", "I;16L", "I;16B", "I;16N", "I", "F"):
        g = to_grey(image, settings.background).astype(np.float64)
        rgb = np.repeat(g[..., None], 3, axis=2)
    else:
        rgba = _rgba_array(image)
        alpha = rgba[..., 3:4]
        bg = np.asarray(settings.background, dtype=np.float64).reshape(1, 1, 3) / 255.0
        rgb = rgba[..., :3] * alpha + bg * (1.0 - alpha)
    channels = [_resample(rgb[..., c].astype(np.float32), pic_w, pic_h, clip=False) for c in range(3)]
    pic = _to_uint8_keeping_luma(np.stack(channels, axis=2).astype(np.float64))
    if (pic_w, pic_h) == (page_w, page_h):
        return pic
    out = np.full((page_h, page_w, 3), 255, dtype=np.uint8)
    x0 = (page_w - pic_w) // 2
    y0 = (page_h - pic_h) // 2
    out[y0 : y0 + pic_h, x0 : x0 + pic_w] = pic
    return out
