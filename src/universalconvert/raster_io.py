"""Reading and writing raster images, including PDF pages and SVG drawings
rendered to pixels.

Reading must cope with real-world files: EXIF orientation is applied, colour
is converted to 8-bit sRGB (honouring an embedded ICC profile when Pillow's
ImageCms can; ignoring a broken profile rather than failing), 16-bit and
palette and CMYK images are converted, and the result is always mode "RGB" or
"RGBA". HEIC/HEIF is read through ``pi_heif`` (decode-only, redistributable);
AVIF and WebP through Pillow itself; PDF pages through ``pypdfium2``; SVG
through ``resvg_py``. Unreadable or truncated files raise ImageReadError with a
message a non-programmer can act on, never a bare library traceback.

Notes on behaviour that is easy to miss:

* PDF and SVG are rendered onto a transparent canvas. ``render_pdf_page`` and
  ``render_svg`` always return "RGBA"; ``load_image`` drops the alpha channel
  of a PDF/SVG render when every pixel is opaque, so it returns "RGB" then.
* Greyscale ("L"/"LA") images are written as greyscale by png, tiff, jpeg,
  bmp and gif; the other formats get RGB(A).
* ``lossless=True`` for AVIF means quality 100 at 4:4:4, which is
  near-lossless (measured: at most a few levels of difference), not exact.
* The PDF writer embeds each page as a Flate-compressed RGB image, so the
  pixels in a PDF written here are exact.
* A multi-size ICO is read as its largest image (frame_count is 1).
"""

from __future__ import annotations

import contextlib
import gzip
import io
import math
import os
import re
import threading
import warnings
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
from PIL import Image, ImageOps

from .fileio import atomic_write_bytes

try:  # decode-only HEIF/HEIC support
    import pi_heif

    pi_heif.register_heif_opener()
except Exception:  # pragma: no cover - environment without pi_heif
    pi_heif = None

try:
    from PIL import ImageCms
except Exception:  # pragma: no cover - Pillow built without lcms
    ImageCms = None

#: Refuse to decode anything larger than this many pixels (about 24000 x 16000).
MAX_PIXELS = 400_000_000

#: Lower-case extensions (with dot) this module can read, grouped by kind.
READ_EXTENSIONS: dict[str, tuple[str, ...]] = {
    "image": (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp",
              ".heic", ".heif", ".avif", ".ico"),
    "pdf": (".pdf",),
    "svg": (".svg",),
}

#: Output format name -> extension. Names are what callers pass as ``format``.
WRITE_FORMATS: dict[str, str] = {
    "png": ".png", "jpeg": ".jpg", "webp": ".webp", "bmp": ".bmp",
    "tiff": ".tif", "gif": ".gif", "avif": ".avif", "ico": ".ico", "pdf": ".pdf",
}

_EXT_TO_FORMAT = {
    ".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".webp": "webp", ".bmp": "bmp",
    ".tif": "tiff", ".tiff": "tiff", ".gif": "gif", ".avif": "avif", ".ico": "ico",
    ".pdf": "pdf",
}

_PIL_LOCK = threading.Lock()


class ImageReadError(Exception):
    """A file could not be read as an image."""


class ImageWriteError(Exception):
    """An image could not be written in the requested format."""


@dataclass
class LoadedImage:
    image: Image.Image          # mode "RGB" or "RGBA", 8 bits, orientation applied, sRGB
    source: Path
    kind: str                   # "image", "pdf" or "svg"
    format: str                 # e.g. "JPEG", "PNG", "HEIF", "PDF", "SVG"
    frame: int                  # zero-based frame or page that was loaded
    frame_count: int            # frames or pages in the file
    dpi: tuple[float, float] | None  # from metadata; for pdf/svg the render dpi


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def kind_of(path: str | os.PathLike) -> str | None:
    """"image", "pdf" or "svg" from the file extension, or None if unsupported."""
    ext = Path(path).suffix.lower()
    for kind, exts in READ_EXTENSIONS.items():
        if ext in exts:
            return kind
    return None


@contextlib.contextmanager
def _pillow_unbounded():
    """Turn off Pillow's own (much smaller) decompression-bomb limit while we
    apply ``max_pixels`` ourselves. Pillow's limit is a module global, so this
    is serialised with a lock."""
    with _PIL_LOCK:
        old = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                yield
        finally:
            Image.MAX_IMAGE_PIXELS = old


def _check_file(path: Path) -> None:
    try:
        if not path.exists():
            raise ImageReadError(f"The file '{path.name}' does not exist.")
        if not path.is_file():
            raise ImageReadError(f"'{path.name}' is not a file.")
        if path.stat().st_size == 0:
            raise ImageReadError(f"The file '{path.name}' is empty (0 bytes).")
    except OSError as exc:
        raise ImageReadError(f"The file '{path.name}' cannot be accessed: {exc.strerror or exc}.") from exc


def _unsupported(path: Path) -> ImageReadError:
    exts = sorted(e for group in READ_EXTENSIONS.values() for e in group)
    return ImageReadError(
        f"'{path.name}' is not a supported file type. Supported types: {', '.join(exts)}."
    )


def _too_big(path: Path, w: int, h: int, max_pixels: int) -> ImageReadError:
    return ImageReadError(
        f"'{path.name}' is {w} x {h} pixels ({w * h:,} in total), which is more than the "
        f"limit of {max_pixels:,} pixels. Use a smaller image or lower the resolution."
    )


def _damaged(path: Path, what: str, exc: BaseException | None = None) -> ImageReadError:
    detail = f" ({exc})" if exc is not None and str(exc) else ""
    return ImageReadError(
        f"'{path.name}' could not be read as {what}. The file may be damaged, "
        f"incomplete or not really that type of file{detail}."
    )


def _clean_dpi(value) -> tuple[float, float] | None:
    try:
        x, y = float(value[0]), float(value[1])
    except Exception:
        return None
    if not (math.isfinite(x) and math.isfinite(y)) or x <= 1.0 or y <= 1.0:
        return None  # dpi of 1 (or 0) means "aspect ratio only", not a resolution
    return (x, y)


# --------------------------------------------------------------------------
# colour conversion
# --------------------------------------------------------------------------
def _scale_to_u8(arr: np.ndarray) -> np.ndarray:
    """Greyscale array of any integer/float type -> uint8."""
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype.kind == "f":
        mx = float(np.nanmax(arr)) if arr.size else 0.0
        a = np.nan_to_num(arr, nan=0.0)
        a = a * 255.0 if mx <= 1.0 else a
        return np.clip(np.rint(a), 0, 255).astype(np.uint8)
    a = arr.astype(np.int64)
    mx = int(a.max()) if a.size else 0
    if mx <= 255 and arr.dtype.kind != "u":
        return np.clip(a, 0, 255).astype(np.uint8)  # 32-bit "I" holding 8-bit values
    top = 65535 if mx <= 65535 else mx
    a = np.clip(a, 0, top)
    return ((a * 255 + top // 2) // top).astype(np.uint8)


def _icc_transform(im: Image.Image, icc: bytes) -> Image.Image:
    """Convert ``im`` (RGB, RGBA or CMYK) from the embedded profile to sRGB.
    Returns the image unchanged if the profile is unusable."""
    if ImageCms is None or not icc:
        return im
    try:
        src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        space = (src.profile.xcolor_space or "").strip().upper()
        want = {"RGB": "RGB", "RGBA": "RGB", "CMYK": "CMYK"}.get(im.mode)
        if want is None or space != want:
            return im
        if space == "RGB":
            desc = (ImageCms.getProfileDescription(src) or "").lower()
            if "srgb" in desc:
                return im
        dst = ImageCms.createProfile("sRGB")
        if im.mode == "RGBA":
            alpha = im.getchannel("A")
            rgb = ImageCms.profileToProfile(im.convert("RGB"), src, dst, outputMode="RGB",
                                            renderingIntent=ImageCms.Intent.PERCEPTUAL)
            if rgb is None:
                return im
            rgb.putalpha(alpha)
            return rgb
        out = ImageCms.profileToProfile(im, src, dst, outputMode="RGB",
                                        renderingIntent=ImageCms.Intent.PERCEPTUAL)
        return out if out is not None else im
    except Exception:
        return im  # broken profile: carry on with the unmanaged pixels


def _to_rgb_or_rgba(im: Image.Image, icc: bytes | None = None) -> Image.Image:
    """Any Pillow image -> 8-bit "RGB" or "RGBA"."""
    mode = im.mode
    if mode == "CMYK":
        if icc:
            im = _icc_transform(im, icc)
        return im if im.mode == "RGB" else im.convert("RGB")
    if mode in ("RGB", "RGBA"):
        out = im
    elif mode in ("RGBa", "LA", "La", "PA"):
        out = im.convert("RGBA")
    elif mode in ("1", "L"):
        out = im.convert("RGB")
    elif mode == "P":
        out = im.convert("RGBA" if "transparency" in im.info else "RGB")
    elif mode in ("I", "F") or mode.startswith("I;16"):
        if mode.startswith("I;16"):
            arr = np.asarray(im).astype(np.uint16)
        else:
            arr = np.asarray(im)
        out = Image.fromarray(_scale_to_u8(arr), "L").convert("RGB")
    elif mode in ("YCbCr", "LAB", "HSV"):
        out = im.convert("RGB")
    else:
        try:
            out = im.convert("RGBA" if "A" in mode else "RGB")
        except Exception:
            out = im.convert("RGB")
    if icc and out.mode in ("RGB", "RGBA") and mode not in ("1", "L", "I", "F"):
        out = _icc_transform(out, icc)
    return out


def flatten_alpha(image: Image.Image, background: Sequence[int] = (255, 255, 255)) -> Image.Image:
    """Composite an image with transparency onto a solid colour; returns "RGB".
    Images without alpha are returned converted to "RGB"."""
    has_alpha = (
        image.mode in ("RGBA", "LA", "La", "RGBa", "PA")
        or (image.mode in ("P", "L", "1", "RGB") and "transparency" in image.info)
    )
    if not has_alpha:
        return image if image.mode == "RGB" else _to_rgb_or_rgba(image).convert("RGB")
    rgba = image.convert("RGBA")
    bg = tuple(int(v) for v in list(background)[:3])
    if len(bg) < 3:
        bg = (bg + (bg[-1] if bg else 255,) * 3)[:3]
    canvas = Image.new("RGBA", rgba.size, bg + (255,))
    canvas.alpha_composite(rgba)
    return canvas.convert("RGB")


# --------------------------------------------------------------------------
# raster decoding
# --------------------------------------------------------------------------
def _open_pil(path: Path) -> Image.Image:
    try:
        with _pillow_unbounded():
            return Image.open(path)
    except ImageReadError:
        raise
    except Exception as exc:
        raise _damaged(path, "an image", exc) from exc


def _frames_in(im: Image.Image) -> int:
    try:
        return max(1, int(getattr(im, "n_frames", 1)))
    except Exception:
        return 1


def _decode_frame(im: Image.Image, path: Path, frame: int, count: int, max_pixels: int) -> LoadedImage:
    """Decode one frame of an already-open Pillow image."""
    fmt = im.format or "image"
    try:
        with _pillow_unbounded():
            if count > 1:
                im.seek(frame)
            w, h = im.size
            if w * h > max_pixels:
                raise _too_big(path, w, h, max_pixels)
            info = dict(im.info)
            icc = info.get("icc_profile")
            dpi = _clean_dpi(info.get("dpi"))
            im.load()
            work = ImageOps.exif_transpose(im)
            if work is None:
                work = im.copy()
            if work.mode == "P" and "transparency" not in work.info and "transparency" in info:
                work.info["transparency"] = info["transparency"]
            out = _to_rgb_or_rgba(work, icc if isinstance(icc, bytes) else None)
            out.load()
    except ImageReadError:
        raise
    except Exception as exc:
        raise _damaged(path, f"a {fmt} image" if im.format else "an image", exc) from exc
    return LoadedImage(image=out, source=path, kind="image", format=fmt, frame=frame,
                       frame_count=count, dpi=dpi)


def _load_raster(path: Path, frame: int, max_pixels: int) -> LoadedImage:
    im = _open_pil(path)
    try:
        count = _frames_in(im)
        if not 0 <= frame < count:
            raise ImageReadError(
                f"'{path.name}' has {count} frame(s); frame {frame} does not exist."
            )
        return _decode_frame(im, path, frame, count, max_pixels)
    finally:
        im.close()


# --------------------------------------------------------------------------
# PDF
# --------------------------------------------------------------------------
def _open_pdf(path: Path):
    try:
        import pypdfium2 as pdfium

        return pdfium.PdfDocument(str(path))
    except Exception as exc:
        text = str(exc).lower()
        if "password" in text:
            raise ImageReadError(f"'{path.name}' is a password-protected PDF and cannot be opened.") from exc
        raise _damaged(path, "a PDF document", exc) from exc


def _pdf_page_count(path: Path) -> int:
    doc = _open_pdf(path)
    try:
        return len(doc)
    finally:
        doc.close()


def render_pdf_page(
    path: str | os.PathLike, page: int = 0, *, dpi: float = 300.0, max_pixels: int = MAX_PIXELS
) -> Image.Image:
    """Render one PDF page to an "RGBA" image at ``dpi``."""
    p = Path(path)
    _check_file(p)
    if not dpi > 0:
        raise ImageReadError(f"The render resolution must be positive, got {dpi}.")
    doc = _open_pdf(p)
    try:
        count = len(doc)
        if not 0 <= page < count:
            raise ImageReadError(f"'{p.name}' has {count} page(s); page {page} does not exist.")
        pg = doc[page]
        try:
            wpt, hpt = pg.get_size()
            scale = dpi / 72.0
            w = max(1, int(round(wpt * scale)))
            h = max(1, int(round(hpt * scale)))
            if w * h > max_pixels:
                raise _too_big(p, w, h, max_pixels)
            bitmap = pg.render(scale=scale, fill_color=(255, 255, 255, 0))
            img = bitmap.to_pil()
        finally:
            pg.close()
    except ImageReadError:
        raise
    except Exception as exc:
        raise _damaged(p, f"page {page + 1} of a PDF", exc) from exc
    finally:
        doc.close()
    img = img.convert("RGBA")
    if img.size != (w, h):  # pdfium rounds up; keep the size we promise
        img = img.resize((w, h), Image.Resampling.LANCZOS)
    return img


# --------------------------------------------------------------------------
# SVG
# --------------------------------------------------------------------------
_SVG_NS = "http://www.w3.org/2000/svg"
_UNIT_PX = {"": 1.0, "px": 1.0, "in": 96.0, "cm": 96.0 / 2.54, "mm": 96.0 / 25.4,
            "q": 96.0 / 25.4 / 4.0, "pt": 96.0 / 72.0, "pc": 16.0}
_LEN_RE = re.compile(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*([a-zA-Z%]*)\s*$")


def _abs_len(text: str | None) -> float | None:
    """CSS px for an absolute length; None for missing, percentage, em/ex or junk."""
    if text is None:
        return None
    m = _LEN_RE.match(text)
    if not m:
        return None
    unit = m.group(2).lower()
    if unit not in _UNIT_PX:
        return None
    v = float(m.group(1)) * _UNIT_PX[unit]
    return v if v > 0 else None


def _viewbox(text: str | None):
    if not text:
        return None
    parts = [t for t in re.split(r"[\s,]+", text.strip()) if t]
    if len(parts) != 4:
        return None
    try:
        vb = tuple(float(t) for t in parts)
    except ValueError:
        return None
    return vb if vb[2] > 0 and vb[3] > 0 else None


def _svg_css_size(root: ET.Element) -> tuple[float, float, tuple | None]:
    """(width, height) in CSS px (1/96 inch) and the viewBox, if any."""
    w = _abs_len(root.get("width"))
    h = _abs_len(root.get("height"))
    vb = _viewbox(root.get("viewBox"))
    if w and h:
        return w, h, vb
    if vb:
        if w:
            return w, w * vb[3] / vb[2], vb
        if h:
            return h * vb[2] / vb[3], h, vb
        return vb[2], vb[3], vb
    return w or 300.0, h or 150.0, None  # CSS replaced-element default


def render_svg(
    path: str | os.PathLike, *, dpi: float = 300.0, max_pixels: int = MAX_PIXELS
) -> Image.Image:
    """Render an SVG file to an "RGBA" image at ``dpi``."""
    p = Path(path)
    _check_file(p)
    if not dpi > 0:
        raise ImageReadError(f"The render resolution must be positive, got {dpi}.")
    try:
        data = p.read_bytes()
        if data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
    except Exception as exc:
        raise _damaged(p, "an SVG drawing", exc) from exc
    try:
        names = [ns for _ev, ns in ET.iterparse(io.BytesIO(data), events=("start-ns",))]
        for prefix, uri in names:
            try:
                ET.register_namespace(prefix, uri)
            except ValueError:
                pass
        root = ET.fromstring(data)
    except Exception as exc:
        raise _damaged(p, "an SVG drawing", exc) from exc
    if root.tag not in (f"{{{_SVG_NS}}}svg", "svg"):
        raise _damaged(p, "an SVG drawing")
    wcss, hcss, vb = _svg_css_size(root)
    w = max(1, int(round(wcss / 96.0 * dpi)))
    h = max(1, int(round(hcss / 96.0 * dpi)))
    if w * h > max_pixels:
        raise _too_big(p, w, h, max_pixels)
    # Give the renderer a document whose intrinsic size is exactly w x h CSS px,
    # so it draws 1:1 and the pixel size is exact (it would otherwise round the
    # 96 dpi size first and be off by a pixel for most millimetre sizes).
    if vb is None:
        root.set("viewBox", f"0 0 {wcss:.9g} {hcss:.9g}")
        root.set("preserveAspectRatio", "none")
    root.set("width", str(w))
    root.set("height", str(h))
    text = ET.tostring(root, encoding="unicode")
    try:
        import resvg_py

        png = resvg_py.svg_to_bytes(
            svg_string=text,
            dpi=96.0,
            skip_system_fonts=("<text" not in text),
            resources_dir=str(p.parent),
        )
        with _pillow_unbounded():
            img = Image.open(io.BytesIO(png))
            img.load()
    except Exception as exc:
        raise _damaged(p, "an SVG drawing", exc) from exc
    img = img.convert("RGBA")
    if img.size != (w, h):
        img = img.resize((w, h), Image.Resampling.LANCZOS)
    return img


def _drop_opaque_alpha(img: Image.Image) -> Image.Image:
    if img.mode == "RGBA":
        lo, _hi = img.getchannel("A").getextrema()
        if lo == 255:
            return img.convert("RGB")
    return img


# --------------------------------------------------------------------------
# public reading API
# --------------------------------------------------------------------------
def frame_count(path: str | os.PathLike) -> int:
    """Frames (GIF, TIFF, WebP, HEIF) or pages (PDF) in the file; 1 otherwise."""
    p = Path(path)
    kind = kind_of(p)
    if kind is None:
        raise _unsupported(p)
    _check_file(p)
    if kind == "svg":
        return 1
    if kind == "pdf":
        return _pdf_page_count(p)
    im = _open_pil(p)
    try:
        return _frames_in(im)
    finally:
        im.close()


def load_image(
    path: str | os.PathLike,
    *,
    frame: int = 0,
    render_dpi: float = 300.0,
    max_pixels: int = MAX_PIXELS,
) -> LoadedImage:
    """Load one frame or page.

    ``render_dpi`` applies only to PDF and SVG, which have no pixels of their
    own: a PDF page 8.5 in wide renders 2550 px wide at 300 dpi; an SVG's
    physical size (width/height with units, else 96 px per inch) is honoured
    the same way. Transparent PDF/SVG backgrounds stay transparent (RGBA).
    Raises ImageReadError for a missing, unsupported, corrupt or oversized
    file, or a frame index out of range.
    """
    p = Path(path)
    kind = kind_of(p)
    if kind is None:
        raise _unsupported(p)
    _check_file(p)
    if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
        raise ImageReadError(f"Frame number must be zero or more, got {frame!r}.")
    if kind == "image":
        return _load_raster(p, frame, max_pixels)
    if kind == "pdf":
        count = _pdf_page_count(p)
        img = render_pdf_page(p, frame, dpi=render_dpi, max_pixels=max_pixels)
        return LoadedImage(_drop_opaque_alpha(img), p, "pdf", "PDF", frame, count,
                           (float(render_dpi), float(render_dpi)))
    if frame != 0:
        raise ImageReadError(f"'{p.name}' is an SVG drawing with a single frame; frame {frame} does not exist.")
    img = render_svg(p, dpi=render_dpi, max_pixels=max_pixels)
    return LoadedImage(_drop_opaque_alpha(img), p, "svg", "SVG", 0, 1,
                       (float(render_dpi), float(render_dpi)))


def iter_frames(
    path: str | os.PathLike, *, render_dpi: float = 300.0, max_pixels: int = MAX_PIXELS
) -> Iterator[LoadedImage]:
    """Every frame or page of a file, in order."""
    p = Path(path)
    kind = kind_of(p)
    if kind is None:
        raise _unsupported(p)
    _check_file(p)
    if kind != "image":
        count = frame_count(p)
        for i in range(count):
            yield load_image(p, frame=i, render_dpi=render_dpi, max_pixels=max_pixels)
        return
    im = _open_pil(p)
    try:
        count = _frames_in(im)
        for i in range(count):
            yield _decode_frame(im, p, i, count, max_pixels)
    finally:
        im.close()


# --------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------
def _pdf_bytes(pages: Sequence[Image.Image], dpi: float) -> bytes:
    """A minimal PDF with one full-page RGB image per page (Flate, lossless)."""
    objs: list[bytes] = []  # object n is objs[n-1]

    def add(b: bytes) -> int:
        objs.append(b)
        return len(objs)

    add(b"")  # 1: catalog, filled below
    add(b"")  # 2: page tree, filled below
    kids = []
    for img in pages:
        w, h = img.size
        wpt, hpt = w * 72.0 / dpi, h * 72.0 / dpi
        stream = zlib.compress(img.tobytes(), 6)
        im_id = add(
            f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB "
            f"/BitsPerComponent 8 /Filter /FlateDecode /Length {len(stream)} >>\nstream\n".encode()
            + stream + b"\nendstream"
        )
        content = f"q {wpt:.6f} 0 0 {hpt:.6f} 0 0 cm /Im0 Do Q".encode()
        c_id = add(f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream")
        pg_id = add(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {wpt:.6f} {hpt:.6f}] "
            f"/Resources << /XObject << /Im0 {im_id} 0 R >> >> /Contents {c_id} 0 R >>".encode()
        )
        kids.append(pg_id)
    objs[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objs[1] = (f"<< /Type /Pages /Count {len(kids)} /Kids ["
               + " ".join(f"{k} 0 R" for k in kids) + "] >>").encode()
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for n, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def images_to_pdf(
    images: Sequence[Image.Image],
    path: str | os.PathLike,
    *,
    dpi: float = 300.0,
    background: Sequence[int] = (255, 255, 255),
) -> Path:
    """One PDF with one page per image; each page's physical size is the
    image's pixel size at ``dpi``."""
    images = list(images)
    if not images:
        raise ImageWriteError("There are no images to put in the PDF.")
    if not (isinstance(dpi, (int, float)) and dpi > 0 and math.isfinite(dpi)):
        raise ImageWriteError(f"The PDF resolution must be a positive number, got {dpi!r}.")
    try:
        pages = [flatten_alpha(_to_rgb_or_rgba(im) if im.mode not in ("RGB", "RGBA") else im,
                               background).convert("RGB") for im in images]
        data = _pdf_bytes(pages, float(dpi))
        return atomic_write_bytes(path, data)
    except ImageWriteError:
        raise
    except Exception as exc:
        raise ImageWriteError(f"Could not write the PDF '{Path(path).name}': {exc}") from exc


def _square_for_ico(img: Image.Image) -> Image.Image:
    """ICO entries are square; pad (never stretch) a non-square image."""
    w, h = img.size
    if w == h:
        return img
    side = max(w, h)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def save_image(
    image: Image.Image,
    path: str | os.PathLike,
    *,
    format: str | None = None,
    quality: int = 90,
    lossless: bool = False,
    dpi: float | tuple[float, float] | None = None,
    background: Sequence[int] = (255, 255, 255),
    ico_sizes: Sequence[int] = (16, 24, 32, 48, 64, 128, 256),
) -> Path:
    """Write ``image`` in a WRITE_FORMATS format (default: from the extension).

    Formats without transparency (jpeg, bmp, pdf) are flattened onto
    ``background``; the others keep alpha. ``quality`` (1-100) applies to jpeg,
    webp and avif; ``lossless`` to webp and avif. ``dpi`` is stored where the
    format can hold it. The write is atomic (see fileio.atomic_write_bytes).
    Raises ImageWriteError for an unknown format or a failed encode.
    """
    target = Path(path)
    fmt = (format or _EXT_TO_FORMAT.get(target.suffix.lower()) or "").lower()
    fmt = {"jpg": "jpeg", "tif": "tiff"}.get(fmt, fmt)
    if fmt not in WRITE_FORMATS:
        what = f"'{format}'" if format else f"the extension '{target.suffix}'"
        raise ImageWriteError(
            f"Cannot write {what}. Supported formats: {', '.join(sorted(WRITE_FORMATS))}."
        )
    if not isinstance(quality, int) or isinstance(quality, bool) or not 1 <= quality <= 100:
        raise ImageWriteError(f"Quality must be a whole number from 1 to 100, got {quality!r}.")
    if dpi is not None:
        try:
            dpi_xy = (float(dpi), float(dpi)) if not isinstance(dpi, (tuple, list)) \
                else (float(dpi[0]), float(dpi[1]))
        except Exception as exc:
            raise ImageWriteError(f"Resolution (dpi) must be a number or a pair of numbers, got {dpi!r}.") from exc
        if not all(math.isfinite(v) and v > 0 for v in dpi_xy):
            raise ImageWriteError(f"Resolution (dpi) must be positive, got {dpi!r}.")
    else:
        dpi_xy = None

    if fmt == "pdf":
        return images_to_pdf([image], target, dpi=(dpi_xy[0] if dpi_xy else 300.0),
                             background=background)

    try:
        img = _prepare_for(image, fmt, background)
        buf = io.BytesIO()
        params: dict = {}
        if fmt == "png":
            if dpi_xy:
                params["dpi"] = dpi_xy
            params["compress_level"] = 6
            pil_fmt = "PNG"
        elif fmt == "jpeg":
            params.update(quality=quality, optimize=True)
            if dpi_xy:
                params["dpi"] = dpi_xy
            pil_fmt = "JPEG"
        elif fmt == "webp":
            if lossless:
                params.update(lossless=True, quality=100, exact=True)
            else:
                params["quality"] = quality
            pil_fmt = "WEBP"
        elif fmt == "bmp":
            if dpi_xy:
                params["dpi"] = dpi_xy
            pil_fmt = "BMP"
        elif fmt == "tiff":
            params["compression"] = "tiff_adobe_deflate"
            if dpi_xy:
                params["dpi"] = dpi_xy
            pil_fmt = "TIFF"
        elif fmt == "gif":
            pil_fmt = "GIF"
        elif fmt == "avif":
            if lossless:
                params.update(quality=100, subsampling="4:4:4")
            else:
                params["quality"] = quality
            pil_fmt = "AVIF"
        else:  # ico
            rgba = _square_for_ico(img.convert("RGBA"))
            side = rgba.size[0]
            sizes = sorted({int(s) for s in ico_sizes if 1 <= int(s) <= 256})
            if not sizes:
                raise ImageWriteError("ico_sizes must contain at least one size from 1 to 256.")
            if side > 256:
                rgba = rgba.resize((256, 256), Image.Resampling.LANCZOS)
                side = 256
            keep = [s for s in sizes if s <= side] or [side]
            img = rgba
            params["sizes"] = [(s, s) for s in keep]
            pil_fmt = "ICO"
        img.save(buf, pil_fmt, **params)
        return atomic_write_bytes(target, buf.getvalue())
    except ImageWriteError:
        raise
    except Exception as exc:
        raise ImageWriteError(f"Could not write '{target.name}' as {fmt.upper()}: {exc}") from exc


def _prepare_for(image: Image.Image, fmt: str, background: Sequence[int]) -> Image.Image:
    """Bring an image to a mode the target encoder takes."""
    grey_ok = fmt in ("png", "tiff", "jpeg", "bmp", "gif")
    if image.mode == "L" and grey_ok:
        return image
    if image.mode == "LA" and fmt in ("png", "tiff"):
        return image
    if image.mode not in ("RGB", "RGBA"):
        has_alpha = image.mode in ("LA", "La", "RGBa", "PA") or "transparency" in image.info
        if image.mode in ("1", "L") and not has_alpha and grey_ok:
            return image.convert("L")
        image = _to_rgb_or_rgba(image)
    if fmt in ("jpeg", "bmp", "pdf"):
        return flatten_alpha(image, background)
    return image
