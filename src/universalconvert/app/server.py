"""Local web server and JSON API behind the UniversalConvert window.

Everything the window does goes through here, so everything can be tested over
plain HTTP. The server listens on 127.0.0.1 only. A random token is created
each time it starts and is embedded in the page it serves; every /api/ call
must send it back in the X-UC-Token header.

Start it alone, for development in an ordinary browser::

    python -m universalconvert.app.server --port 8765
"""

from __future__ import annotations

import argparse
import base64
import copy
import dataclasses
import io
import json
import logging
import mimetypes
import os
import secrets
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, unquote, urlsplit

from .. import APP_NAME, __version__, convert, raster_io
from .. import sketch
from ..settings import DEFAULT_LASER_MODE, MODES, EngraveSettings, SettingsError

log = logging.getLogger("universalconvert.app")

STATIC_DIR = Path(__file__).resolve().parent / "static"
#: Engraving styles in the order the window lists them. Any style the engine
#: gains later is appended, so the list never falls behind settings.MODES.
_MODE_ORDER = ("sketch", "clean", "tone", "hatch", "lines", "regions", "outline")
LASER_MODES = tuple(m for m in _MODE_ORDER if m in MODES) + tuple(m for m in MODES if m not in _MODE_ORDER)
LASER_TARGETS = tuple(f"laser:{m}" for m in LASER_MODES)
MAX_BODY_BYTES = 8 * 1024 * 1024
#: The longest side, in pixels, the cached copy of a picture keeps for previews.
PREVIEW_SOURCE_PX = 2400
PREVIEW_CACHE_SIZE = 4
PREVIEW_DPI = 200.0

DEFAULT_PREFS = {
    "units": "in",
    "out_dir": None,
    "overwrite": "rename",
    "engrave": None,
}

_FORMAT_NAMES = {
    ".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".bmp": "BMP", ".gif": "GIF",
    ".tif": "TIFF", ".tiff": "TIFF", ".webp": "WebP", ".heic": "HEIC", ".heif": "HEIC",
    ".avif": "AVIF", ".ico": "ICO", ".pdf": "PDF", ".svg": "SVG", ".dxf": "DXF",
}


class ApiError(Exception):
    """A request that cannot be done. The message is shown to the person."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.status = status


# --------------------------------------------------------------------------
# preferences
# --------------------------------------------------------------------------
def default_home() -> Path:
    override = os.environ.get("UNIVERSALCONVERT_HOME")
    if override:
        return Path(override)
    base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    return Path(base) / "UniversalConvert"


class Prefs:
    """Preferences kept as JSON in the home folder. Reads never fail: a
    missing or damaged file gives the defaults."""

    def __init__(self, home: Path):
        self.path = Path(home) / "prefs.json"
        self._lock = threading.Lock()

    def load(self) -> dict:
        data = dict(DEFAULT_PREFS)
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for key in DEFAULT_PREFS:
                    if key in raw:
                        data[key] = raw[key]
        except (OSError, ValueError):
            pass
        try:
            return self._checked(data)
        except ApiError:
            return dict(DEFAULT_PREFS)

    @staticmethod
    def _checked(data: dict) -> dict:
        if data["units"] not in ("in", "mm"):
            raise ApiError("Units must be inches or millimetres.")
        if data["overwrite"] not in ("rename", "overwrite", "skip"):
            raise ApiError("The choice for files that already exist must be keep both, replace or skip.")
        if data["out_dir"] is not None and not isinstance(data["out_dir"], str):
            raise ApiError("The output folder must be a path or empty.")
        if data["engrave"] is not None:
            if not isinstance(data["engrave"], dict):
                raise ApiError("The saved engraving settings are not valid.")
            try:
                EngraveSettings.from_dict(data["engrave"])
            except SettingsError as exc:
                raise ApiError(str(exc)) from None
        return data

    def update(self, changes: dict) -> dict:
        if not isinstance(changes, dict):
            raise ApiError("Preferences must be an object.")
        with self._lock:
            data = self.load()
            for key, value in changes.items():
                if key in DEFAULT_PREFS:
                    data[key] = value
            data = self._checked(data)
            from ..fileio import atomic_write_text

            try:
                atomic_write_text(self.path, json.dumps(data, indent=2) + "\n")
            except OSError as exc:
                raise ApiError(f"Your preferences could not be saved: {exc.strerror or exc}.", 500) from None
            return data


# --------------------------------------------------------------------------
# describing files
# --------------------------------------------------------------------------
def _fmt_length(mm: float, units: str) -> str:
    return f"{mm:.1f}" if units == "mm" else f"{mm / 25.4:.2f}"


def _fmt_size(w_mm: float, h_mm: float, units: str) -> str:
    return f"{_fmt_length(w_mm, units)} x {_fmt_length(h_mm, units)} {'mm' if units == 'mm' else 'in'}"


def _count_text(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


def laser_targets_for(kind: str | None, targets: list[str]) -> list[str]:
    """Pictures and PDFs reach SVG and DXF only through the engraving
    settings, so those two become the laser choices, one per style."""
    if kind in ("image", "pdf"):
        return [t for t in targets if t not in ("svg", "dxf")] + list(LASER_TARGETS)
    return targets


def _describe_image(path: Path, units: str) -> tuple[str, int]:
    im = raster_io._open_pil(path)
    try:
        w, h = im.size
        try:
            if int(im.getexif().get(274, 1)) in (5, 6, 7, 8):
                w, h = h, w
        except Exception:
            pass
        frames = raster_io._frames_in(im)
    finally:
        im.close()
    text = f"{w} x {h} px"
    if frames > 1:
        text += f", {_count_text(frames, 'picture')}"
    return text, frames


def _describe_pdf(path: Path, units: str) -> tuple[str, int]:
    doc = raster_io._open_pdf(path)
    try:
        count = len(doc)
        if count == 0:
            raise raster_io.ImageReadError(f"'{path.name}' has no pages.")
        page = doc[0]
        try:
            wpt, hpt = page.get_size()
        finally:
            page.close()
    finally:
        doc.close()
    text = _fmt_size(wpt * 25.4 / 72.0, hpt * 25.4 / 72.0, units)
    if count > 1:
        text += f", {_count_text(count, 'page')}"
    return text, count


def _describe_svg(path: Path, units: str) -> tuple[str, int]:
    import gzip

    try:
        data = path.read_bytes()
        if data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
        root = ET.fromstring(data)
    except Exception:
        raise raster_io.ImageReadError(f"'{path.name}' could not be read as an SVG drawing. It may be damaged.") from None
    wcss, hcss, _vb = raster_io._svg_css_size(root)
    return _fmt_size(wcss * 25.4 / 96.0, hcss * 25.4 / 96.0, units), 1


def _describe_dxf(path: Path, units: str) -> tuple[str, int]:
    from ..importers.dxf_in import read_dxf

    doc = read_dxf(path)
    return _fmt_size(doc.width_mm, doc.height_mm, units), 1


def describe_file(path: Path, units: str = "in") -> dict:
    """One row of the file list. Never raises: a file that cannot be used
    comes back with ``error`` set and no targets."""
    item = {
        "path": str(path), "name": path.name, "kind": None,
        "format": _FORMAT_NAMES.get(path.suffix.lower(), path.suffix.lstrip(".").upper()),
        "detail": "", "frames": 1, "targets": [], "error": None,
    }
    try:
        if not path.exists():
            item["error"] = "This file was not found. It may have been moved or deleted."
            return item
        kind = convert.input_kind(path)
        item["kind"] = kind
        if kind is None:
            ext = path.suffix or "without a name ending"
            item["error"] = f"This kind of file cannot be converted ({ext})."
            return item
        raster_io._check_file(path)
        describer = {"image": _describe_image, "pdf": _describe_pdf,
                     "svg": _describe_svg, "dxf": _describe_dxf}[kind]
        item["detail"], item["frames"] = describer(path, units)
        item["targets"] = laser_targets_for(kind, convert.targets_for(path))
    except Exception as exc:  # reader errors already carry a plain sentence
        item["error"] = _plain_error(exc, path)
        item["targets"] = []
    return item


def _plain_error(exc: BaseException, path: Path | None = None) -> str:
    from ..importers import VectorReadError

    if isinstance(exc, (convert.ConvertError, raster_io.ImageReadError, raster_io.ImageWriteError,
                        VectorReadError, SettingsError)):
        return str(exc).strip() or "This file could not be converted."
    if isinstance(exc, MemoryError):
        return "This file is too large to work on. Try a smaller picture or a lower resolution."
    if isinstance(exc, OSError):
        return f"The file could not be read or written: {exc.strerror or exc}."
    log.exception("Unexpected error for %s", path)
    return "Something unexpected went wrong with this file. Try again, or choose another type."


# --------------------------------------------------------------------------
# conversion options
# --------------------------------------------------------------------------
def _num(value, name: str, kind=float, minimum: float | None = None, none_ok: bool = False):
    if value is None or value == "":
        if none_ok:
            return None
        raise ApiError(f"Enter a number for {name}.")
    if isinstance(value, bool):
        raise ApiError(f"Enter a number for {name}.")
    try:
        number = kind(value)
    except (TypeError, ValueError):
        raise ApiError(f"Enter a number for {name}.") from None
    if number != number or number in (float("inf"), float("-inf")):
        raise ApiError(f"Enter a number for {name}.")
    if minimum is not None and not number >= minimum:
        raise ApiError(f"{name[0].upper()}{name[1:]} must be at least {minimum:g}.")
    return number


def parse_options(data, default_overwrite: str = "rename") -> convert.ConvertOptions:
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ApiError("The conversion options must be an object.")
    opts = convert.ConvertOptions()
    opts.overwrite = default_overwrite
    if "quality" in data:
        opts.quality = _num(data["quality"], "quality", int, 1)
        if opts.quality > 100:
            raise ApiError("Quality must be between 1 and 100.")
    if "lossless" in data:
        opts.lossless = bool(data["lossless"])
    if "dpi" in data:
        opts.dpi = _num(data["dpi"], "the resolution", float, 1)
    if "scale" in data:
        value = _num(data["scale"], "the scale", float, none_ok=True)
        if value is not None and not value > 0:
            raise ApiError("The scale must be more than zero.")
        opts.scale = value
    for name, label in (("max_width_px", "the maximum width"), ("max_height_px", "the maximum height")):
        if name in data:
            value = _num(data[name], label, int, none_ok=True)
            if value is not None and value < 1:
                raise ApiError(f"{label[0].upper()}{label[1:]} must be at least 1 pixel.")
            setattr(opts, name, value)
    if "grey" in data:
        opts.grey = bool(data["grey"])
    if "frames" in data:
        opts.frames = data["frames"]
    if "overwrite" in data and data["overwrite"] is not None:
        opts.overwrite = data["overwrite"]
    if "dxf_unit" in data:
        opts.dxf_unit = data["dxf_unit"]
    try:
        convert._check_options(opts)
    except convert.ConvertError as exc:
        raise ApiError(str(exc)) from None
    return opts


def parse_engrave(data, mode: str | None = None) -> EngraveSettings:
    if data is None:
        settings = EngraveSettings()
    else:
        try:
            settings = EngraveSettings.from_dict(data)
        except SettingsError as exc:
            raise ApiError(str(exc)) from None
    if mode is not None:
        settings.mode = mode
    try:
        settings.validate()
    except SettingsError as exc:
        raise ApiError(str(exc)) from None
    return settings


# --------------------------------------------------------------------------
# batches
# --------------------------------------------------------------------------
class Batch:
    def __init__(self, jobs: list[dict], out_dir: str | None):
        self.id = uuid.uuid4().hex
        self.jobs = jobs
        self.out_dir = out_dir
        self.cancelled = threading.Event()
        self.finished = False
        self.lock = threading.Lock()
        self.items = [
            {"path": j["path"], "target": j["target"], "status": "queued",
             "outputs": [], "warnings": [], "error": None}
            for j in jobs
        ]

    def snapshot(self) -> dict:
        with self.lock:
            items = copy.deepcopy(self.items)
            done = sum(1 for i in items if i["status"] in ("done", "error", "skipped"))
            return {"total": len(items), "done": done, "finished": self.finished,
                    "cancelled": self.cancelled.is_set(), "items": items}

    def update(self, index: int, **changes) -> None:
        with self.lock:
            self.items[index].update(changes)


#: "graphics card" or "processor" once the neural edge finder has run, else
#: None. /api/state reports this instead of loading the network to find out.
_neural_device: str | None = None


def _note_engine(doc) -> str | None:
    """After a line drawing: remember what the neural finder ran on, and return
    the sentence the engine recorded when it had to fall back (or None)."""
    global _neural_device
    meta = getattr(doc, "meta", None) or {}
    if meta.get("engine") == "neural":
        from .. import neural

        try:
            _neural_device = neural.device()
        except Exception:  # the drawing exists; the label is a courtesy
            pass
    return meta.get("engine_note") or None


def neural_info() -> dict:
    """The neural edge finder's status for /api/state. Cheap: it never loads
    the network, which can take seconds and holds a lock while it runs."""
    from .. import neural

    try:
        ok = bool(neural.available())
        reason = None if ok else neural.unavailable_reason()
    except Exception:
        ok, reason = False, "The neural edge finder could not be checked."
    return {"available": ok, "device": _neural_device if ok else None, "reason": reason}


def subject_info() -> dict:
    """The subject finder's status for /api/state. Cheap: it never loads the
    network."""
    from .. import subject

    try:
        ok = bool(subject.available())
        reason = None if ok else subject.unavailable_reason()
    except Exception:
        ok, reason = False, "The subject finder could not be checked."
    return {"available": ok, "reason": reason}


def _doc_notes(doc) -> list[str]:
    """The sentences the engine recorded about how it drew a document (for
    example that the whole picture was traced because no subject was found)."""
    meta = getattr(doc, "meta", None) or {}
    notes: list[str] = []
    for key in ("subject_note", "engine_note"):
        text = meta.get(key)
        if isinstance(text, str) and text.strip() and text not in notes:
            notes.append(text)
    return notes


def _run_laser_job(job: dict, folder: Path, item_warnings: list[str]) -> list[str]:
    from ..pipeline import engrave, export_document

    src = Path(job["path"])
    kind = convert.input_kind(src)
    if kind not in ("image", "pdf"):
        raise convert.ConvertError("Only pictures and PDF pages can be engraved.")
    mode = job["target"].split(":", 1)[1]
    opts: convert.ConvertOptions = job["options"]
    base = parse_engrave(job.get("engrave"), mode)
    base.export.overwrite = opts.overwrite
    count = raster_io.frame_count(src)
    frame = job["frame"]
    if opts.frames == "all" and frame == 0 and count > 1:
        wanted = list(range(count))
    else:
        wanted = [frame]
    written: list[str] = []
    for i in wanted:
        loaded = raster_io.load_image(src, frame=i, render_dpi=opts.dpi)
        settings = copy.deepcopy(base)
        if kind == "pdf" and settings.prep.width_mm is None and settings.prep.height_mm is None:
            settings.prep.width_mm = loaded.image.width * 25.4 / opts.dpi
        stem = f"{src.stem}-{i + 1:03d}" if len(wanted) > 1 else src.stem
        if mode == "sketch":
            sk = sketch.make_sketch(loaded.image, settings)
            for note in _doc_notes(sk):
                if note not in item_warnings:
                    item_warnings.append(note)
            written.extend(str(p) for p in sketch.write_sketch(sk, folder, stem, settings.export))
            continue
        doc = engrave(loaded.image, settings, title=src.stem)
        _note_engine(doc)
        for note in _doc_notes(doc):
            if note not in item_warnings:
                item_warnings.append(note)
        paths = export_document(doc, folder, stem, settings.export, source_name=src.name)
        written.extend(str(p) for p in paths)
    return written


def run_batch(batch: Batch) -> None:
    try:
        for index, job in enumerate(batch.jobs):
            if batch.cancelled.is_set():
                for rest in range(index, len(batch.jobs)):
                    batch.update(rest, status="skipped",
                                 warnings=["Stopped before this file was converted."])
                break
            batch.update(index, status="working")
            src = Path(job["path"])
            folder = Path(batch.out_dir) if batch.out_dir else src.parent
            try:
                if job["target"].startswith("laser:"):
                    warnings: list[str] = []
                    outputs = _run_laser_job(job, folder, warnings)
                    status = "done" if outputs else "skipped"
                    batch.update(index, status=status, outputs=outputs, warnings=warnings)
                else:
                    opts = job["options"]
                    if job.get("engrave") is not None:
                        opts.engrave = parse_engrave(job["engrave"])
                    result = convert.convert_file(src, job["target"], folder, opts)
                    batch.update(
                        index, status="skipped" if result.skipped else "done",
                        outputs=[str(p) for p in result.outputs], warnings=list(result.warnings),
                    )
            except Exception as exc:
                batch.update(index, status="error", error=_plain_error(exc, src))
    finally:
        with batch.lock:
            batch.finished = True


# --------------------------------------------------------------------------
# preview
# --------------------------------------------------------------------------
class PreviewCache:
    """Decoded pictures, so a slider change does not read the file again."""

    def __init__(self, size: int = PREVIEW_CACHE_SIZE):
        self.size = size
        self._items: dict[tuple, object] = {}
        self._lock = threading.Lock()

    def get(self, path: Path, frame: int):
        try:
            st = path.stat()
        except OSError:
            raise ApiError("This file was not found. It may have been moved or deleted.") from None
        key = (os.path.normcase(str(path)), frame, st.st_mtime_ns, st.st_size)
        with self._lock:
            if key in self._items:
                image = self._items.pop(key)
                self._items[key] = image
                return image
        try:
            loaded = raster_io.load_image(path, frame=frame, render_dpi=PREVIEW_DPI)
        except (raster_io.ImageReadError, ValueError) as exc:
            raise ApiError(str(exc)) from None
        image = loaded.image
        longest = max(image.size)
        if longest > PREVIEW_SOURCE_PX:
            from PIL import Image

            k = PREVIEW_SOURCE_PX / longest
            image = image.resize(
                (max(1, round(image.width * k)), max(1, round(image.height * k))),
                Image.Resampling.LANCZOS,
            )
        with self._lock:
            self._items[key] = image
            while len(self._items) > self.size:
                self._items.pop(next(iter(self._items)))
        return image


def _png_data_url(image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=3)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def make_preview(cache: PreviewCache, data: dict) -> dict:
    from ..pipeline import _percent_dark, engrave
    from ..prep import page_size_mm, prepare
    from ..rasterize import render_colors, render_tone, to_image

    started = time.perf_counter()
    path = data.get("path")
    if not isinstance(path, str) or not path:
        raise ApiError("Choose a picture first.")
    view = data.get("view", "result")
    if view not in ("result", "colors", "original"):
        raise ApiError("The view must be result, colors or original.")
    frame = _num(data.get("frame", 0), "the page number", int, 0)
    max_px = _num(data.get("max_px", 900), "the preview size", int, 64)
    max_px = min(max_px, 4000)
    settings = parse_engrave(data.get("settings"))
    image = cache.get(Path(path), frame)

    # Faster than the real thing: straight edges, and just enough pixels for
    # the picture on screen. A zoomed-in preview (anything over the usual 900)
    # keeps the curves, so what is looked at closely is what the file holds.
    if max_px <= 900:
        for name in ("tone", "outline", "lines", "regions"):
            setattr(getattr(settings, name), "curves", False)
    wmm, hmm = page_size_mm(image.width, image.height, settings.prep)
    wanted = max_px / max(wmm, hmm)
    ppm = max(1.0, min(getattr(settings, settings.mode).resolution, wanted))
    getattr(settings, settings.mode).resolution = ppm
    # The drawing is traced at ppm (never finer than the style works at), but a
    # drawing is shapes, so it can be shown at whatever size was asked for.
    show_ppm = max(ppm, wanted)
    # A line drawing's strokes are 0.1 mm wide, under a pixel at preview size,
    # so draw them about two pixels wide to read as lines. Clean lines are
    # drawn the same way.
    # The lines around grey regions are drawn the same way, about 1.5 pixels wide.
    stroke_mm = max(0.1, 2.0 / show_ppm) if settings.mode in ("lines", "clean") else 0.1
    if settings.mode in ("tone", "hatch", "regions") and getattr(settings, settings.mode).outline:
        stroke_mm = max(0.1, 1.5 / show_ppm)

    layers: list[dict] = []
    notes: list[str] = []
    engine = engine_note = device = None
    is_logo = False
    try:
        if view == "original":
            prepared = prepare(image, settings.prep, show_ppm)
            picture = to_image(prepared.grey, "L")
            width_mm, height_mm = prepared.width_mm, prepared.height_mm
        elif settings.mode == "sketch":
            sk = sketch.make_sketch(image, settings)
            width_mm, height_mm = sk.width_mm, sk.height_mm
            picture = sk.image
            notes = _doc_notes(sk)
            engine = sk.meta.get("engine")
            engine_note = sk.meta.get("engine_note")
            if engine == "neural":
                device = _neural_device
        else:
            doc = engrave(image, settings, title="")
            width_mm, height_mm = doc.width_mm, doc.height_mm
            engine_note = _note_engine(doc)
            is_logo = doc.meta.get("subject") == "logo"
            notes = _doc_notes(doc)
            engine = doc.meta.get("engine")
            if engine == "neural":
                device = _neural_device
            for layer in doc.non_empty_layers():
                tone = layer.meta.get("tone", layer.meta.get("band_tone"))
                layers.append({
                    "name": layer.name,
                    "color": "#{:02x}{:02x}{:02x}".format(*layer.color),
                    "mode": layer.mode,
                    "dark": _percent_dark(float(tone)) if tone is not None else None,
                    "nodes": int(layer.node_count),
                })
            pixels = max(1.0, width_mm * show_ppm) * max(1.0, height_mm * show_ppm)
            sample = 2 if pixels < 700_000 else 1
            if view == "colors":
                picture = to_image(render_colors(doc, show_ppm, supersample=sample, stroke_mm=stroke_mm), "RGB")
            else:
                picture = to_image(render_tone(doc, show_ppm, supersample=sample, stroke_mm=stroke_mm), "L")
    except SettingsError as exc:
        raise ApiError(str(exc)) from None
    except MemoryError:
        raise ApiError("This picture is too large to preview. Try a smaller size.") from None
    return {
        "image": _png_data_url(picture),
        "width_mm": width_mm,
        "height_mm": height_mm,
        "layers": layers,
        "engine": engine,
        "logo": is_logo,
        "engine_note": engine_note,
        "notes": notes,
        "device": device,
        "seconds": round(time.perf_counter() - started, 3),
    }


# --------------------------------------------------------------------------
# the application object
# --------------------------------------------------------------------------
class AppServer:
    """The server and everything it knows. Create, ``start()``, ``stop()``."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0, home: str | os.PathLike | None = None):
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError("The server only listens on this computer (127.0.0.1).")
        self.token = secrets.token_urlsafe(24)
        self.prefs = Prefs(Path(home) if home else default_home())
        self.cache = PreviewCache()
        self.batches: dict[str, Batch] = {}
        self._batches_lock = threading.Lock()
        self.pick_files: Callable[[], list[str]] | None = None
        self.pick_folder: Callable[[], list[str]] | None = None
        #: Opens a folder in the file manager; tests replace it.
        self.open_folder: Callable[[str], None] = _open_folder
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
        self.httpd.daemon_threads = True
        self.httpd.app = self  # type: ignore[attr-defined]
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/"
        self.allowed_hosts = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        self._thread: threading.Thread | None = None

    # -- life cycle --
    def start(self) -> "AppServer":
        self._thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.2},
                                        name="uc-server", daemon=True)
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        self.httpd.serve_forever(poll_interval=0.2)

    def stop(self) -> None:
        with self._batches_lock:
            for batch in self.batches.values():
                batch.cancelled.set()
        self.httpd.shutdown()
        self.httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def set_native(self, pick_files: Callable[[], list[str]], pick_folder: Callable[[], list[str]]) -> None:
        self.pick_files = pick_files
        self.pick_folder = pick_folder

    @property
    def native(self) -> bool:
        return self.pick_files is not None and self.pick_folder is not None

    # -- API --
    def api_state(self) -> dict:
        return {
            "app": APP_NAME, "version": __version__, "native": self.native,
            "prefs": self.prefs.load(),
            "engrave_defaults": EngraveSettings().to_dict(),
            "laser_modes": list(LASER_MODES),
            "default_laser_mode": DEFAULT_LASER_MODE,
            "targets": list(convert.TARGETS),
            "neural": neural_info(),
            "subject": subject_info(),
        }

    def api_describe(self, body: dict) -> dict:
        paths = body.get("paths")
        if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
            raise ApiError("Give a list of file or folder paths.")
        units = self.prefs.load()["units"]
        found = convert.find_inputs([p for p in paths if p.strip()], recursive=bool(body.get("recursive")))
        return {"files": [describe_file(Path(p), units) for p in found]}

    def api_convert(self, body: dict) -> dict:
        jobs_in = body.get("jobs")
        if not isinstance(jobs_in, list) or not jobs_in:
            raise ApiError("There is nothing to convert. Add some files first.")
        out_dir = body.get("out_dir")
        if out_dir is not None and (not isinstance(out_dir, str) or not out_dir.strip()):
            raise ApiError("The output folder must be a path.")
        default_overwrite = self.prefs.load()["overwrite"]
        jobs: list[dict] = []
        for raw in jobs_in:
            if not isinstance(raw, dict):
                raise ApiError("Each job must be an object.")
            path, target = raw.get("path"), raw.get("target")
            if not isinstance(path, str) or not path:
                raise ApiError("Each job needs a file path.")
            if not isinstance(target, str):
                raise ApiError(f"Choose what to convert '{Path(path).name}' to.")
            target = target.lower()
            if target.startswith("laser:"):
                if target not in LASER_TARGETS:
                    raise ApiError(f"'{target}' is not a known engraving style.")
            else:
                target = convert._TARGET_ALIASES.get(target, target)
                if target not in convert.TARGETS:
                    raise ApiError(f"'{target}' is not a known output type.")
            options = parse_options(raw.get("options"), default_overwrite)
            engrave_data = raw.get("engrave")
            if engrave_data is not None:
                parse_engrave(engrave_data, target.split(":", 1)[1] if target.startswith("laser:") else None)
            frame = _num(raw.get("frame", 0), "the page number", int, 0)
            jobs.append({"path": path, "target": target, "frame": frame,
                         "options": options, "engrave": engrave_data})
        batch = Batch(jobs, out_dir)
        with self._batches_lock:
            self.batches[batch.id] = batch
        threading.Thread(target=run_batch, args=(batch,), name="uc-batch", daemon=True).start()
        return {"batch": batch.id}

    def _batch(self, batch_id) -> Batch:
        with self._batches_lock:
            batch = self.batches.get(batch_id) if isinstance(batch_id, str) else None
        if batch is None:
            raise ApiError("That conversion was not found.", 404)
        return batch

    def api_progress(self, batch_id: str) -> dict:
        return self._batch(batch_id).snapshot()

    def api_cancel(self, body: dict) -> dict:
        batch = self._batch(body.get("batch"))
        batch.cancelled.set()
        return {"ok": True}

    def api_preview(self, body: dict) -> dict:
        return make_preview(self.cache, body)

    def api_pick(self, body: dict) -> dict:
        kind = body.get("kind")
        if kind not in ("files", "folder"):
            raise ApiError("Pick either files or a folder.")
        picker = self.pick_files if kind == "files" else self.pick_folder
        if picker is None:
            return {"paths": [], "unavailable": True}
        return {"paths": [str(p) for p in (picker() or [])]}

    def api_open(self, body: dict) -> dict:
        path = body.get("path")
        if not isinstance(path, str) or not path or not Path(path).is_dir():
            raise ApiError("That folder does not exist.")
        try:
            self.open_folder(path)
        except OSError as exc:
            raise ApiError(f"The folder could not be opened: {exc.strerror or exc}.", 500) from None
        return {"ok": True}

    def api_prefs(self, body: dict | None) -> dict:
        if body is None:
            return self.prefs.load()
        return self.prefs.update(body)

    def index_html(self) -> bytes:
        text = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        return text.replace("{{TOKEN}}", self.token).encode("utf-8")


def _open_folder(path: str) -> None:
    if not hasattr(os, "startfile"):
        raise OSError("Opening folders is only available on Windows.")
    os.startfile(path)  # type: ignore[attr-defined]


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------
class _Handler(BaseHTTPRequestHandler):
    server_version = "UniversalConvert"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quiet unless asked
        log.debug("%s - %s", self.address_string(), fmt % args)

    @property
    def app(self) -> AppServer:
        return self.server.app  # type: ignore[attr-defined]

    # -- plumbing --
    def _send(self, status: int, body: bytes, content_type: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if self.close_connection:
            self.send_header("Connection", "close")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, payload: dict, status: int = 200) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

    def _error(self, message: str, status: int) -> None:
        self._json({"error": message}, status)

    def _host_ok(self) -> bool:
        return (self.headers.get("Host") or "").lower() in self.app.allowed_hosts

    def _slurp_body(self) -> None:
        """Read the request body first, so that an early refusal never leaves
        unread bytes on the connection (which would reset it)."""
        self._body = b""
        length = self.headers.get("Content-Length")
        if length is None:
            return
        try:
            n = int(length)
        except ValueError:
            self.close_connection = True
            raise ApiError("The request was not understood.") from None
        if n < 0 or n > MAX_BODY_BYTES:
            self.close_connection = True
            raise ApiError("The request is too large.", 413)
        self._body = self.rfile.read(n) if n else b""

    def _read_json(self) -> dict:
        raw = getattr(self, "_body", b"")
        if not raw.strip():
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise ApiError("The request was not understood.") from None
        if not isinstance(data, dict):
            raise ApiError("The request was not understood.")
        return data

    # -- verbs --
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def _dispatch(self, method: str) -> None:
        try:
            if method == "POST":
                self._slurp_body()
            if not self._host_ok():
                return self._error("This address is not allowed.", 403)
            split = urlsplit(self.path)
            route = split.path
            if route.startswith("/api/"):
                return self._api(method, route, split.query)
            if method not in ("GET", "HEAD"):
                return self._error("That is not allowed here.", 405)
            return self._static(route)
        except ApiError as exc:
            self._error(exc.message, exc.status)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            log.exception("Unexpected server error")
            try:
                self._error("Something unexpected went wrong. Please try again.", 500)
            except Exception:
                pass

    def _api(self, method: str, route: str, query: str) -> None:
        supplied = self.headers.get("X-UC-Token") or ""
        if not secrets.compare_digest(supplied.encode("utf-8"), self.app.token.encode("utf-8")):
            return self._error("This request was not allowed.", 403)
        app = self.app
        post = {
            "/api/describe": app.api_describe, "/api/convert": app.api_convert,
            "/api/cancel": app.api_cancel, "/api/engrave/preview": app.api_preview,
            "/api/pick": app.api_pick, "/api/open": app.api_open,
        }
        if route == "/api/state" and method == "GET":
            return self._json(app.api_state())
        if route == "/api/progress" and method == "GET":
            batch_id = (parse_qs(query).get("batch") or [""])[0]
            return self._json(app.api_progress(batch_id))
        if route == "/api/prefs":
            return self._json(app.api_prefs(self._read_json() if method == "POST" else None))
        if route in post:
            if method != "POST":
                return self._error("That needs a POST request.", 405)
            return self._json(post[route](self._read_json() or {}))
        return self._error("That was not found.", 404)

    def _static(self, route: str) -> None:
        if route in ("", "/"):
            return self._send(200, self.app.index_html(), "text/html; charset=utf-8")
        name = unquote(route).lstrip("/")
        if not name or "\x00" in name or ":" in name:
            return self._error("That was not found.", 404)
        try:
            target = (STATIC_DIR / name.replace("\\", "/")).resolve()
            target.relative_to(STATIC_DIR)
        except (ValueError, OSError):
            return self._error("That was not found.", 404)
        if target.name == "index.html":
            return self._send(200, self.app.index_html(), "text/html; charset=utf-8")
        if not target.is_file():
            return self._error("That was not found.", 404)
        ctype = {".js": "text/javascript", ".css": "text/css", ".html": "text/html",
                 ".svg": "image/svg+xml"}.get(target.suffix.lower()) \
            or mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype == "image/svg+xml":
            ctype += "; charset=utf-8"
        self._send(200, target.read_bytes(), ctype)


# --------------------------------------------------------------------------
# development entry point
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve the UniversalConvert interface in a browser.")
    parser.add_argument("--port", type=int, default=0, help="port to listen on (default: any free port)")
    parser.add_argument("--home", default=None, help="folder for saved preferences")
    args = parser.parse_args(argv)
    app = AppServer(port=args.port, home=args.home)
    print(f"UniversalConvert interface: {app.url}", flush=True)
    try:
        app.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
