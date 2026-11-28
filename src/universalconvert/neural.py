"""Neural edge finder: where the lines of a photograph belong.

A pretrained edge-detection network (DexiNed, MIT licence) looks at the
picture and says, for every pixel, how much it belongs to an outline. Unlike
a gradient filter it draws the edges of objects and mostly ignores texture,
so the strokes made from it read as a drawing instead of a scribble.

The model is a plain ONNX file. The preferred one is ``dexined_half.onnx``:
the network marked to accept a picture of any height and width, with
half-precision (float16) weights and maths and float32 in and out. It is half
the size of the full-precision file and about 1.65 times faster on a graphics
chip, and its answers are within 0.005 of full precision. An older models
folder that only holds ``dexined_float.onnx`` (full precision, fixed 480x640
input) still works; it is simply read in windows. Each folder is searched in
turn: first the one named by the environment variable
``UNIVERSALCONVERT_MODELS``, then the ``models`` folder next to this file, and
in each the files of :data:`MODEL_FILES` in order of preference. Everything
here degrades quietly: without a model file or without onnxruntime,
:func:`available` is False and callers use the classic tracer.

Importing this module does not import onnxruntime.

How a picture is read. When the loaded model accepts any size, a picture of at
most 1,100,000 pixels (counted after padding) is read whole, in one pass: it is
padded at the bottom and right up to the next number of the series 128, 224,
320, 416, ... (32 + 96 k, each a multiple of 16) by reflecting its own edge
(repeating the edge pixels when it is too small to reflect), run once, and the
answer is cut back to the picture. Snapping to a short series means pictures of
similar size share one size, which matters on a graphics chip (below). That is
about 2.4 times less work than windows for an 800x600 picture and looks the
same. A larger picture, and any picture with a
fixed-size model, is never squashed (that would lose all fine detail); it is
cut into overlapping 480x640 windows at its own size and the answers are
blended with a ramp so no seam shows. ``"best"`` additionally looks at the
picture at 0.6x, 1x, 1.6x and 2.4x and mirrored at each, and averages the
eight answers: the magnified looks are what recover small features such as
eyes, the reduced look what recovers large smooth outlines. Every one of those
looks is read as just described. On a graphics card (DirectML) an any-size
session is only fast for the first size it runs, so each size gets its own
session pinned to that size (the last four are kept); the processor uses the
one any-size session. The environment variable ``UNIVERSALCONVERT_DML_DEVICE``,
when it holds a whole number, picks the DirectML device (provider option
``device_id``) the graphics-chip sessions are made on; anything else is ignored.

Quality ``"auto"`` is decided by measured speed, not by the kind of device. The
first time it is asked for after a session is created, one pass over a
320x416 made-up picture is timed (after one untimed pass of the same size) and
the megapixels per second are remembered for that session
(:func:`speed_megapixels_per_second`). ``"auto"`` means ``"best"`` when that is
at least 8 megapixels per second and ``"fast"`` otherwise, so a fast graphics
chip gets the full treatment and a slow chip or a processor stays quick.
Explicit ``"fast"`` and ``"best"`` never time anything.

If a graphics-chip run gives anything that is not a finite number, or fails in
any other way, the processor is used from then on and the run is repeated there.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image

#: Model files in order of preference: the any-size half-precision network, then
#: the older full-precision fixed-size one.
MODEL_FILES = ("dexined_half.onnx", "dexined_float.onnx")
#: The preferred model file name.
MODEL_FILE = MODEL_FILES[0]
#: Environment variable naming a folder that holds the model file.
MODELS_ENV = "UNIVERSALCONVERT_MODELS"

# Channel means the network was trained with, in the BGR order it expects.
_MEAN_BGR = np.array([103.5, 116.2, 123.6], dtype=np.float32)
# Neighbouring windows overlap by this many pixels, blended by a ramp.
_OVERLAP = 128
# Zoom levels of the "best" quality; each is also run mirrored.
_BEST_SCALES = (0.6, 1.0, 1.6, 2.4)
# Results kept for re-use: the window re-traces one picture as sliders move.
_CACHE_SIZE = 4
# Window size when the model is fixed-size or the picture is large.
_DEFAULT_TILE = (480, 640)
# An any-size model reads a picture of at most this many pixels in one pass.
_WHOLE_PICTURE_PIXELS = 1_100_000
# Height and width the any-size model is given are taken from the series
# _SNAP_BASE + _SNAP_STEP * k (128, 224, 320, ...), so that pictures of similar
# size share one graphics-chip session. Every number in it is a multiple of 16.
_SNAP_BASE = 32
_SNAP_STEP = 96
_SNAP_MIN = 128
#: Environment variable holding the number of the DirectML device to use.
DML_DEVICE_ENV = "UNIVERSALCONVERT_DML_DEVICE"
# How many picture-size sessions the graphics card keeps at once.
_SIZED_KEEP = 4
# "auto" means "best" at or above this speed, in megapixels per second.
_BEST_MIN_SPEED = 8.0
# The made-up picture timed for "auto" (height, width).
_PROBE_SIZE = (320, 416)

_GPU = "graphics card"
_CPU = "processor"

# One lock covers creating the session and every run of it, so two threads
# can never use it at once.
_lock = threading.RLock()
_session = None  # onnxruntime.InferenceSession
_input_name = ""
_tile_hw = _DEFAULT_TILE
_any_size = False  # the loaded model accepts any height and width
_model_id: tuple = ()  # (file name, size, modified time) of the loaded model
_dim_names = ("height", "width")  # names of the any-size model's two free sizes
# Graphics card only: one session per picture size (see _sized_session).
_sized: "OrderedDict[tuple, object]" = OrderedDict()
_speed: float | None = None  # megapixels per second, once timed for this session
_on_gpu = False
_gpu_failed = False  # creating or running on the graphics card failed once
_force_cpu = False  # tests and callers can insist on the processor
_import_failed = ""  # why onnxruntime could not be imported, if it could not

_cache_lock = threading.Lock()
_cache: "OrderedDict[tuple, np.ndarray]" = OrderedDict()


# ------------------------------------------------------------------ discovery


def model_path() -> Path | None:
    """The model file, or None if it is not installed. The folder named by
    the environment variable is searched first, then ``models`` next to this
    module."""
    folders = []
    env = os.environ.get(MODELS_ENV)
    if env:
        folders.append(Path(env))
    folders.append(Path(__file__).resolve().parent / "models")
    for folder in folders:
        for name in MODEL_FILES:
            candidate = folder / name
            if candidate.is_file():
                return candidate
    return None


def _identify(path: Path | None) -> tuple:
    """Enough to tell one model file from another: name, size, modified time."""
    if path is None:
        return ()
    try:
        st = path.stat()
    except OSError:
        return (path.name,)
    return (path.name, st.st_size, st.st_mtime_ns)


def _runtime_present() -> bool:
    if _import_failed:
        return False
    try:
        return importlib.util.find_spec("onnxruntime") is not None
    except (ImportError, ValueError):
        return False


def available() -> bool:
    """True when the model file exists and onnxruntime can be imported."""
    return model_path() is not None and _runtime_present()


def unavailable_reason() -> str | None:
    """A plain sentence saying why the neural edge finder cannot be used, or
    None when it can."""
    if not _runtime_present():
        detail = f" ({_import_failed})" if _import_failed else ""
        return (
            "The neural edge finder needs the onnxruntime package, which is not "
            f"installed{detail}."
        )
    if model_path() is None:
        return (
            f"The neural edge finder's model file ({MODEL_FILE}) was not found. "
            f"Put it in a folder named by the {MODELS_ENV} environment variable "
            "or in the program's models folder."
        )
    return None


# -------------------------------------------------------------------- session


def _dml_device_id() -> int | None:
    """The DirectML device number named by the environment variable, or None
    when it is unset or is not a whole number (then it is ignored)."""
    text = os.environ.get(DML_DEVICE_ENV, "").strip()
    if text.isascii() and text.isdigit():
        return int(text)
    return None


def _snap(n: int) -> int:
    """The smallest number of the series 128, 224, 320, ... (32 + 96 k) that is
    at least ``n``."""
    if n <= _SNAP_MIN:
        return _SNAP_MIN
    return _SNAP_BASE + _SNAP_STEP * -(-(n - _SNAP_BASE) // _SNAP_STEP)


def _create_session(path: Path, use_gpu: bool, fixed: tuple | None = None):
    """(session, on_gpu). Any failure on the graphics card falls back to the
    processor. ``fixed`` is (height, width, height name, width name): the
    any-size model's two free sizes are pinned to those numbers, which makes
    it a fixed-size network for this session."""
    global _gpu_failed, _import_failed
    try:
        import onnxruntime as ort
    except Exception as exc:  # noqa: BLE001 - any import trouble means "no runtime"
        _import_failed = f"{type(exc).__name__}: {exc}"
        raise RuntimeError(unavailable_reason()) from exc
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    if fixed is not None:
        opts.add_free_dimension_override_by_name(fixed[2], int(fixed[0]))
        opts.add_free_dimension_override_by_name(fixed[3], int(fixed[1]))
    if use_gpu and "DmlExecutionProvider" in ort.get_available_providers():
        try:
            device_id = _dml_device_id()
            dml = "DmlExecutionProvider" if device_id is None else ("DmlExecutionProvider", {"device_id": device_id})
            session = ort.InferenceSession(str(path), opts, providers=[dml, "CPUExecutionProvider"])
            if session.get_providers()[0] == "DmlExecutionProvider":
                return session, True
            return session, False
        except Exception:  # noqa: BLE001
            _gpu_failed = True
    try:
        return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"]), False
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"The neural edge finder's model could not be loaded: {exc}") from exc


def _ensure_session():
    """The shared session, created on first use. Caller holds ``_lock``."""
    global _session, _input_name, _tile_hw, _on_gpu, _any_size, _model_id, _dim_names
    if _session is not None:
        return _session
    path = model_path()
    if path is None:
        raise RuntimeError(unavailable_reason() or "The neural edge finder is not available.")
    session, on_gpu = _create_session(path, use_gpu=not (_gpu_failed or _force_cpu))
    inp = session.get_inputs()[0]
    shape = inp.shape
    th = int(shape[2]) if isinstance(shape[2], int) else _DEFAULT_TILE[0]
    tw = int(shape[3]) if isinstance(shape[3], int) else _DEFAULT_TILE[1]
    _any_size = not (isinstance(shape[2], int) and isinstance(shape[3], int))
    _model_id = _identify(path)
    _dim_names = (str(shape[2]), str(shape[3]))
    _sized.clear()
    _session, _input_name, _tile_hw, _on_gpu = session, inp.name, (th, tw), on_gpu
    return session


def _sized_session(h: int, w: int):
    """A session of the any-size model pinned to one height and width, kept for
    re-use (the last :data:`_SIZED_KEEP` sizes). On the graphics card (DirectML)
    an any-size session is only fast for the first size it ever runs and several
    times slower for every other size, so each size gets its own session. Caller
    holds ``_lock`` and has called :func:`_ensure_session`."""
    key = (int(h), int(w))
    session = _sized.get(key)
    if session is not None:
        _sized.move_to_end(key)
        return session
    path = model_path()
    if path is None:
        raise RuntimeError(unavailable_reason() or "The neural edge finder is not available.")
    session, on_gpu = _create_session(path, use_gpu=True, fixed=(h, w, _dim_names[0], _dim_names[1]))
    if not on_gpu:
        raise RuntimeError("the graphics card could not make a session for this picture size")
    _sized[key] = session
    while len(_sized) > _SIZED_KEEP:
        _sized.popitem(last=False)
    return session


def _session_for(h: int, w: int):
    """The session to run a picture of this size on. Caller holds ``_lock``."""
    session = _ensure_session()
    if _on_gpu and _any_size:
        return _sized_session(h, w)
    return session


def device() -> str:
    """"graphics card" or "processor": what the loaded session really runs
    on. Loads the session if it is not loaded yet. "processor" when the
    neural edge finder is unavailable."""
    with _lock:
        try:
            _ensure_session()
        except RuntimeError:
            return _CPU
        return _GPU if _on_gpu else _CPU


def _reset(force_cpu: bool = False) -> None:
    """Drop the session and the cached results (a new session may answer
    slightly differently). ``force_cpu`` keeps it off the graphics card."""
    global _session, _force_cpu, _gpu_failed, _speed
    with _lock:
        _session = None
        _sized.clear()
        _speed = None
        _force_cpu = bool(force_cpu)
        if not force_cpu:
            _gpu_failed = False
    with _cache_lock:
        _cache.clear()


def _clear_cache() -> None:
    with _cache_lock:
        _cache.clear()


class _NotFinite(Exception):
    """The graphics card answered with something that is not a finite number."""


def _run_session(session, x: np.ndarray) -> list:
    """Run once. On the graphics card an answer that is not finite counts as a
    failure (raises :class:`_NotFinite`). Caller holds ``_lock``."""
    outs = session.run(None, {_input_name: x})
    if _on_gpu and not all(bool(np.isfinite(o).all()) for o in outs):
        raise _NotFinite("the graphics card gave an answer that is not a number")
    return outs


def _run_tile(tile: np.ndarray) -> np.ndarray:
    """One run of the network, uint8 (h, w, 3) RGB -> mean of its seven
    sigmoid maps, float32 (h, w). ``h`` and ``w`` are the model's fixed size,
    or multiples of 16 for an any-size model."""
    bgr = tile[..., ::-1].astype(np.float32) - _MEAN_BGR
    x = np.ascontiguousarray(bgr.transpose(2, 0, 1)[None])
    with _lock:
        try:
            outs = _run_session(_session_for(x.shape[2], x.shape[3]), x)
        except Exception as exc:  # noqa: BLE001
            if not _on_gpu:
                raise RuntimeError(f"The neural edge finder failed: {exc}") from exc
            # The graphics card could not run it: remember, and use the processor.
            _mark_gpu_failed()
            try:
                outs = _run_session(_session_for(x.shape[2], x.shape[3]), x)
            except Exception as exc2:  # noqa: BLE001
                raise RuntimeError(f"The neural edge finder failed: {exc2}") from exc2
    total = np.zeros(outs[0].shape[-2:], dtype=np.float32)
    for o in outs:
        logits = np.asarray(o, dtype=np.float32)[0, 0]
        total += 1.0 / (1.0 + np.exp(-logits))
    return total / len(outs)


def _mark_gpu_failed() -> None:
    global _session, _gpu_failed, _speed
    with _lock:
        _gpu_failed = True
        _session = None
        _sized.clear()
        _speed = None  # whatever was timed was timed on the card


# ---------------------------------------------------------------- tiled passes


def _starts(n: int, size: int, overlap: int = _OVERLAP) -> list[int]:
    """Window start positions along an axis of length ``n``."""
    if n <= size:
        return [0]
    return sorted(set(range(0, n - size, size - overlap)) | {n - size})


def _ramp(size: int, overlap: int = _OVERLAP) -> np.ndarray:
    r = np.minimum(np.arange(size) + 1, np.arange(size)[::-1] + 1).astype(np.float32)
    return np.clip(r / max(overlap // 2, 1), 0.02, 1.0)


def _whole(rgb: np.ndarray) -> np.ndarray:
    """Edge probability at the picture's own size from ONE run of an any-size
    model: padded at the bottom and right up to the next number of the series
    128, 224, 320, ... (by reflection, or by repeating the edge pixels when the
    picture is too small to reflect), then cut back to the picture."""
    h, w = rgb.shape[:2]
    pad_h, pad_w = _snap(h) - h, _snap(w) - w
    if pad_h or pad_w:
        mode = "reflect" if pad_h < h and pad_w < w else "edge"
        rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode=mode)
    return _run_tile(np.ascontiguousarray(rgb))[:h, :w]


def _tiled(rgb: np.ndarray) -> np.ndarray:
    """Edge probability at the picture's own size: one run when the model takes
    any size and the picture is not large, else from overlapping windows."""
    h, w = rgb.shape[:2]
    if _any_size and _snap(h) * _snap(w) <= _WHOLE_PICTURE_PIXELS:
        return _whole(rgb)
    th, tw = _tile_hw
    ph, pw = max(h, th), max(w, tw)
    if (ph, pw) != (h, w):
        mode = "reflect" if min(h, w) >= 2 else "edge"
        padded = np.pad(rgb, ((0, ph - h), (0, pw - w), (0, 0)), mode=mode)
    else:
        padded = rgb
    window = np.outer(_ramp(th), _ramp(tw))
    ys, xs = _starts(ph, th), _starts(pw, tw)
    if len(ys) == 1 and len(xs) == 1:
        return _run_tile(np.ascontiguousarray(padded))[:h, :w]
    acc = np.zeros((ph, pw), dtype=np.float32)
    wsum = np.zeros((ph, pw), dtype=np.float32)
    for y in ys:
        for x in xs:
            prob = _run_tile(np.ascontiguousarray(padded[y : y + th, x : x + tw]))
            acc[y : y + th, x : x + tw] += prob * window
            wsum[y : y + th, x : x + tw] += window
    return (acc / wsum)[:h, :w]


def _resize(prob: np.ndarray, w: int, h: int) -> np.ndarray:
    if prob.shape == (h, w):
        return prob
    img = Image.fromarray(np.ascontiguousarray(prob, dtype=np.float32), mode="F")
    return np.asarray(img.resize((w, h), Image.BICUBIC), dtype=np.float32)


def _multiscale(rgb: np.ndarray, scales=_BEST_SCALES) -> np.ndarray:
    h, w = rgb.shape[:2]
    total = np.zeros((h, w), dtype=np.float32)
    count = 0
    for sc in scales:
        if sc == 1.0:
            scaled = rgb
        else:
            sw, sh = max(32, int(round(w * sc))), max(32, int(round(h * sc)))
            resample = Image.LANCZOS if sc < 1 else Image.BICUBIC
            scaled = np.asarray(Image.fromarray(rgb).resize((sw, sh), resample))
        for mirrored in (False, True):
            src = scaled[:, ::-1] if mirrored else scaled
            prob = _tiled(np.ascontiguousarray(src))
            if mirrored:
                prob = prob[:, ::-1]
            total += _resize(prob, w, h)
            count += 1
    return total / count


# ---------------------------------------------------------------------- public


def _key(rgb: np.ndarray, quality: str) -> tuple:
    """Cache key: the pixels, the quality, and which model file is in use (the
    loaded one, or the one that would be loaded), so answers made with
    different model files are never mixed up."""
    digest = hashlib.blake2b(np.ascontiguousarray(rgb).tobytes(), digest_size=16).hexdigest()
    model = _model_id if _session is not None else _identify(model_path())
    return (digest, rgb.shape, quality, model)


def _probe_picture(h: int, w: int) -> np.ndarray:
    """A made-up uint8 (h, w, 3) picture with soft colour and hard outlines."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack(
        [110 + 70 * np.sin(xx / 37.0), 120 + 60 * np.cos(yy / 29.0), 100 + 50 * np.sin((xx + yy) / 53.0)], axis=-1
    )
    img[h // 6 : h // 2, w // 8 : w // 3] = (230, 40, 30)
    img[h // 2 : h - h // 8, w // 2 : w - w // 6] = (20, 190, 230)
    img[(xx - 0.72 * w) ** 2 + (yy - 0.3 * h) ** 2 < (0.16 * min(h, w)) ** 2] = (250, 250, 250)
    return np.clip(img, 0, 255).astype(np.uint8)


def _measure_speed() -> float:
    """Time one run of the network on a made-up picture (after one untimed run
    of the same size) and return megapixels per second. An any-size model gets
    a 320x416 picture; a fixed-size one can only take its own window, so it
    gets that, and the figure counts the pixels the network really worked on.
    Caller holds ``_lock``."""
    _ensure_session()
    h, w = _PROBE_SIZE if _any_size else _tile_hw
    picture = _probe_picture(h, w)
    _run_tile(picture)  # warm-up: loading, kernel compilation, memory
    started = time.perf_counter()
    _run_tile(picture)
    elapsed = max(time.perf_counter() - started, 1e-6)
    return (h * w) / 1e6 / elapsed


def speed_megapixels_per_second() -> float | None:
    """How fast the network runs here, in megapixels per second, as timed for
    the current session; None until "auto" has asked for it (or after the
    session was dropped). Never times anything itself."""
    with _lock:
        return _speed


def _set_speed(value: float | None) -> None:
    """Tests: set the remembered speed (None forgets it)."""
    global _speed
    with _lock:
        _speed = None if value is None else float(value)


def auto_quality() -> str:
    """The quality "auto" stands for in the current session: "best" when this
    machine runs the network at 8 megapixels per second or more, else "fast".
    Times it once per session if that has not happened yet."""
    global _speed
    with _lock:
        if _speed is None:
            _speed = _measure_speed()
        return "best" if _speed >= _BEST_MIN_SPEED else "fast"


_auto_quality = auto_quality


def edge_strength(rgb: np.ndarray, quality: str = "best") -> np.ndarray:
    """How much each pixel belongs to a line, float32 (h, w) in [0, 1].

    ``rgb`` is uint8 (h, w, 3). ``quality`` "fast" reads the picture once at
    its own size (in one pass, or in overlapping windows; see the module
    docstring); "best" also reads it at 0.6x, 1.6x and 2.4x and mirrored, and
    averages (about eight times the work); "auto" is "best" when the measured
    speed of this machine is at least 8 megapixels per second, else "fast".
    The result is cached (the last four pictures), so calling again with the
    same pixels returns the same, read-only, array. Raises RuntimeError when
    the neural edge finder is not available.
    """
    if quality not in ("auto", "fast", "best"):
        raise ValueError(f"quality must be 'auto', 'fast' or 'best', got {quality!r}")
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"rgb must be a uint8 array of shape (h, w, 3), got {rgb.dtype} {rgb.shape}")
    if rgb.shape[0] < 1 or rgb.shape[1] < 1:
        raise ValueError("rgb is empty")
    reason = unavailable_reason()
    if reason is not None:
        raise RuntimeError(reason)
    if quality == "auto":
        # "best" is about eight times the work, so it is only chosen when the
        # measured speed says it will not take long.
        quality = auto_quality()

    key = _key(rgb, quality)
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
            return hit
    with _lock:
        _ensure_session()
    prob = _multiscale(rgb) if quality == "best" else _tiled(rgb)
    out = np.clip(prob, 0.0, 1.0).astype(np.float32)
    out.setflags(write=False)
    with _cache_lock:
        _cache[key] = out
        while len(_cache) > _CACHE_SIZE:
            _cache.popitem(last=False)
    return out
