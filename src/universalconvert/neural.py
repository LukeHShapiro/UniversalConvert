"""Neural edge finder: where the lines of a photograph belong.

A pretrained edge-detection network (DexiNed, MIT licence) looks at the
picture and says, for every pixel, how much it belongs to an outline. Unlike
a gradient filter it draws the edges of objects and mostly ignores texture,
so the strokes made from it read as a drawing instead of a scribble.

The model is a plain ONNX file, ``dexined_float.onnx`` (float weights; the
published file keeps some constants in a form that not every runtime
accepts). It is looked for in the folder named by the environment variable
``UNIVERSALCONVERT_MODELS`` and then in the ``models`` folder next to this
file. Everything here degrades quietly: without the file or without
onnxruntime, :func:`available` is False and callers use the classic tracer.

Importing this module does not import onnxruntime.

How a picture is read. The network takes 640x480 windows. The picture is
never squashed to that size (that would lose all fine detail); it is cut into
overlapping windows at its own size and the answers are blended with a ramp
so no seam shows. ``"best"`` additionally looks at the picture at 0.6x, 1x,
1.6x and 2.4x and mirrored at each, and averages the eight answers: the
magnified looks are what recover small features such as eyes, the reduced
look what recovers large smooth outlines.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_FILE = "dexined_float.onnx"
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
# Fallback window size if the model does not state one.
_DEFAULT_TILE = (480, 640)

_GPU = "graphics card"
_CPU = "processor"

# One lock covers creating the session and every run of it, so two threads
# can never use it at once.
_lock = threading.RLock()
_session = None  # onnxruntime.InferenceSession
_input_name = ""
_tile_hw = _DEFAULT_TILE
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
        candidate = folder / MODEL_FILE
        if candidate.is_file():
            return candidate
    return None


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


def _create_session(path: Path, use_gpu: bool):
    """(session, on_gpu). Any failure on the graphics card falls back to the
    processor."""
    global _gpu_failed, _import_failed
    try:
        import onnxruntime as ort
    except Exception as exc:  # noqa: BLE001 - any import trouble means "no runtime"
        _import_failed = f"{type(exc).__name__}: {exc}"
        raise RuntimeError(unavailable_reason()) from exc
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    if use_gpu and "DmlExecutionProvider" in ort.get_available_providers():
        try:
            session = ort.InferenceSession(
                str(path), opts, providers=["DmlExecutionProvider", "CPUExecutionProvider"]
            )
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
    global _session, _input_name, _tile_hw, _on_gpu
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
    _session, _input_name, _tile_hw, _on_gpu = session, inp.name, (th, tw), on_gpu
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
    global _session, _force_cpu, _gpu_failed
    with _lock:
        _session = None
        _force_cpu = bool(force_cpu)
        if not force_cpu:
            _gpu_failed = False
    with _cache_lock:
        _cache.clear()


def _clear_cache() -> None:
    with _cache_lock:
        _cache.clear()


def _run_tile(tile: np.ndarray) -> np.ndarray:
    """One window, uint8 (th, tw, 3) RGB -> mean of the network's seven
    sigmoid maps, float32 (th, tw)."""
    global _session
    bgr = tile[..., ::-1].astype(np.float32) - _MEAN_BGR
    x = np.ascontiguousarray(bgr.transpose(2, 0, 1)[None])
    with _lock:
        session = _ensure_session()
        try:
            outs = session.run(None, {_input_name: x})
        except Exception as exc:  # noqa: BLE001
            if not _on_gpu:
                raise RuntimeError(f"The neural edge finder failed: {exc}") from exc
            # The graphics card could not run it: remember, and use the processor.
            _mark_gpu_failed()
            session = _ensure_session()
            try:
                outs = session.run(None, {_input_name: x})
            except Exception as exc2:  # noqa: BLE001
                raise RuntimeError(f"The neural edge finder failed: {exc2}") from exc2
    total = np.zeros(outs[0].shape[-2:], dtype=np.float32)
    for o in outs:
        logits = np.asarray(o, dtype=np.float32)[0, 0]
        total += 1.0 / (1.0 + np.exp(-logits))
    return total / len(outs)


def _mark_gpu_failed() -> None:
    global _session, _gpu_failed
    with _lock:
        _gpu_failed = True
        _session = None


# ---------------------------------------------------------------- tiled passes


def _starts(n: int, size: int, overlap: int = _OVERLAP) -> list[int]:
    """Window start positions along an axis of length ``n``."""
    if n <= size:
        return [0]
    return sorted(set(range(0, n - size, size - overlap)) | {n - size})


def _ramp(size: int, overlap: int = _OVERLAP) -> np.ndarray:
    r = np.minimum(np.arange(size) + 1, np.arange(size)[::-1] + 1).astype(np.float32)
    return np.clip(r / max(overlap // 2, 1), 0.02, 1.0)


def _tiled(rgb: np.ndarray) -> np.ndarray:
    """Edge probability at the picture's own size, from overlapping windows."""
    th, tw = _tile_hw
    h, w = rgb.shape[:2]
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
    digest = hashlib.blake2b(np.ascontiguousarray(rgb).tobytes(), digest_size=16).hexdigest()
    return (digest, rgb.shape, quality)


def edge_strength(rgb: np.ndarray, quality: str = "best") -> np.ndarray:
    """How much each pixel belongs to a line, float32 (h, w) in [0, 1].

    ``rgb`` is uint8 (h, w, 3). ``quality`` "fast" reads the picture once in
    overlapping windows at its own size; "best" also reads it at 0.6x, 1.6x
    and 2.4x and mirrored, and averages (about eight times the work). The
    result is cached (the last four pictures), so calling again with the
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
        # "best" is about eight times the work: seconds on a graphics card,
        # about a minute on a processor.
        quality = "best" if device() == "graphics card" else "fast"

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
