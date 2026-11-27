"""Finding the main subject of a photo (the boat, not the sky and water).

Uses up to two pretrained salient-object networks through ONNX Runtime:
U2-Net "small" (u2netp, Apache-2.0) and IS-Net "general use" (isnet, Apache-2.0).
Built the same way as neural.py: lazy onnxruntime import, one session per model
created on first use, graphics card through DirectML with a processor fallback,
a lock around inference, a small result cache. Every model whose file is
present is used; with only one present the finder works with that one alone.

Model facts, measured. Both take one NCHW float32 RGB input; the picture is
resized to the model's square size (bilinear) and normalised:
  u2netp: 320 x 320, divided by the resized picture's own maximum value, then
          (x - mean) / std with mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225).
  isnet:  1024 x 1024, divided by 255, then (x - 0.5) / 1.0.
The FIRST output is the answer: reshaped to its last two dimensions, rescaled
to 0..1 by its own minimum and maximum (all zeros when it varies by under
0.05: nothing found) and resized back to the picture's size (bilinear).

The answer for a picture is the mean over the models of one whole-picture
answer each (the "base"). When the subject found that way is small, a second
look is taken at the picture cropped to the subject's box, and inside that box
the zoomed answer is used, but only when it agrees there is a subject there;
if the zoomed look finds little or nothing, the first answer stands. A model
that finds nothing in a picture is left out of that picture's mean.

Importing this module does not import onnxruntime.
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
from scipy import ndimage

#: The two model files, in the order they are used.
MODEL_FILES = ("u2netp.onnx", "isnet-general-use.onnx")
#: The first model's file name, kept for code written when there was one model.
MODEL_FILE = MODEL_FILES[0]
#: Environment variable naming a folder that holds the model files (the same
#: one the neural edge finder uses).
MODELS_ENV = "UNIVERSALCONVERT_MODELS"

# file name -> (input size, mean, std, divide by the picture's own maximum)
_SPECS = {
    "u2netp.onnx": (320, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), True),
    "isnet-general-use.onnx": (1024, (0.5, 0.5, 0.5), (1.0, 1.0, 1.0), False),
}
#: When a network's raw answer varies by less than this over the whole
#: picture it has found nothing (rescaling noise to 0..1 would invent a subject).
_MIN_RAW_RANGE = 0.05
#: A picture whose brightest and darkest pixel differ by under this (of 255)
#: is blank.
_FLAT_LEVELS = 2.0
_CACHE_SIZE = 4
#: The zoomed look grows the subject's box by this share of its size on each
#: side, plus a few pixels; it is skipped when the box covers more than
#: ``_ZOOM_MAX_SHARE`` of the picture.
_ZOOM_MARGIN = 0.12
_ZOOM_PAD = 8
_ZOOM_MAX_SHARE = 0.8
#: A final mask smaller than this share of the picture is a speck, not a subject.
_MIN_SUBJECT_SHARE = 0.002

_GPU = "graphics card"
_CPU = "processor"

_lock = threading.RLock()
#: file name -> (session, input name, runs on the graphics card)
_sessions: dict[str, tuple] = {}
_gpu_failed = False
_force_cpu = False
_import_failed = ""

_cache_lock = threading.Lock()
_cache: "OrderedDict[tuple, np.ndarray]" = OrderedDict()


# ------------------------------------------------------------------ discovery


def _folders() -> list[Path]:
    folders = []
    env = os.environ.get(MODELS_ENV)
    if env:
        folders.append(Path(env))
    folders.append(Path(__file__).resolve().parent / "models")
    return folders


def _find(name: str) -> Path | None:
    for folder in _folders():
        candidate = folder / name
        if candidate.is_file():
            return candidate
    return None


def models_present() -> list[str]:
    """File names of the models that were found, in the order they are used."""
    return [name for name in MODEL_FILES if _find(name) is not None]


def model_path() -> Path | None:
    """The first present model's path (looking in the folder named by
    environment variable UNIVERSALCONVERT_MODELS, then in <this package>/models/);
    None if no model file is present."""
    for name in MODEL_FILES:
        found = _find(name)
        if found is not None:
            return found
    return None


def _runtime_present() -> bool:
    if _import_failed:
        return False
    try:
        return importlib.util.find_spec("onnxruntime") is not None
    except (ImportError, ValueError):
        return False


def available() -> bool:
    """At least one model file exists and onnxruntime imports."""
    return model_path() is not None and _runtime_present()


def unavailable_reason() -> str | None:
    """A plain sentence for a user, or None when available."""
    if not _runtime_present():
        detail = f" ({_import_failed})" if _import_failed else ""
        return f"The subject finder needs the onnxruntime package, which is not installed{detail}."
    if model_path() is None:
        return (
            f"The subject finder's model files ({MODEL_FILES[0]} and {MODEL_FILES[1]}) were not found. "
            f"Put them in a folder named by the {MODELS_ENV} environment variable "
            "or in the program's models folder."
        )
    return None


# -------------------------------------------------------------------- session


def _create_session(path: Path, use_gpu: bool):
    global _gpu_failed, _import_failed
    try:
        import onnxruntime as ort
    except Exception as exc:  # noqa: BLE001
        _import_failed = f"{type(exc).__name__}: {exc}"
        raise RuntimeError(unavailable_reason()) from exc
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    if use_gpu and "DmlExecutionProvider" in ort.get_available_providers():
        try:
            session = ort.InferenceSession(
                str(path), opts, providers=["DmlExecutionProvider", "CPUExecutionProvider"]
            )
            return session, session.get_providers()[0] == "DmlExecutionProvider"
        except Exception:  # noqa: BLE001
            _gpu_failed = True
    try:
        return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"]), False
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"The subject finder's model could not be loaded: {exc}") from exc


def _ensure_session(name: str):
    """The session for model ``name``, created on first use. Caller holds ``_lock``."""
    entry = _sessions.get(name)
    if entry is not None:
        return entry
    path = _find(name)
    if path is None:
        raise RuntimeError(unavailable_reason() or "The subject finder is not available.")
    session, on_gpu = _create_session(path, use_gpu=not (_gpu_failed or _force_cpu))
    entry = (session, session.get_inputs()[0].name, on_gpu)
    _sessions[name] = entry
    return entry


def device() -> str:
    """"graphics card" when every loaded model runs there, else "processor"."""
    with _lock:
        try:
            names = models_present()
            if not names:
                return _CPU
            entries = [_ensure_session(name) for name in names]
        except RuntimeError:
            return _CPU
        return _GPU if all(e[2] for e in entries) else _CPU


def _reset(force_cpu: bool = False) -> None:
    """Drop the sessions and the cached results. ``force_cpu`` keeps them off the
    graphics card."""
    global _force_cpu, _gpu_failed
    with _lock:
        _sessions.clear()
        _force_cpu = bool(force_cpu)
        if not force_cpu:
            _gpu_failed = False
    with _cache_lock:
        _cache.clear()


def _mark_gpu_failed() -> None:
    global _gpu_failed
    with _lock:
        _gpu_failed = True
        _sessions.clear()


def _run(name: str, x: np.ndarray) -> np.ndarray:
    """One network run of model ``name``; its first output as float32 (rows, cols)."""
    with _lock:
        session, input_name, on_gpu = _ensure_session(name)
        try:
            outs = session.run(None, {input_name: x})
        except Exception as exc:  # noqa: BLE001
            if not on_gpu:
                raise RuntimeError(f"The subject finder failed: {exc}") from exc
            _mark_gpu_failed()
            session, input_name, _ = _ensure_session(name)
            try:
                outs = session.run(None, {input_name: x})
            except Exception as exc2:  # noqa: BLE001
                raise RuntimeError(f"The subject finder failed: {exc2}") from exc2
    out = np.asarray(outs[0], dtype=np.float32)
    return out.reshape(out.shape[-2], out.shape[-1])


# ---------------------------------------------------------------------- public


def _key(rgb: np.ndarray, names: list[str]) -> tuple:
    digest = hashlib.blake2b(np.ascontiguousarray(rgb).tobytes(), digest_size=16).hexdigest()
    return (digest, rgb.shape, tuple(names))


def _answer(name: str, rgb: np.ndarray) -> np.ndarray:
    """One model's answer for ``rgb``: float32 (h, w) in [0, 1]."""
    size, mean, std, by_max = _SPECS[name]
    h, w = rgb.shape[:2]
    small = np.asarray(Image.fromarray(rgb).resize((size, size), Image.BILINEAR), dtype=np.float32)
    if float(small.max() - small.min()) < _FLAT_LEVELS:  # nothing to find in a blank picture
        return np.zeros((h, w), dtype=np.float32)
    small = small / (max(float(small.max()), 1e-6) if by_max else 255.0)
    x = ((small - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)).transpose(2, 0, 1)[None]
    raw = _run(name, np.ascontiguousarray(x, dtype=np.float32))
    lo, hi = float(raw.min()), float(raw.max())
    if hi - lo < _MIN_RAW_RANGE:
        return np.zeros((h, w), dtype=np.float32)
    pred = ((raw - lo) / (hi - lo)).astype(np.float32)
    if pred.shape != (h, w):
        img = Image.fromarray(np.ascontiguousarray(pred), mode="F")
        pred = np.asarray(img.resize((w, h), Image.BILINEAR), dtype=np.float32)
    return np.clip(pred, 0.0, 1.0).astype(np.float32)


def _mean_answer(names: list[str], rgb: np.ndarray) -> np.ndarray:
    """The mean of the answers of the models that found something. A model that
    found nothing (all zeros) says nothing, so it must not pull the others down."""
    answers = [_answer(name, rgb) for name in names]
    found = [a for a in answers if a.any()]
    if not found:
        return answers[0]
    total = found[0]
    for a in found[1:]:
        total = total + a
    return (total / len(found)).astype(np.float32)


def _main_pieces(mask: np.ndarray) -> np.ndarray:
    """The largest connected piece plus any piece at least a quarter of its
    size, holes filled."""
    if not mask.any():
        return np.zeros(mask.shape, dtype=bool)
    labels, count = ndimage.label(mask)
    sizes = np.asarray(ndimage.sum(mask, labels, index=np.arange(1, count + 1)))
    keep = np.concatenate([[False], sizes >= 0.25 * sizes.max()])
    return ndimage.binary_fill_holes(keep[labels])


def _zoom_box(rough: np.ndarray) -> tuple[int, int, int, int]:
    """(top, bottom, left, right) of the rough subject's box, grown and clipped."""
    h, w = rough.shape
    ys, xs = np.nonzero(rough)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    my, mx = int(_ZOOM_MARGIN * (y1 - y0)) + _ZOOM_PAD, int(_ZOOM_MARGIN * (x1 - x0)) + _ZOOM_PAD
    return max(0, y0 - my), min(h, y1 + my), max(0, x0 - mx), min(w, x1 + mx)


def subject_strength(rgb: np.ndarray) -> np.ndarray:
    """How much each pixel belongs to the main subject: float32 (h, w) in
    [0, 1] for uint8 ``rgb`` of shape (h, w, 3). Cached for repeated calls
    with the same pixels (the returned array is read-only). Raises
    RuntimeError with unavailable_reason() when unavailable."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"rgb must be a uint8 array of shape (h, w, 3), got {rgb.dtype} {rgb.shape}")
    if rgb.shape[0] < 1 or rgb.shape[1] < 1:
        raise ValueError("rgb is empty")
    reason = unavailable_reason()
    if reason is not None:
        raise RuntimeError(reason)
    names = models_present()
    key = _key(rgb, names)
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
            return hit
    h, w = rgb.shape[:2]
    base = _mean_answer(names, rgb)
    out = base
    rough = _main_pieces(base > 0.5)
    if rough.any():
        y0, y1, x0, x1 = _zoom_box(rough)
        if (y1 - y0) * (x1 - x0) <= _ZOOM_MAX_SHARE * h * w:
            fine = _mean_answer(names, np.ascontiguousarray(rgb[y0:y1, x0:x1]))
            # The zoomed answer replaces the first one inside the crop, but only
            # when it agrees there is a subject (it still covers at least half of
            # what the first look found). If it finds little or nothing, the
            # first look stands.
            if (fine > 0.5).sum() >= 0.5 * rough[y0:y1, x0:x1].sum():
                out = base.copy()
                out[y0:y1, x0:x1] = fine
    out = np.clip(out, 0.0, 1.0).astype(np.float32)
    out.setflags(write=False)
    with _cache_lock:
        _cache[key] = out
        while len(_cache) > _CACHE_SIZE:
            _cache.popitem(last=False)
    return out


def subject_mask(rgb: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Boolean (h, w) mask of the main subject: subject_strength above
    ``threshold``, keeping the largest connected piece plus any other piece
    at least a quarter of its size, with holes filled. All False when the
    network finds nothing, or only a speck (under 0.2 percent of the picture)."""
    mask = _main_pieces(subject_strength(rgb) > threshold)
    if mask.sum() < _MIN_SUBJECT_SHARE * mask.size:
        return np.zeros(mask.shape, dtype=bool)
    return mask
