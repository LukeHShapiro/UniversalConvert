"""Get the models the app bundles ready for bundling.

    python fetch_model.py OUT_DIR [--source FILE] [--source-dir DIR]

Three models are prepared, and each is checked against a known SHA-256:

* DexiNed, the neural edge finder, published by OpenCV under the MIT licence:
  https://huggingface.co/opencv/edge_detection_dexined
  It is downloaded (or taken from --source, or from --source-dir), and
  converted. The conversion is needed because the published file stores its
  weights block-quantised, which ONNX Runtime's processor back end refuses;
  here every weight is dequantised once, following the ONNX definition of
  DequantizeLinear, and stored as plain float32. The network's output is
  unchanged (checked: identical to the graphics-card back end running the
  original file).
  Then the network is marked as taking a picture of any height and width
  (the published file only takes 480 x 640) and converted to half precision
  (float16 weights and maths, float32 in and out), which halves the file and
  runs faster on a graphics chip. Before anything is written, the result is run
  on a processor next to the float32 network on two made-up pictures
  (480 x 640 and 608 x 800) and the script stops unless the two agree.
* U2-Net small ("u2netp"), the subject finder, by Xuebin Qin and others
  (https://github.com/xuebinqin/U-2-Net), Apache License 2.0. Used as it is.
* IS-Net general use, the second subject finder, from "Highly Accurate
  Dichotomous Image Segmentation" by Xuebin Qin and others
  (https://github.com/xuebinqin/DIS), Apache License 2.0. Used as it is.

--source FILE is a copy of the DexiNed download you already have.
--source-dir DIR is a folder that may hold any of the original files
(edge_detection_dexined_2024sep.onnx, u2netp.onnx, isnet-general-use.onnx and
the licence files LICENSE-U2Net.txt and LICENSE-ISNet.txt); whatever is found
there is used instead of downloading. Anything not found is downloaded from
its fixed https address. Certificates are always checked. A file whose
SHA-256 is wrong stops the script. A model already in OUT_DIR with the right
SHA-256 is not fetched again.

Writes OUT_DIR/dexined_half.onnx, u2netp.onnx, isnet-general-use.onnx and
LICENSE-DexiNed.txt, LICENSE-U2Net.txt, LICENSE-ISNet.txt.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://huggingface.co/opencv/edge_detection_dexined/resolve/main/"
MODEL_NAME = "edge_detection_dexined_2024sep.onnx"
MODEL_SHA256 = "a50d01dc8481549c7dedb9eb3e0123b810a016520df75e4669a504609982cdd0"
OUT_NAME = "dexined_half.onnx"
#: The float32, fixed-size intermediate. Kept in OUT_DIR/_download, never bundled.
FLOAT_NAME = "dexined_float32.onnx"
#: The half-precision answer may differ from float32 by at most this (mean of the
#: seven sigmoid maps, every pixel, both test pictures).
HALF_TOLERANCE = 0.01
LICENCE_NAME = "LICENSE-DexiNed.txt"

APACHE_URL = "https://www.apache.org/licenses/LICENSE-2.0.txt"
#: Models that are bundled exactly as published: (file name, download address,
#: SHA-256, licence file name in the bundle).
PLAIN_MODELS = (
    (
        "u2netp.onnx",
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
        "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8",
        "LICENSE-U2Net.txt",
    ),
    (
        "isnet-general-use.onnx",
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
        "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a",
        "LICENSE-ISNet.txt",
    ),
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _HttpsOnly(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but never to an address that is not https."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise SystemExit(f"refusing to follow a redirect to a non-https address: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(url: str, target: Path) -> None:
    if not url.lower().startswith("https://"):
        raise SystemExit(f"refusing to download from a non-https address: {url}")
    print("downloading", url)
    request = urllib.request.Request(url, headers={"User-Agent": "universalconvert-build"})
    opener = urllib.request.build_opener(_HttpsOnly)  # default certificate checking, never switched off
    with opener.open(request) as response, target.open("wb") as out:  # noqa: S310 (fixed https URL)
        shutil.copyfileobj(response, out)


def prepare_plain_model(name: str, url: str, expected: str, licence_name: str, out_dir: Path,
                        source_dir: Path | None) -> None:
    """Put one unconverted model and its Apache licence into out_dir."""
    target = out_dir / name
    if target.exists() and sha256(target) == expected:
        print(f"{name} already prepared, not fetched again: {target}")
    else:
        local = source_dir / name if source_dir else None
        if local is not None and local.exists():
            print(f"using local copy {local}")
            src = local
        else:
            src = out_dir / "_download" / name
            src.parent.mkdir(exist_ok=True)
            download(url, src)
        digest = sha256(src)
        if digest != expected:
            raise SystemExit(
                f"{src} is not the expected {name}: its SHA-256 is {digest} but {expected} was expected. "
                "The file is damaged or is a different version; nothing was written for it."
            )
        partial = out_dir / (name + ".part")
        shutil.copyfile(src, partial)
        os.replace(partial, target)
        print(f"wrote {target} ({target.stat().st_size:,} bytes)")

    licence = out_dir / licence_name
    if licence.exists() and "Apache License" in licence.read_text(encoding="utf-8", errors="replace"):
        return
    local_licence = source_dir / licence_name if source_dir else None
    if local_licence is not None and local_licence.exists():
        shutil.copyfile(local_licence, licence)
    else:
        download(APACHE_URL, licence)
    text = licence.read_text(encoding="utf-8", errors="replace")
    if "Apache License" not in text or "Version 2.0" not in text:
        raise SystemExit(f"{licence_name} is not the Apache License 2.0 text that was expected; stop and check")
    print(f"wrote {licence} ({licence.stat().st_size:,} bytes)")


def convert(src: Path, dst: Path) -> int:
    import numpy as np
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(src))
    graph = model.graph
    inits = {i.name: i for i in graph.initializer}

    def attr(node, name, default):
        for a in node.attribute:
            if a.name == name:
                return a.i
        return default

    def dequantise(node) -> np.ndarray:
        x = numpy_helper.to_array(inits[node.input[0]]).astype(np.float64)
        scale = numpy_helper.to_array(inits[node.input[1]]).astype(np.float64)
        has_zero = len(node.input) > 2 and node.input[2]
        zero = numpy_helper.to_array(inits[node.input[2]]).astype(np.float64) if has_zero else np.zeros(())
        axis = attr(node, "axis", 1)
        block = attr(node, "block_size", 0)
        if scale.size == 1:  # one scale for the whole tensor
            return ((x - zero.reshape(-1)[0]) * scale.reshape(-1)[0]).astype(np.float32)
        if block and scale.ndim == x.ndim:  # one scale per block of entries along axis
            n = x.shape[axis]
            scale = np.repeat(scale, block, axis=axis).take(range(n), axis=axis)
            if zero.ndim == x.ndim:
                zero = np.repeat(zero, block, axis=axis).take(range(n), axis=axis)
            return ((x - zero) * scale).astype(np.float32)
        shape = [1] * x.ndim  # one scale per entry along axis
        shape[axis] = -1
        if zero.ndim == 1:
            zero = zero.reshape(shape)
        return ((x - zero) * scale.reshape(shape)).astype(np.float32)

    nodes = [n for n in graph.node if n.op_type == "DequantizeLinear"]
    if not all(all(i in inits for i in n.input if i) for n in nodes):
        raise SystemExit("unexpected model: a DequantizeLinear input is not a stored constant")
    used: set[str] = set()
    for node in nodes:
        graph.initializer.append(numpy_helper.from_array(dequantise(node), name=node.output[0]))
        used.update(i for i in node.input if i)
        graph.node.remove(node)
    still_needed = {i for n in graph.node for i in n.input}
    for name in used - still_needed:
        graph.initializer.remove(inits[name])
    onnx.checker.check_model(model)
    onnx.save(model, str(dst))
    return len(nodes)


def _any_size(model) -> None:
    """Mark the picture input and every output as any height and width."""
    g = model.graph
    for vi in list(g.input) + list(g.output):
        dims = vi.type.tensor_type.shape.dim
        dims[2].ClearField("dim_value")
        dims[2].dim_param = "height"
        dims[3].ClearField("dim_value")
        dims[3].dim_param = "width"
    del g.value_info[:]


def _to_half(model) -> int:
    """Half precision in place: float16 weights and Constant tensors, a Cast to
    half on the way in and Casts back to float32 on the way out. Returns the
    number of tensors converted."""
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    g = model.graph
    converted = 0
    for init in g.initializer:
        if init.data_type == TensorProto.FLOAT:
            init.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name))
            converted += 1
    for node in g.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT:
                    arr = numpy_helper.to_array(attr.t).astype(np.float16)
                    attr.t.CopyFrom(numpy_helper.from_array(arr))
                    converted += 1
                elif attr.name == "value_float":
                    raise SystemExit("unexpected model: a Constant holds a plain float, which is not handled")
    in_name = g.input[0].name
    inner_in = in_name + "_half"
    for node in g.node:
        for i, name in enumerate(node.input):
            if name == in_name:
                node.input[i] = inner_in
    casts_in = [helper.make_node("Cast", [in_name], [inner_in], to=TensorProto.FLOAT16, name="to_half")]
    casts_out = []
    for o in g.output:
        inner = o.name + "_half"
        for node in g.node:
            for i, name in enumerate(node.output):
                if name == o.name:
                    node.output[i] = inner
            for i, name in enumerate(node.input):  # an answer that also feeds a later step
                if name == o.name:
                    node.input[i] = inner
        casts_out.append(
            helper.make_node("Cast", [inner], [o.name], to=TensorProto.FLOAT, name="from_half_" + o.name)
        )
    nodes = casts_in + list(g.node) + casts_out
    del g.node[:]
    g.node.extend(nodes)
    return converted


def _made_up_picture(h: int, w: int, seed: int):
    """A deterministic picture with outlines in it: smooth colour, rectangles,
    a disc and a little noise. Returns the network's input, float32 (1, 3, h, w)
    (BGR with the training channel means taken off)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack(
        [90 + 60 * np.sin(xx / 70.0), 120 + 50 * np.cos(yy / 55.0), 110 + 40 * np.sin((xx + yy) / 90.0)], axis=-1
    )
    img[h // 8 : h // 2, w // 10 : w // 3] = (235, 40, 30)
    img[h // 2 : h - h // 8, w // 2 : w - w // 8] = (20, 200, 240)
    img[(xx - 0.7 * w) ** 2 + (yy - 0.3 * h) ** 2 < (0.15 * min(h, w)) ** 2] = (250, 250, 250)
    img += rng.normal(0, 4, img.shape).astype(np.float32)
    rgb = np.clip(img, 0, 255).astype(np.uint8)
    bgr = rgb[..., ::-1].astype(np.float32) - np.array([103.5, 116.2, 123.6], dtype=np.float32)
    return np.ascontiguousarray(bgr.transpose(2, 0, 1)[None])


def _mean_sigmoid(session, x):
    import numpy as np

    outs = session.run(None, {session.get_inputs()[0].name: x})
    total = 0.0
    for o in outs:
        total = total + 1.0 / (1.0 + np.exp(-np.asarray(o, dtype=np.float32)[0, 0]))
    return total / len(outs)


def prove_half(float_fixed: Path, any_float, half_bytes: bytes) -> None:
    """Run the half-precision network and the float32 one on a processor, on a
    480 x 640 and a 608 x 800 made-up picture, and stop unless the mean of the
    seven sigmoid maps agrees within HALF_TOLERANCE everywhere. The fixed-size
    float32 file can only be read at 480 x 640, so the larger picture is compared
    with the any-size float32 network held in memory."""
    import numpy as np
    import onnxruntime as ort

    quiet = ort.SessionOptions()
    quiet.log_severity_level = 3  # the loader warns about every unused shape constant
    cpu = ["CPUExecutionProvider"]
    half = ort.InferenceSession(half_bytes, quiet, providers=cpu)
    fixed = ort.InferenceSession(str(float_fixed), quiet, providers=cpu)
    anysize = ort.InferenceSession(any_float.SerializeToString(), quiet, providers=cpu)
    for (h, w), reference, label in (
        ((480, 640), fixed, "float32 fixed-size"),
        ((608, 800), anysize, "float32 any-size"),
    ):
        x = _made_up_picture(h, w, seed=h)
        a, b = _mean_sigmoid(half, x), _mean_sigmoid(reference, x)
        if a.shape != (h, w) or b.shape != (h, w):
            raise SystemExit(f"half-precision check failed: answers have shape {a.shape} and {b.shape}, expected {(h, w)}")
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise SystemExit(f"half-precision check failed at {w} x {h}: an answer is not a finite number")
        worst = float(np.abs(a - b).max())
        print(f"checked {w} x {h}: half precision vs {label}: worst difference {worst:.5f}, mean {float(np.abs(a - b).mean()):.6f}")
        if worst > HALF_TOLERANCE:
            raise SystemExit(
                f"half-precision check failed at {w} x {h}: it differs from {label} by {worst:.4f}, "
                f"more than {HALF_TOLERANCE}. {OUT_NAME} was not written."
            )


def make_half(float_fixed: Path, dst: Path) -> int:
    """Turn the float32 fixed-size network into the bundled any-size half-precision
    one, prove it, and write it to ``dst``. Returns the number of tensors converted."""
    import copy

    import onnx

    any_float = onnx.load(str(float_fixed))
    _any_size(any_float)
    onnx.checker.check_model(any_float)
    half = copy.deepcopy(any_float)
    converted = _to_half(half)
    onnx.checker.check_model(half)
    half_bytes = half.SerializeToString()
    try:
        prove_half(float_fixed, any_float, half_bytes)
    except ImportError:
        raise SystemExit("onnxruntime is needed to check the half-precision model before it is written; install it") from None
    partial = dst.with_name(dst.name + ".part")
    partial.write_bytes(half_bytes)
    os.replace(partial, dst)
    return converted


def prepare_dexined(args: argparse.Namespace, out_dir: Path) -> int:
    target = out_dir / OUT_NAME
    licence = out_dir / LICENCE_NAME
    stamp = out_dir / (OUT_NAME + ".source-sha256")
    if target.exists() and licence.exists() and stamp.exists() and stamp.read_text().strip() == MODEL_SHA256:
        print("model already prepared:", target)
        return 0

    work = out_dir / "_download"
    work.mkdir(exist_ok=True)
    src = args.source if args.source else work / MODEL_NAME
    if not args.source and args.source_dir and (args.source_dir / MODEL_NAME).exists():
        src = args.source_dir / MODEL_NAME
        print(f"using local copy {src}")
    if not args.source and not src.exists():
        download(BASE_URL + MODEL_NAME, src)
    if not src.exists():
        raise SystemExit(f"model file not found: {src}")
    digest = sha256(src)
    if digest != MODEL_SHA256:
        raise SystemExit(f"{src} is not the expected file (SHA-256 {digest})")

    licence_src = src.parent / "LICENSE"
    named_licence = args.source_dir / LICENCE_NAME if args.source_dir else None
    if licence_src.exists():
        shutil.copyfile(licence_src, licence)
    elif named_licence is not None and named_licence.exists():
        shutil.copyfile(named_licence, licence)
    else:
        download(BASE_URL + "LICENSE", licence)
    if "MIT License" not in licence.read_text(encoding="utf-8", errors="replace"):
        raise SystemExit("the model's licence file is not the MIT licence that was expected; stop and check")

    float_fixed = work / FLOAT_NAME
    count = convert(src, float_fixed)
    print(f"converted {count} quantised tensors -> {float_fixed} ({float_fixed.stat().st_size / 1e6:.0f} MB, intermediate)")
    tensors = make_half(float_fixed, target)
    stamp.write_text(MODEL_SHA256 + "\n")
    print(f"half precision: {tensors} tensors -> {target} ({target.stat().st_size / 1e6:.0f} MB)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--source", type=Path, help="an already downloaded copy of " + MODEL_NAME)
    parser.add_argument("--source-dir", type=Path,
                        help="a folder holding any of the original model and licence files; found files are used "
                             "instead of downloading")
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.source_dir and not args.source_dir.is_dir():
        raise SystemExit(f"source folder not found: {args.source_dir}")
    prepare_dexined(args, out_dir)
    for name, url, expected, licence_name in PLAIN_MODELS:
        prepare_plain_model(name, url, expected, licence_name, out_dir, args.source_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
