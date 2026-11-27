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

Writes OUT_DIR/dexined_float.onnx, u2netp.onnx, isnet-general-use.onnx and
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
OUT_NAME = "dexined_float.onnx"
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

    count = convert(src, target)
    stamp.write_text(MODEL_SHA256 + "\n")
    print(f"converted {count} quantised tensors -> {target} ({target.stat().st_size / 1e6:.0f} MB)")

    try:  # prove the result loads and runs on a processor
        import numpy as np
        import onnxruntime as ort

        quiet = ort.SessionOptions()
        quiet.log_severity_level = 3  # the loader warns about every unused shape constant
        session = ort.InferenceSession(str(target), quiet, providers=["CPUExecutionProvider"])
        inp = session.get_inputs()[0]
        out = session.run(None, {inp.name: np.zeros(inp.shape, dtype=np.float32)})
        print(f"checked: runs on a processor, {len(out)} outputs of shape {out[-1].shape}")
    except ImportError:
        print("onnxruntime not installed here; skipped the run check")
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
