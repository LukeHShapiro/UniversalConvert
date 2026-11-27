"""Get the neural edge-finder model ready for bundling.

    python fetch_model.py OUT_DIR [--source FILE]

The model is DexiNed, published by OpenCV under the MIT licence:
https://huggingface.co/opencv/edge_detection_dexined

It is downloaded (or taken from --source, a copy you already have), checked
against a known SHA-256, and converted. The conversion is needed because the
published file stores its weights block-quantised, which ONNX Runtime's
processor back end refuses; here every weight is dequantised once, following
the ONNX definition of DequantizeLinear, and stored as plain float32. The
network's output is unchanged (checked: identical to the graphics-card back
end running the original file).

Writes OUT_DIR/dexined_float.onnx and OUT_DIR/LICENSE-DexiNed.txt.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://huggingface.co/opencv/edge_detection_dexined/resolve/main/"
MODEL_NAME = "edge_detection_dexined_2024sep.onnx"
MODEL_SHA256 = "a50d01dc8481549c7dedb9eb3e0123b810a016520df75e4669a504609982cdd0"
OUT_NAME = "dexined_float.onnx"
LICENCE_NAME = "LICENSE-DexiNed.txt"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, target: Path) -> None:
    print("downloading", url)
    request = urllib.request.Request(url, headers={"User-Agent": "universalconvert-build"})
    with urllib.request.urlopen(request) as response, target.open("wb") as out:  # noqa: S310 (fixed https URL)
        shutil.copyfileobj(response, out)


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--source", type=Path, help="an already downloaded copy of " + MODEL_NAME)
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / OUT_NAME
    licence = out_dir / LICENCE_NAME
    stamp = out_dir / (OUT_NAME + ".source-sha256")
    if target.exists() and licence.exists() and stamp.exists() and stamp.read_text().strip() == MODEL_SHA256:
        print("model already prepared:", target)
        return 0

    work = out_dir / "_download"
    work.mkdir(exist_ok=True)
    src = args.source if args.source else work / MODEL_NAME
    if not args.source and not src.exists():
        download(BASE_URL + MODEL_NAME, src)
    if not src.exists():
        raise SystemExit(f"model file not found: {src}")
    digest = sha256(src)
    if digest != MODEL_SHA256:
        raise SystemExit(f"{src} is not the expected file (SHA-256 {digest})")

    licence_src = src.parent / "LICENSE"
    if licence_src.exists():
        shutil.copyfile(licence_src, licence)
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


if __name__ == "__main__":
    sys.exit(main())
