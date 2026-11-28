"""Collect the licences of every bundled third-party package into one file.

Usage: python make_notices.py OUTPUT.txt

Reads the licence files that each installed distribution ships in its
metadata, starting from this project's own dependencies and following theirs.
"""

from __future__ import annotations

import re
import sys
from importlib import metadata
from pathlib import Path

ROOT = "universalconvert"
#: Build-time only; not inside the installed app.
SKIP = {"pytest", "pyinstaller", "pyinstaller-hooks-contrib", "hatchling", "pip", "setuptools", "wheel"}


#: The models bundled as data, keyed by the name in their LICENSE-<name>.txt
#: file: (what it is, who made it, where it comes from, its licence).
MODELS = {
    "DexiNed": (
        "DexiNed (neural edge-finder model, bundled as data)",
        "Xavier Soria Poma and others; the file (dexined_half.onnx) is OpenCV's published copy, "
        "converted to accept any picture size and to half precision",
        "https://huggingface.co/opencv/edge_detection_dexined",
        "MIT License",
    ),
    "U2Net": (
        "U2-Net small, u2netp (subject-finder model, bundled as data)",
        "Xuebin Qin and others",
        "https://github.com/xuebinqin/U-2-Net",
        "Apache License 2.0",
    ),
    "ISNet": (
        "IS-Net general use (subject-finder model, bundled as data)",
        'Xuebin Qin and others, from "Highly Accurate Dichotomous Image Segmentation"',
        "https://github.com/xuebinqin/DIS",
        "Apache License 2.0",
    ),
}


def canon(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def requirement_names(dist: metadata.Distribution) -> list[str]:
    out = []
    for req in dist.requires or []:
        if "extra ==" in req:
            continue
        marker = req.split(";", 1)[1] if ";" in req else ""
        if 'sys_platform == "darwin"' in marker or 'sys_platform == "linux"' in marker:
            continue
        m = re.match(r"\s*([A-Za-z0-9_.\-]+)", req)
        if m:
            out.append(canon(m.group(1)))
    return out


def closure() -> list[metadata.Distribution]:
    seen: dict[str, metadata.Distribution] = {}
    todo = [canon(ROOT)]
    while todo:
        name = todo.pop()
        if name in seen or name in SKIP:
            continue
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        seen[name] = dist
        todo.extend(requirement_names(dist))
    seen.pop(canon(ROOT), None)
    return [seen[k] for k in sorted(seen)]


def licence_texts(dist: metadata.Distribution) -> list[tuple[str, str]]:
    texts = []
    for f in dist.files or []:
        parts = [p.lower() for p in f.parts]
        name = parts[-1]
        in_meta = any(p.endswith(".dist-info") for p in parts)
        if name.endswith((".py", ".pyc")):
            continue
        named = bool(re.search(r"(licen[cs]e|copying|notice|authors)", name))
        # Newer wheels keep licences under <dist-info>/licenses/ with names such
        # as "Apache-2.0.txt"; some packages keep LICENSE beside their code.
        in_licences_dir = in_meta and "licenses" in parts[:-1]
        beside_code = len(parts) <= 2 and bool(re.match(r"(licen[cs]e|copying|notice|thirdpartynotices)", name))
        if (in_meta and (named or in_licences_dir)) or beside_code:
            try:
                texts.append((f.name, Path(dist.locate_file(f)).read_text(encoding="utf-8", errors="replace")))
            except OSError:
                pass
    return texts


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "THIRD-PARTY-NOTICES.txt")
    lines = [
        "UniversalConvert includes the following third-party software.",
        "Each component remains under its own licence, reproduced below.",
        "Components under the LGPL (such as libheif and libde265 inside pi-heif)",
        "are shipped as separate library files in the installation folder and",
        "may be replaced with compatible builds.",
        "",
    ]
    missing = []
    for dist in closure():
        meta = dist.metadata
        licence = meta.get("License-Expression") or meta.get("License") or ""
        licence = licence.strip().splitlines()[0][:120] if licence.strip() else "see licence text"
        lines += ["=" * 78, f"{meta['Name']} {dist.version}", f"Licence: {licence}",
                  f"Home: {meta.get('Home-page') or meta.get('Project-URL') or ''}", "=" * 78, ""]
        texts = licence_texts(dist)
        if not texts:
            missing.append(meta["Name"])
            lines += ["(This package ships no licence file; see its home page.)", ""]
        for fname, text in texts:
            lines += [f"--- {fname} ---", text.rstrip(), ""]
    # Bundled data files that carry their own licence (the models).
    for extra in sorted((Path(__file__).parent / "models").glob("LICENSE-*.txt")):
        name = extra.stem.replace("LICENSE-", "")
        what, made_by, source, licence = MODELS.get(
            name, (f"{name} (model, bundled as data)", "see the licence text", "see the licence text", "see below"))
        lines += ["=" * 78, what, f"Made by: {made_by}", f"From: {source}", f"Licence: {licence}", "=" * 78, "",
                  extra.read_text(encoding="utf-8", errors="replace").rstrip(), ""]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB); packages without a licence file: {missing or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
