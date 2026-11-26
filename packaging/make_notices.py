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
        if in_meta and re.search(r"(licen[cs]e|copying|notice|authors)", name) and not name.endswith(".py"):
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
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB); packages without a licence file: {missing or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
