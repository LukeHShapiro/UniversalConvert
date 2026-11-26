"""Tests for universalconvert.raster_io.

Fixtures are built at run time from skimage's bundled photographs. Expected
answers come from independent facts: the EXIF orientation table written out
from the spec, header bytes parsed with struct, tifffile and pypdfium2 reading
what we wrote, an ICC profile built from published primaries, and shapes whose
rendered pixels are known analytically.
"""

from __future__ import annotations

import io
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest
import skimage.data as skdata
from PIL import Image

from universalconvert import raster_io as rio
from universalconvert.raster_io import (
    ImageReadError,
    ImageWriteError,
    flatten_alpha,
    frame_count,
    images_to_pdf,
    iter_frames,
    kind_of,
    load_image,
    render_pdf_page,
    render_svg,
    save_image,
)

DATA = Path(__file__).parent / "data"


# ------------------------------------------------------------------ helpers
def psnr(a, b) -> float:
    mse = ((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2).mean()
    return 99.0 if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


@pytest.fixture(scope="module")
def photo() -> Image.Image:
    """A non-square crop of the astronaut photograph with distinct corners."""
    full = Image.fromarray(skdata.astronaut()).resize((192, 128), Image.Resampling.LANCZOS)
    a = np.array(full)
    a[0:6, 0:6] = (255, 0, 0)        # top-left red
    a[0:6, -6:] = (0, 255, 0)        # top-right green
    a[-6:, 0:6] = (0, 0, 255)        # bottom-left blue
    a[-6:, -6:] = (255, 255, 0)      # bottom-right yellow
    return Image.fromarray(a)


def arr(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"))


def stored_for_orientation(V: np.ndarray, o: int) -> np.ndarray:
    """The pixels a camera stores so that EXIF orientation ``o`` displays V
    upright. Written from the EXIF specification, not from Pillow's table."""
    T = V.transpose(1, 0, 2)
    return {1: V, 2: V[:, ::-1], 3: V[::-1, ::-1], 4: V[::-1, :], 5: T, 6: T[::-1, :],
            7: T[::-1, ::-1], 8: T[:, ::-1]}[o]


def exif_bytes(o: int) -> bytes:
    ex = Image.Exif()
    ex[0x0112] = o
    return ex.tobytes()


# ------------------------------------------------------------------ kind_of
@pytest.mark.parametrize("name,kind", [
    ("a.JPG", "image"), ("a.jpeg", "image"), ("a.heic", "image"), ("a.AVIF", "image"),
    ("a.ico", "image"), ("a.pdf", "pdf"), ("a.SVG", "svg"), ("a.txt", None), ("noext", None),
    ("a.svgz", None),
])
def test_kind_of(name, kind):
    assert kind_of(name) == kind


# ------------------------------------------------------------------ round trips
@pytest.mark.parametrize("fmt,ext", [("png", ".png"), ("bmp", ".bmp"), ("tiff", ".tif")])
def test_lossless_formats_roundtrip_exactly(tmp_path, photo, fmt, ext):
    out = save_image(photo, tmp_path / f"x{ext}")
    got = load_image(out)
    assert got.image.mode == "RGB" and got.kind == "image" and got.frame == 0
    assert np.array_equal(arr(got.image), arr(photo))


def test_webp_lossless_exact_and_lossy_close(tmp_path, photo):
    save_image(photo, tmp_path / "l.webp", lossless=True)
    assert np.array_equal(arr(load_image(tmp_path / "l.webp").image), arr(photo))
    save_image(photo, tmp_path / "q.webp", quality=90)
    assert psnr(arr(load_image(tmp_path / "q.webp").image), arr(photo)) > 30


def test_jpeg_quality_controls_size_and_fidelity(tmp_path, photo):
    save_image(photo, tmp_path / "hi.jpg", quality=95)
    save_image(photo, tmp_path / "lo.jpg", quality=20)
    hi = psnr(arr(load_image(tmp_path / "hi.jpg").image), arr(photo))
    lo = psnr(arr(load_image(tmp_path / "lo.jpg").image), arr(photo))
    assert hi > 33 and hi > lo + 3
    assert (tmp_path / "hi.jpg").stat().st_size > (tmp_path / "lo.jpg").stat().st_size
    assert (tmp_path / "hi.jpg").read_bytes()[:2] == b"\xff\xd8"


def test_avif_lossy_and_lossless(tmp_path, photo):
    save_image(photo, tmp_path / "a.avif", quality=85)
    assert psnr(arr(load_image(tmp_path / "a.avif").image), arr(photo)) > 30
    save_image(photo, tmp_path / "l.avif", lossless=True)
    got = load_image(tmp_path / "l.avif").image
    assert np.abs(arr(got).astype(int) - arr(photo).astype(int)).max() <= 6
    assert (tmp_path / "a.avif").read_bytes()[4:12] == b"ftypavif"


def test_gif_roundtrip_is_a_256_colour_approximation(tmp_path, photo):
    save_image(photo, tmp_path / "x.gif")
    got = load_image(tmp_path / "x.gif")
    assert got.format == "GIF" and got.image.size == photo.size
    assert psnr(arr(got.image), arr(photo)) > 22
    assert (tmp_path / "x.gif").read_bytes()[:6] in (b"GIF87a", b"GIF89a")


def test_ico_largest_entry_is_exact_and_nonsquare_is_padded(tmp_path):
    sq = Image.fromarray(skdata.astronaut()).resize((256, 256)).convert("RGBA")
    save_image(sq, tmp_path / "sq.ico")
    got = load_image(tmp_path / "sq.ico").image
    assert got.size == (256, 256) and np.array_equal(np.asarray(got), np.asarray(sq))
    ico = Image.open(tmp_path / "sq.ico")
    assert set(ico.info["sizes"]) == {(s, s) for s in (16, 24, 32, 48, 64, 128, 256)}

    wide = Image.new("RGBA", (100, 50), (200, 10, 10, 255))
    save_image(wide, tmp_path / "wide.ico")
    got = np.asarray(load_image(tmp_path / "wide.ico").image)
    assert got.shape[:2] == (64, 64)           # largest listed size that fits 100x100
    assert got[1, 32, 3] == 0                  # padding above the picture is transparent
    assert got[32, 32, 3] == 255 and got[32, 32, 0] > 150


def test_camera_photograph_greyscale_roundtrip(tmp_path):
    cam = skdata.camera()
    save_image(Image.fromarray(cam), tmp_path / "cam.png")
    assert Image.open(tmp_path / "cam.png").mode == "L"          # kept as greyscale on disk
    got = np.asarray(load_image(tmp_path / "cam.png").image)
    assert got.shape == cam.shape + (3,)
    assert (got[..., 0] == cam).all() and (got[..., 1] == cam).all() and (got[..., 2] == cam).all()


def test_save_format_override_and_extension_rules(tmp_path, photo):
    p = save_image(photo, tmp_path / "noext", format="png")
    assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    p = save_image(photo, tmp_path / "x.dat", format="JPG")
    assert p.read_bytes()[:2] == b"\xff\xd8"
    assert sorted(f.name for f in tmp_path.iterdir()) == ["noext", "x.dat"]   # no temp files left
    with pytest.raises(ImageWriteError):
        save_image(photo, tmp_path / "x.xyz")
    with pytest.raises(ImageWriteError):
        save_image(photo, tmp_path / "x.png", format="heic")
    with pytest.raises(ImageWriteError):
        save_image(photo, tmp_path / "x.jpg", quality=0)
    with pytest.raises(ImageWriteError):
        save_image(photo, tmp_path / "x.png", dpi=-5)
    assert not (tmp_path / "x.xyz").exists()


# ------------------------------------------------------------------ orientation
@pytest.mark.parametrize("o", range(1, 9))
@pytest.mark.parametrize("fmt", ["png", "tiff", "webp", "jpeg", "avif"])
def test_exif_orientation_is_applied(tmp_path, photo, o, fmt):
    V = arr(photo)
    stored = Image.fromarray(np.ascontiguousarray(stored_for_orientation(V, o)))
    p = tmp_path / f"o{o}.{fmt}"
    if fmt == "png":
        stored.save(p, exif=exif_bytes(o))
    elif fmt == "tiff":
        stored.save(p, exif=exif_bytes(o))
    elif fmt == "webp":
        stored.save(p, lossless=True, exif=exif_bytes(o))
    elif fmt == "jpeg":
        stored.save(p, quality=95, subsampling=0, exif=exif_bytes(o))
    else:
        stored.save(p, quality=95, subsampling="4:4:4", exif=exif_bytes(o))
    got = arr(load_image(p).image)
    assert got.shape == V.shape
    if fmt in ("png", "tiff", "webp"):
        assert np.array_equal(got, V)
    else:
        assert psnr(got, V) > 30
        # the four corner patches are in the right corners
        assert got[2, 2, 0] > 200 and got[2, -3, 1] > 200 and got[-3, 2, 2] > 200


def test_heic_files_are_read_and_oriented():
    o1 = load_image(DATA / "heic_o1.heic")
    o6 = load_image(DATA / "heic_o6.heic")
    assert o1.format.upper().startswith("HEIF") and o1.frame_count == 1
    assert o1.image.mode in ("RGB", "RGBA")
    # Both files hold the same 600x400 landscape picture; o6 is stored rotated and flagged.
    assert o1.image.size == (600, 400) and o6.image.size == (600, 400)
    assert psnr(arr(o1.image), arr(o6.image)) > 30
    # and it is a real picture, not a flat field
    assert arr(o1.image).std() > 20


# ------------------------------------------------------------------ colour modes
def test_rgba_alpha_is_kept(tmp_path):
    a = np.zeros((10, 12, 4), np.uint8)
    a[..., :3] = (10, 200, 90)
    a[..., 3] = np.arange(12) * 20
    save_image(Image.fromarray(a, "RGBA"), tmp_path / "a.png")
    got = load_image(tmp_path / "a.png")
    assert got.image.mode == "RGBA" and np.array_equal(np.asarray(got.image), a)


def test_palette_with_transparency_becomes_rgba(tmp_path):
    p = Image.new("P", (4, 4), 1)
    p.putpalette([255, 0, 0, 0, 0, 255] + [0] * 250 * 3)
    p.putpixel((0, 0), 0)
    p.save(tmp_path / "p.png", transparency=0)         # palette index 0 (red) is transparent
    got = np.asarray(load_image(tmp_path / "p.png").image)
    assert got.shape == (4, 4, 4)
    assert got[0, 0, 3] == 0 and tuple(got[1, 1]) == (0, 0, 255, 255)


def test_palette_without_transparency_becomes_rgb(tmp_path):
    p = Image.new("P", (3, 3), 0)
    p.putpalette([7, 8, 9] + [0] * 255 * 3)
    p.save(tmp_path / "p.png")
    got = load_image(tmp_path / "p.png").image
    assert got.mode == "RGB" and got.getpixel((1, 1)) == (7, 8, 9)


def test_greyscale_with_alpha(tmp_path):
    la = Image.new("LA", (4, 4), (100, 255))
    la.putpixel((2, 2), (200, 64))
    la.save(tmp_path / "la.png")
    got = load_image(tmp_path / "la.png").image
    assert got.mode == "RGBA"
    assert got.getpixel((0, 0)) == (100, 100, 100, 255)
    assert got.getpixel((2, 2)) == (200, 200, 200, 64)
    # and writing LA keeps it as LA in PNG
    save_image(la, tmp_path / "la2.png")
    assert Image.open(tmp_path / "la2.png").mode == "LA"


def test_16_bit_greyscale_png_is_scaled_to_8_bit(tmp_path):
    ramp = np.linspace(0, 65535, 64, dtype=np.uint16)[None, :].repeat(4, axis=0)
    Image.fromarray(ramp).save(tmp_path / "g16.png")
    raw = Image.open(tmp_path / "g16.png")
    assert raw.mode.startswith("I")                      # really 16 bit on disk
    got = np.asarray(load_image(tmp_path / "g16.png").image)
    expect = np.rint(ramp.astype(np.float64) / 65535 * 255).astype(int)
    assert got.shape == (4, 64, 3)
    assert np.abs(got[..., 0].astype(int) - expect).max() <= 1
    assert got[0, 0, 0] == 0 and got[0, -1, 0] == 255


def _png16_rgb(path: Path, a16: np.ndarray) -> None:
    """Write a 16-bit RGB PNG by hand (Pillow cannot)."""
    h, w, _ = a16.shape
    raw = b"".join(b"\x00" + a16[r].astype(">u2").tobytes() for r in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def test_16_bit_rgb_png(tmp_path):
    a16 = np.zeros((2, 3, 3), np.uint16)
    a16[0, 0] = (65535, 0, 0)
    a16[0, 1] = (0, 32896, 0)           # 32896 = 128 * 257
    a16[0, 2] = (0, 0, 65535)
    a16[1, 0] = (257 * 77, 257 * 200, 257 * 5)
    _png16_rgb(tmp_path / "rgb16.png", a16)
    got = np.asarray(load_image(tmp_path / "rgb16.png").image).astype(int)
    expect = np.rint(a16 / 257.0).astype(int)
    assert got.shape == (2, 3, 3) and np.abs(got - expect).max() <= 1


@pytest.mark.parametrize("ext", [".jpg", ".tif"])
def test_cmyk_images_become_rgb(tmp_path, ext):
    cases = {"white": ((0, 0, 0, 0), lambda p: min(p) > 235),
             "black": ((0, 0, 0, 255), lambda p: max(p) < 40),
             "cyan": ((255, 0, 0, 0), lambda p: p[0] < 80 and p[1] > 150 and p[2] > 150),
             "yellow": ((0, 0, 255, 0), lambda p: p[0] > 200 and p[1] > 200 and p[2] < 100)}
    for name, (cmyk, ok) in cases.items():
        p = tmp_path / f"{name}{ext}"
        Image.new("CMYK", (16, 16), cmyk).save(p)
        got = load_image(p).image
        assert got.mode == "RGB"
        assert ok(got.getpixel((8, 8))), (name, got.getpixel((8, 8)))


def test_broken_icc_profile_is_ignored(tmp_path, photo):
    photo.save(tmp_path / "bad.png", icc_profile=b"this is not an ICC profile" * 20)
    photo.save(tmp_path / "bad.jpg", icc_profile=b"\x00" * 40, quality=95)
    assert np.array_equal(arr(load_image(tmp_path / "bad.png").image), arr(photo))
    assert psnr(arr(load_image(tmp_path / "bad.jpg").image), arr(photo)) > 30


def test_srgb_profile_leaves_pixels_alone(tmp_path, photo):
    from PIL import ImageCms

    prof = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    photo.save(tmp_path / "s.png", icc_profile=prof)
    assert np.array_equal(arr(load_image(tmp_path / "s.png").image), arr(photo))


# --- an Adobe-RGB-like profile built from published primaries (independent of the loader)
def _s15(v):
    return struct.pack(">i", int(round(v * 65536)))


def _xyz(v):
    return b"XYZ " + b"\0" * 4 + b"".join(_s15(x) for x in v)


def _srgb_eotf(v):
    v = np.asarray(v, np.float64)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _adobe_like_profile() -> tuple[bytes, np.ndarray]:
    """(profile bytes, matrix linear-sRGB -> linear-this-space)."""
    B = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])

    def xyz_of(xy):
        return np.array([xy[0] / xy[1], 1.0, (1 - xy[0] - xy[1]) / xy[1]])

    d65, d50 = xyz_of((0.3127, 0.3290)), np.array([0.9642, 1.0, 0.8249])

    def m_d50(prim):
        P = np.array([xyz_of(p) for p in prim]).T
        M = P * np.linalg.solve(P, d65)
        A = np.linalg.inv(B) @ np.diag((B @ d50) / (B @ d65)) @ B
        return A @ M

    m_srgb = m_d50([(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)])
    m_adobe = m_d50([(0.64, 0.33), (0.21, 0.71), (0.15, 0.06)])
    gamma = 563 / 256
    curv = b"curv" + b"\0" * 4 + struct.pack(">I", 1) + struct.pack(">H", int(round(gamma * 256)))
    text = b"Adobe-like test"
    desc = (b"desc" + b"\0" * 4 + struct.pack(">I", len(text) + 1) + text + b"\0" + b"\0" * 8 + b"\0" * 70)
    tags = [(b"desc", desc), (b"cprt", b"text" + b"\0" * 4 + b"public domain\0"),
            (b"wtpt", _xyz(d65)), (b"rXYZ", _xyz(m_adobe[:, 0])), (b"gXYZ", _xyz(m_adobe[:, 1])),
            (b"bXYZ", _xyz(m_adobe[:, 2])), (b"rTRC", curv), (b"gTRC", curv), (b"bTRC", curv)]
    offset, body, entries, seen = 128 + 4 + 12 * len(tags), b"", [], {}
    for sig, data in tags:
        if data not in seen:
            seen[data] = (offset + len(body), len(data))
            body += data + b"\0" * (-len(data) % 4)
        entries.append(sig + struct.pack(">II", *seen[data]))
    head = bytearray(128)
    head[0:4] = struct.pack(">I", 128 + 4 + 12 * len(tags) + len(body))
    head[8:12] = struct.pack(">I", 0x02400000)
    head[12:20] = b"mntrRGB "
    head[20:24] = b"XYZ "
    head[24:36] = struct.pack(">6H", 2026, 1, 1, 0, 0, 0)
    head[36:40] = b"acsp"
    head[68:80] = b"".join(_s15(x) for x in d50)
    prof = bytes(head) + struct.pack(">I", len(tags)) + b"".join(entries) + body
    return prof, np.linalg.inv(m_adobe) @ m_srgb


def test_embedded_wide_gamut_profile_is_converted_to_srgb(tmp_path, photo):
    profile, T = _adobe_like_profile()
    srgb = arr(photo).astype(np.float64) / 255
    lin = _srgb_eotf(srgb) @ T.T
    enc = np.clip(np.round(np.power(np.clip(lin, 0, 1), 256 / 563) * 255), 0, 255).astype(np.uint8)
    # the same colours, but encoded as numbers in the wide-gamut space
    Image.fromarray(enc).save(tmp_path / "wide.png", icc_profile=profile)
    got = arr(load_image(tmp_path / "wide.png").image).astype(int)
    assert np.abs(got - arr(photo).astype(int)).max() <= 3
    # a loader that ignored the profile would be visibly off
    assert np.abs(enc.astype(int) - arr(photo).astype(int)).max() > 10


# ------------------------------------------------------------------ frames
def test_multiframe_gif_and_tiff(tmp_path):
    colours = [(250, 10, 10), (10, 250, 10), (10, 10, 250)]
    frames = [Image.new("RGB", (20, 10), c) for c in colours]
    frames[0].save(tmp_path / "m.gif", save_all=True, append_images=frames[1:], duration=50, loop=0)
    frames[0].save(tmp_path / "m.tif", save_all=True, append_images=frames[1:])
    for name in ("m.gif", "m.tif"):
        assert frame_count(tmp_path / name) == 3
        for i, c in enumerate(colours):
            li = load_image(tmp_path / name, frame=i)
            assert li.frame == i and li.frame_count == 3
            got = np.asarray(li.image.convert("RGB"))[5, 10].astype(int)
            assert np.abs(got - c).max() <= 4, (name, i, got)
        assert [f.frame for f in iter_frames(tmp_path / name)] == [0, 1, 2]
        with pytest.raises(ImageReadError):
            load_image(tmp_path / name, frame=3)
        with pytest.raises(ImageReadError):
            load_image(tmp_path / name, frame=-1)
    assert frame_count(tmp_path / "m.gif") == 3


def test_single_frame_counts(tmp_path, photo):
    save_image(photo, tmp_path / "a.png")
    assert frame_count(tmp_path / "a.png") == 1
    assert frame_count(DATA / "heic_o1.heic") == 1
    with pytest.raises(ImageReadError):
        load_image(tmp_path / "a.png", frame=1)


# ------------------------------------------------------------------ dpi
def test_dpi_is_written_and_read_back(tmp_path, photo):
    dpi = (300, 150)
    for ext in (".png", ".jpg", ".tif", ".bmp"):
        p = save_image(photo, tmp_path / f"d{ext}", dpi=dpi)
        got = load_image(p).dpi
        assert got is not None, ext
        assert abs(got[0] - 300) < 1.5 and abs(got[1] - 150) < 1.5, (ext, got)
    # independent: parse the bytes ourselves
    png = (tmp_path / "d.png").read_bytes()
    i = png.index(b"pHYs")
    xppm, yppm, unit = struct.unpack(">IIB", png[i + 4:i + 13])
    assert unit == 1 and round(xppm * 0.0254) == 300 and round(yppm * 0.0254) == 150
    bmp = (tmp_path / "d.bmp").read_bytes()
    xb, yb = struct.unpack("<ii", bmp[38:46])
    assert round(xb * 0.0254) == 300 and round(yb * 0.0254) == 150
    jpg = (tmp_path / "d.jpg").read_bytes()
    j = jpg.index(b"JFIF\x00")
    unit, xd, yd = struct.unpack(">BHH", jpg[j + 7:j + 12])
    assert unit == 1 and (xd, yd) == (300, 150)
    tifffile = pytest.importorskip("tifffile")
    with tifffile.TiffFile(tmp_path / "d.tif") as tf:
        tags = tf.pages[0].tags
        xr = tags["XResolution"].value
        assert abs(xr[0] / xr[1] - 300) < 0.01 and tags["ResolutionUnit"].value == 2


def test_missing_dpi_is_none(tmp_path, photo):
    save_image(photo, tmp_path / "n.png")
    assert load_image(tmp_path / "n.png").dpi is None


def test_tiff_pixels_match_when_read_by_tifffile(tmp_path, photo):
    tifffile = pytest.importorskip("tifffile")
    save_image(photo, tmp_path / "t.tif")
    assert np.array_equal(tifffile.imread(tmp_path / "t.tif"), arr(photo))


# ------------------------------------------------------------------ alpha flattening
def test_flatten_alpha_arithmetic():
    im = Image.new("RGBA", (3, 1))
    im.putpixel((0, 0), (10, 20, 30, 255))
    im.putpixel((1, 0), (10, 20, 30, 0))
    im.putpixel((2, 0), (200, 100, 0, 128))
    out = flatten_alpha(im, (255, 0, 100))
    assert out.mode == "RGB"
    assert out.getpixel((0, 0)) == (10, 20, 30)
    assert out.getpixel((1, 0)) == (255, 0, 100)
    exp = [(200 * 128 + 255 * 127) / 255, (100 * 128 + 0 * 127) / 255, (0 * 128 + 100 * 127) / 255]
    assert all(abs(a - b) <= 1 for a, b in zip(out.getpixel((2, 0)), exp))
    plain = Image.new("L", (2, 2), 77)
    assert flatten_alpha(plain).mode == "RGB" and flatten_alpha(plain).getpixel((0, 0)) == (77, 77, 77)


@pytest.mark.parametrize("ext", [".jpg", ".bmp"])
def test_alpha_is_flattened_for_formats_without_it(tmp_path, ext):
    im = Image.new("RGBA", (16, 16), (0, 0, 255, 255))
    im.paste((0, 0, 0, 0), (0, 0, 8, 16))             # left half fully transparent
    p = save_image(im, tmp_path / f"f{ext}", background=(255, 0, 0))
    got = load_image(p).image
    assert got.mode == "RGB"
    r, g, b = got.getpixel((3, 8))
    assert r > 240 and g < 15 and b < 15               # background red where transparent
    r, g, b = got.getpixel((12, 8))
    assert b > 240 and r < 15 and g < 15               # opaque blue untouched
    if ext == ".bmp":
        assert Image.open(p).mode == "RGB"


def test_alpha_kept_in_png_webp_avif_tiff_gif_ico(tmp_path):
    im = Image.new("RGBA", (32, 32), (255, 0, 0, 255))
    im.paste((0, 0, 0, 0), (0, 0, 16, 32))
    for ext in (".png", ".webp", ".avif", ".tif", ".gif", ".ico"):
        p = save_image(im, tmp_path / f"t{ext}", lossless=True)
        got = np.asarray(load_image(p).image)
        assert got.shape[-1] == 4, ext
        a = got[..., 3]
        assert a[16, 4] < 10 and a[16, got.shape[1] - 4] > 245, ext


# ------------------------------------------------------------------ PDF
def make_pdf(path: Path, pages: list[tuple[float, float]], extra: str = "") -> None:
    """A hand-written vector PDF. Page i is w x h points with a red rectangle
    covering its left half and a blue square (10 x 10 pt) in the top-right."""
    objs: list[bytes] = [b""] * (2 + 2 * len(pages))
    kids = []
    for i, (w, h) in enumerate(pages):
        content = (f"1 0 0 rg 0 0 {w / 2} {h} re f 0 0 1 rg {w - 10} {h - 10} 10 10 re f {extra}").encode()
        c_id, p_id = 3 + 2 * i, 4 + 2 * i
        objs[c_id - 1] = f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream"
        objs[p_id - 1] = (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] "
                          f"/Contents {c_id} 0 R /Resources << >> >>").encode()
        kids.append(f"{p_id} 0 R")
    objs[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objs[1] = f"<< /Type /Pages /Count {len(pages)} /Kids [{' '.join(kids)}] >>".encode()
    out = bytearray(b"%PDF-1.4\n")
    offs = []
    for n, b in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{n} 0 obj\n".encode() + b + b"\nendobj\n"
    x = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offs)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))


def test_pdf_page_rendered_at_dpi_with_expected_size_and_pixels(tmp_path):
    make_pdf(tmp_path / "p.pdf", [(612, 792), (200, 100)])          # US Letter and a small page
    li = load_image(tmp_path / "p.pdf", render_dpi=100)
    assert li.kind == "pdf" and li.format == "PDF" and li.frame_count == 2 and li.dpi == (100.0, 100.0)
    assert li.image.size == (850, 1100)                               # 8.5 in x 11 in at 100 dpi
    assert li.image.mode == "RGBA"                                    # background is transparent
    a = np.asarray(li.image)
    assert tuple(a[550, 100]) == (255, 0, 0, 255)                     # red half
    assert a[550, 700, 3] == 0                                        # empty right half: transparent
    assert tuple(a[5, 845]) == (0, 0, 255, 255)                       # blue square, top-right corner
    li2 = load_image(tmp_path / "p.pdf", frame=1, render_dpi=72)
    assert li2.image.size == (200, 100) and li2.frame == 1
    assert [f.image.size for f in iter_frames(tmp_path / "p.pdf", render_dpi=36)] == [(306, 396), (100, 50)]
    assert frame_count(tmp_path / "p.pdf") == 2
    assert render_pdf_page(tmp_path / "p.pdf", 1, dpi=144).size == (400, 200)
    with pytest.raises(ImageReadError):
        load_image(tmp_path / "p.pdf", frame=2)


def test_pdf_a4_size_matches_physical_size(tmp_path):
    make_pdf(tmp_path / "a4.pdf", [(595.276, 841.89)])               # A4: 210 x 297 mm
    im = render_pdf_page(tmp_path / "a4.pdf", dpi=300)
    assert im.size == (round(210 / 25.4 * 300), round(297 / 25.4 * 300))   # (2480, 3508)


def test_images_to_pdf_makes_pages_of_the_right_physical_size(tmp_path, photo):
    import pypdfium2 as pdfium

    b = photo.resize((300, 200))
    out = images_to_pdf([photo, b], tmp_path / "o.pdf", dpi=150)
    doc = pdfium.PdfDocument(str(out))
    try:
        assert len(doc) == 2
        w, h = doc[0].get_size()
        assert abs(w - 192 * 72 / 150) < 0.01 and abs(h - 128 * 72 / 150) < 0.01
        w, h = doc[1].get_size()
        assert abs(w - 144) < 0.01 and abs(h - 96) < 0.01             # 300x200 px at 150 dpi = 2 x 1.33 in
    finally:
        doc.close()
    # the pixels survive: rendering at the same dpi gives the picture back
    back = render_pdf_page(out, 0, dpi=150)
    assert back.size == photo.size
    assert psnr(arr(flatten_alpha(back)), arr(photo)) > 33   # pdfium resamples slightly
    assert load_image(out).frame_count == 2


def test_save_image_as_pdf_flattens_alpha(tmp_path):
    im = Image.new("RGBA", (30, 20), (0, 0, 0, 0))
    p = save_image(im, tmp_path / "t.pdf", dpi=72, background=(0, 255, 0))
    got = np.asarray(render_pdf_page(p, dpi=72).convert("RGB"))
    assert got.shape == (20, 30, 3) and tuple(got[10, 15]) == (0, 255, 0)
    with pytest.raises(ImageWriteError):
        images_to_pdf([], tmp_path / "none.pdf")


def test_password_protected_or_garbage_pdf_is_a_read_error(tmp_path):
    (tmp_path / "g.pdf").write_bytes(b"%PDF-1.4\nthis is not a pdf at all\n" * 5)
    with pytest.raises(ImageReadError):
        load_image(tmp_path / "g.pdf")
    with pytest.raises(ImageReadError):
        frame_count(tmp_path / "g.pdf")


# ------------------------------------------------------------------ SVG
def write_svg(path: Path, head: str, body: str = "") -> Path:
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" {head}>{body}</svg>', encoding="utf-8")
    return path


def test_svg_with_millimetre_size_renders_at_exact_pixels(tmp_path):
    p = write_svg(tmp_path / "mm.svg", 'width="25.4mm" height="12.7mm"',
                  '<rect width="12.7mm" height="12.7mm" fill="#ff0000"/>')
    im = render_svg(p, dpi=300)
    assert im.mode == "RGBA" and im.size == (300, 150)             # 1 in x 0.5 in at 300 dpi
    a = np.asarray(im)
    assert tuple(a[75, 50]) == (255, 0, 0, 255)
    assert a[75, 250, 3] == 0                                      # nothing drawn: transparent
    assert tuple(a[75, 149]) == (255, 0, 0, 255) and a[75, 151, 3] == 0   # edge at 12.7 mm = pixel 150
    li = load_image(p, render_dpi=300)
    assert li.kind == "svg" and li.format == "SVG" and li.dpi == (300.0, 300.0) and li.frame_count == 1
    assert li.image.size == (300, 150) and li.image.mode == "RGBA"


@pytest.mark.parametrize("head,dpi,size", [
    ('width="96" height="48"', 96, (96, 48)),                       # unitless user units: 96 px per inch
    ('width="96" height="48"', 192, (192, 96)),
    ('width="2in" height="1in"', 100, (200, 100)),
    ('width="72pt" height="36pt"', 300, (300, 150)),
    ('width="10cm" height="5cm"', 254, (1000, 500)),
    ('viewBox="0 0 200 100"', 96, (200, 100)),                     # viewBox only
    ('width="100" viewBox="0 0 200 100"', 96, (100, 50)),          # one side + aspect ratio
    ('width="21mm" height="29.7mm"', 300, (248, 351)),             # needs correct rounding, not 96-dpi first
])
def test_svg_physical_size_rules(tmp_path, head, dpi, size):
    p = write_svg(tmp_path / "s.svg", head, '<rect width="1" height="1" fill="black"/>')
    assert render_svg(p, dpi=dpi).size == size


def test_svg_content_is_scaled_with_the_page(tmp_path):
    # viewBox 0 0 10 10 stretched over 2 in x 2 in; a 5 x 5 square in the centre of the user space
    p = write_svg(tmp_path / "v.svg", 'width="2in" height="2in" viewBox="0 0 10 10"',
                  '<rect x="2.5" y="2.5" width="5" height="5" fill="#00ff00"/>')
    a = np.asarray(render_svg(p, dpi=100))
    assert a.shape == (200, 200, 4)
    assert tuple(a[100, 100]) == (0, 255, 0, 255) and a[10, 10, 3] == 0 and a[190, 190, 3] == 0
    ys, xs = np.nonzero(a[..., 3] == 255)
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (50, 149, 50, 149)


def test_svg_opaque_background_loads_as_rgb(tmp_path):
    p = write_svg(tmp_path / "bg.svg", 'width="20" height="10"',
                  '<rect width="20" height="10" fill="#102030"/>')
    li = load_image(p, render_dpi=96)
    assert li.image.mode == "RGB" and li.image.getpixel((5, 5)) == (16, 32, 48)


def test_invalid_svg_is_a_read_error(tmp_path):
    (tmp_path / "bad.svg").write_text("<svg><unclosed", encoding="utf-8")
    (tmp_path / "html.svg").write_text("<html><body/></html>", encoding="utf-8")
    for n in ("bad.svg", "html.svg"):
        with pytest.raises(ImageReadError):
            load_image(tmp_path / n)
    with pytest.raises(ImageReadError):
        load_image(write_svg(tmp_path / "ok.svg", 'width="10" height="10"'), frame=1)


# ------------------------------------------------------------------ errors and limits
def test_missing_empty_and_unsupported_files(tmp_path):
    with pytest.raises(ImageReadError, match="does not exist"):
        load_image(tmp_path / "nope.png")
    (tmp_path / "empty.png").write_bytes(b"")
    with pytest.raises(ImageReadError, match="empty"):
        load_image(tmp_path / "empty.png")
    (tmp_path / "x.xyz").write_bytes(b"hello")
    with pytest.raises(ImageReadError, match="not a supported"):
        load_image(tmp_path / "x.xyz")
    with pytest.raises(ImageReadError):
        frame_count(tmp_path / "x.xyz")
    with pytest.raises(ImageReadError):
        list(iter_frames(tmp_path / "x.xyz"))
    with pytest.raises(ImageReadError):
        load_image(tmp_path)                                         # a folder


@pytest.mark.parametrize("ext", [".png", ".jpg", ".bmp", ".gif", ".tif", ".webp", ".heic", ".avif", ".ico"])
def test_garbage_bytes_raise_read_error(tmp_path, ext):
    rng = np.random.default_rng(1)
    (tmp_path / f"g{ext}").write_bytes(rng.integers(0, 256, 2000, dtype=np.uint8).tobytes())
    with pytest.raises(ImageReadError):
        load_image(tmp_path / f"g{ext}")


@pytest.mark.parametrize("ext", [".png", ".jpg", ".tif", ".bmp", ".webp"])
def test_truncated_files_raise_read_error(tmp_path, ext):
    big = Image.fromarray(skdata.astronaut())                        # 512 x 512 photograph
    p = save_image(big, tmp_path / f"full{ext}", lossless=True)
    data = p.read_bytes()
    (tmp_path / f"cut{ext}").write_bytes(data[: len(data) // 2])
    with pytest.raises(ImageReadError) as info:
        load_image(tmp_path / f"cut{ext}")
    assert "Traceback" not in str(info.value) and len(str(info.value)) > 20


def test_truncated_heic_raises_read_error(tmp_path):
    data = (DATA / "heic_o1.heic").read_bytes()
    (tmp_path / "cut.heic").write_bytes(data[:3000])
    with pytest.raises(ImageReadError):
        load_image(tmp_path / "cut.heic")


def test_text_file_pretending_to_be_a_jpeg(tmp_path):
    (tmp_path / "t.jpg").write_text("just some words, not a picture", encoding="utf-8")
    with pytest.raises(ImageReadError):
        load_image(tmp_path / "t.jpg")


def test_max_pixels_guard(tmp_path, photo):
    save_image(photo, tmp_path / "a.png")                            # 192 x 128 = 24576 px
    assert load_image(tmp_path / "a.png", max_pixels=24576).image.size == (192, 128)
    with pytest.raises(ImageReadError, match="more than the limit"):
        load_image(tmp_path / "a.png", max_pixels=24575)
    with pytest.raises(ImageReadError):
        list(iter_frames(tmp_path / "a.png", max_pixels=100))
    make_pdf(tmp_path / "p.pdf", [(612, 792)])
    with pytest.raises(ImageReadError, match="more than the limit"):
        load_image(tmp_path / "p.pdf", render_dpi=300, max_pixels=1_000_000)
    assert load_image(tmp_path / "p.pdf", render_dpi=300, max_pixels=10_000_000).image.size == (2550, 3300)
    write_svg(tmp_path / "s.svg", 'width="10in" height="10in"')
    with pytest.raises(ImageReadError, match="more than the limit"):
        load_image(tmp_path / "s.svg", render_dpi=300, max_pixels=1_000_000)


def test_pillow_global_bomb_limit_is_restored(tmp_path, photo):
    before = Image.MAX_IMAGE_PIXELS
    save_image(photo, tmp_path / "a.png")
    load_image(tmp_path / "a.png")
    with pytest.raises(ImageReadError):
        load_image(tmp_path / "missing.png")
    assert Image.MAX_IMAGE_PIXELS == before


def test_image_larger_than_pillows_own_bomb_limit_loads_when_allowed(tmp_path):
    # 100 million pixels would trip Pillow's default error threshold (2 x 89M); here it is
    # merely under our max_pixels, so it must load. Built as a 1-bit-deep greyscale PNG to stay small.
    im = Image.new("1", (20000, 9000))                               # 180 M pixels
    p = tmp_path / "huge.png"
    im.save(p)
    li = load_image(p, max_pixels=200_000_000)
    assert li.image.size == (20000, 9000)
    with pytest.raises(ImageReadError):
        load_image(p, max_pixels=100_000_000)
