"""The batch command, driven through main() with real files."""

from __future__ import annotations

import json
from pathlib import Path

import ezdxf
import pypdfium2 as pdfium
import pytest
import skimage.data as skdata
from PIL import Image

from universalconvert import raster_io
from universalconvert.cli import main
from universalconvert.importers.dxf_in import read_dxf
from universalconvert.importers.svg_in import read_svg
from universalconvert.settings import EngraveSettings


@pytest.fixture(scope="module")
def pics(tmp_path_factory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("clipics")
    base = Image.fromarray(skdata.camera()).resize((128, 96), Image.Resampling.LANCZOS).convert("RGB")
    out = {"png": d / "cam.png", "jpg": d / "cam.jpg", "gif": d / "anim.gif", "pdf": d / "doc.pdf",
           "svg": d / "logo.svg", "dxf": d / "plate.dxf"}
    base.save(out["png"])
    base.save(out["jpg"])
    frames = [base.rotate(a) for a in (0, 45)]
    frames[0].save(out["gif"], save_all=True, append_images=frames[1:], duration=80)
    raster_io.images_to_pdf([base, base], out["pdf"], dpi=100.0)
    out["svg"].write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="30mm" height="20mm" viewBox="0 0 30 20">'
        '<rect x="2" y="2" width="26" height="16" fill="#000000"/></svg>', encoding="utf-8")
    doc = ezdxf.new("R2010")
    doc.units = 4
    doc.modelspace().add_lwpolyline([(0, 0), (30, 0), (30, 15), (0, 15)], close=True)
    doc.saveas(out["dxf"])
    return out


def run(capsys, *argv) -> tuple[int, str, str]:
    args = [str(a) for a in argv]
    # The engrave tests here are about the layered styles. With no --mode and
    # no preset the command makes a sketch picture instead (tested in
    # test_sketch.py), so those calls ask for clean lines by name.
    if args and args[0] == "engrave" and "--mode" not in args and "--preset" not in args:
        args[1:1] = ["--mode", "clean"]
    code = main(args)
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def wrote(out: str) -> list[Path]:
    return [Path(line[len("wrote "):]) for line in out.splitlines() if line.startswith("wrote ")]


# --------------------------------------------------------------------------
# convert
# --------------------------------------------------------------------------
def test_convert_one_file(capsys, pics, tmp_path):
    code, out, err = run(capsys, "convert", pics["png"], "--to", "bmp", "-o", tmp_path)
    assert code == 0 and err == ""
    files = wrote(out)
    assert files == [tmp_path / "cam.bmp"]
    with Image.open(files[0]) as im:
        assert im.size == (128, 96)


def test_convert_options_reach_the_converter(capsys, pics, tmp_path):
    code, out, _ = run(capsys, "convert", pics["jpg"], "--to", "png", "-o", tmp_path,
                       "--scale", "0.5", "--grey", "--dpi", "150")
    assert code == 0
    with Image.open(wrote(out)[0]) as im:
        assert im.size == (64, 48) and im.mode in ("L", "LA")
        assert im.info["dpi"] == pytest.approx((150.0, 150.0), abs=0.1)
    code, out, _ = run(capsys, "convert", pics["png"], "--to", "jpeg", "-o", tmp_path / "w", "--max-width", "32")
    assert Image.open(wrote(out)[0]).size == (32, 24)


def test_convert_all_frames_and_pdf_pages(capsys, pics, tmp_path):
    code, out, _ = run(capsys, "convert", pics["gif"], pics["pdf"], "--to", "png", "-o", tmp_path,
                       "--all-frames", "--dpi", "100")
    assert code == 0
    assert sorted(p.name for p in wrote(out)) == ["anim-001.png", "anim-002.png", "doc-001.png", "doc-002.png"]
    assert Image.open(tmp_path / "doc-001.png").size == (128, 96)


def test_convert_vector_sources(capsys, pics, tmp_path):
    code, out, err = run(capsys, "convert", pics["svg"], pics["dxf"], "--to", "pdf", "-o", tmp_path)
    assert code == 0, err
    sizes = {}
    for p in wrote(out):
        pdf = pdfium.PdfDocument(str(p))
        try:
            sizes[p.name] = tuple(round(v * 25.4 / 72, 1) for v in pdf[0].get_size())
        finally:
            pdf.close()
    assert sizes == {"logo.pdf": (30.0, 20.0), "plate.pdf": (30.0, 15.0)}


def test_convert_picture_to_svg_uses_preset(capsys, pics, tmp_path):
    preset = tmp_path / "p.json"
    s = EngraveSettings(mode="hatch")
    s.prep.width_mm = 30.0
    s.hatch.levels = 3
    s.hatch.resolution = 5
    s.save(preset)
    code, out, err = run(capsys, "convert", pics["png"], "--to", "svg", "-o", tmp_path / "o", "--preset", preset)
    assert code == 0, err
    doc = read_svg(wrote(out)[0])
    assert doc.width_mm == pytest.approx(30.0, abs=0.01)
    assert len(doc.non_empty_layers()) == 2 and all(l.mode == "line" for l in doc.layers)


def test_convert_batch_with_one_bad_file_still_converts_the_rest(capsys, pics, tmp_path):
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not an image")
    code, out, err = run(capsys, "convert", pics["png"], bad, pics["jpg"], tmp_path / "ghost.png",
                         "--to", "bmp", "-o", tmp_path / "o")
    assert code == 1
    assert sorted(p.name for p in wrote(out)) == ["cam (2).bmp", "cam.bmp"]
    assert (tmp_path / "o" / "cam.bmp").exists()
    lines = [l for l in err.splitlines() if l.startswith("error: ")]
    assert len(lines) == 2
    assert any("broken.png" in l for l in lines) and any("ghost.png" in l and "does not exist" in l for l in lines)
    assert "Traceback" not in err and "Traceback" not in out


def test_convert_wrong_pair_and_unsupported_file(capsys, pics, tmp_path):
    code, out, err = run(capsys, "convert", pics["png"], "--to", "png", "-o", tmp_path)
    assert code == 1 and "already a PNG" in err and out == ""
    txt = tmp_path / "n.txt"
    txt.write_text("hi")
    code, out, err = run(capsys, "convert", txt, "--to", "png")
    assert code == 1 and "n.txt" in err and "not a supported file type" in err
    code, out, err = run(capsys, "convert", pics["png"], "--to", "docx", "-o", tmp_path)
    assert code == 1 and "not a known output format" in err


def test_convert_folder_recursive_and_empty_folder(capsys, pics, tmp_path):
    src = tmp_path / "src"
    (src / "deep").mkdir(parents=True)
    (src / "a.png").write_bytes(pics["png"].read_bytes())
    (src / "deep" / "b.png").write_bytes(pics["png"].read_bytes())
    (src / "skip.txt").write_text("x")
    code, out, _ = run(capsys, "convert", src, "--to", "bmp", "-o", tmp_path / "flat")
    assert code == 0 and [p.name for p in wrote(out)] == ["a.bmp"]
    code, out, _ = run(capsys, "convert", src, "--to", "jpeg", "--recursive", "-o", tmp_path / "deep")
    assert code == 0 and sorted(p.name for p in wrote(out)) == ["a.jpg", "b.jpg"]
    empty = tmp_path / "empty"
    empty.mkdir()
    code, out, err = run(capsys, "convert", empty, "--to", "png")
    assert code == 1 and "no supported files" in err


def test_convert_overwrite_policies(capsys, pics, tmp_path):
    run(capsys, "convert", pics["png"], "--to", "bmp", "-o", tmp_path)
    code, out, _ = run(capsys, "convert", pics["png"], "--to", "bmp", "-o", tmp_path)
    assert wrote(out) == [tmp_path / "cam (2).bmp"]
    code, out, _ = run(capsys, "convert", pics["png"], "--to", "bmp", "-o", tmp_path, "--overwrite", "skip")
    assert code == 0 and wrote(out) == [] and "skipped" in out
    (tmp_path / "cam.bmp").write_bytes(b"old")
    code, out, _ = run(capsys, "convert", pics["png"], "--to", "bmp", "-o", tmp_path, "--overwrite", "overwrite")
    assert wrote(out) == [tmp_path / "cam.bmp"] and (tmp_path / "cam.bmp").read_bytes()[:2] == b"BM"


def test_convert_prints_warnings_as_notes(capsys, tmp_path):
    doc = ezdxf.new("R2010")
    doc.units = 0  # no units stated
    msp = doc.modelspace()
    msp.add_line((0, 0), (10, 0))
    msp.add_line((10, 0), (10, 5))
    msp.add_text("hello")
    src = tmp_path / "w.dxf"
    doc.saveas(src)
    code, out, _ = run(capsys, "convert", src, "--to", "svg", "-o", tmp_path / "o", "--dxf-unit", "cm")
    assert code == 0
    notes = [l for l in out.splitlines() if l.startswith("note: ")]
    assert any("1 TEXT object was not converted" in n for n in notes)
    assert any("centimetres were assumed" in n for n in notes)
    assert read_svg(wrote(out)[0]).width_mm == pytest.approx(100.0, abs=0.1)


def test_convert_bad_preset(capsys, pics, tmp_path):
    code, _, err = run(capsys, "convert", pics["png"], "--to", "svg", "--preset", tmp_path / "none.json")
    assert code == 1 and "preset file not found" in err
    bad = tmp_path / "bad.json"
    bad.write_text('{"mode": "tone", "colour": 3}')
    code, _, err = run(capsys, "convert", pics["png"], "--to", "svg", "--preset", bad)
    assert code == 1 and "unknown setting" in err and "colour" in err


# --------------------------------------------------------------------------
# lengths need units
# --------------------------------------------------------------------------
@pytest.mark.parametrize("flag", ["--width", "--height"])
@pytest.mark.parametrize("value", ["4", "100", "2.5", "0"])
def test_bare_number_length_is_rejected_with_advice(capsys, pics, tmp_path, flag, value):
    with pytest.raises(SystemExit) as e:
        main(["engrave", str(pics["png"]), flag, value, "-o", str(tmp_path)])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "no unit" in err and "add one" in err and flag in err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("value", ["4 furlongs", "mm", "-5mm", "0mm", "abc"])
def test_garbage_lengths_are_rejected(capsys, pics, tmp_path, value):
    with pytest.raises(SystemExit) as e:
        main(["engrave", str(pics["png"]), "--width", value])
    assert e.value.code == 2
    assert "--width" in capsys.readouterr().err


@pytest.mark.parametrize("text,mm", [("40mm", 40.0), ("4cm", 40.0), ("2in", 50.8), ("0.1m", 100.0), ("1.5 in", 38.1)])
def test_lengths_with_units_set_the_page(capsys, pics, tmp_path, text, mm):
    code, out, err = run(capsys, "engrave", pics["png"], "--width", text, "-o", tmp_path, "--no-sheet",
                         "--levels", "3")
    assert code == 0, err
    doc = read_svg(wrote(out)[0])
    assert doc.width_mm == pytest.approx(mm, abs=0.02)
    assert doc.height_mm == pytest.approx(mm * 96 / 128, abs=0.02)


def test_height_sets_page_too(capsys, pics, tmp_path):
    code, out, _ = run(capsys, "engrave", pics["png"], "--height", "30mm", "-o", tmp_path, "--no-sheet", "--levels", "3")
    assert code == 0
    doc = read_svg(wrote(out)[0])
    assert (doc.width_mm, doc.height_mm) == pytest.approx((40.0, 30.0), abs=0.02)


# --------------------------------------------------------------------------
# engrave
# --------------------------------------------------------------------------
def test_engrave_default_writes_svg_and_layer_sheet(capsys, pics, tmp_path):
    code, out, err = run(capsys, "engrave", pics["png"], "--width", "30mm", "-o", tmp_path, "--mode", "tone")
    assert code == 0 and err == ""
    names = sorted(p.name for p in wrote(out))
    assert names == ["cam.layers.txt", "cam.svg"]
    sheet = (tmp_path / "cam.layers.txt").read_text(encoding="utf-8")
    assert "Source: cam.png" in sheet and sheet.count("Tone ") == 5
    assert len(read_svg(tmp_path / "cam.svg").non_empty_layers()) == 5


def test_engrave_all_the_flags(capsys, pics, tmp_path):
    code, out, err = run(
        capsys, "engrave", pics["png"], "--width", "30mm", "-o", tmp_path, "--mode", "hatch", "--levels", "4",
        "--stacking", "cumulative", "--thresholds", "balanced", "--formats", "svg,dxf,pdf",
        "--split-layers", "--preview", "--invert",
    )
    assert code == 0, err
    names = sorted(p.name for p in wrote(out))
    expect = sorted(
        ["cam.svg", "cam.dxf", "cam.pdf", "cam.layers.txt", "cam.preview.png"]
        + [f"cam.layer{k:02d}.{e}" for k in (1, 2, 3) for e in ("svg", "dxf", "pdf")]
    )
    assert names == expect
    doc = read_svg(tmp_path / "cam.svg")
    assert len(doc.non_empty_layers()) == 3 and all(l.mode == "line" for l in doc.layers)
    assert read_dxf(tmp_path / "cam.dxf").width_mm == pytest.approx(30.0, abs=0.6)
    with Image.open(tmp_path / "cam.preview.png") as pv:
        assert pv.size == (300, 225)


def test_engrave_outline_and_centerline(capsys, pics, tmp_path):
    code, out, err = run(capsys, "engrave", pics["svg"], "--width", "30mm", "-o", tmp_path / "a", "--mode", "outline",
                         "--no-sheet")
    assert code == 0, err
    doc = read_svg(wrote(out)[0])
    assert len(doc.non_empty_layers()) == 1 and doc.non_empty_layers()[0].mode == "line"
    code, out, err = run(capsys, "engrave", pics["svg"], "--width", "30mm", "-o", tmp_path / "b", "--mode", "outline",
                         "--centerline")
    assert code == 0, err
    assert "Centre lines" in (tmp_path / "b" / "logo.layers.txt").read_text(encoding="utf-8")


def test_engrave_pdf_and_gif_inputs(capsys, pics, tmp_path):
    code, out, err = run(capsys, "engrave", pics["pdf"], pics["gif"], "--width", "25mm", "-o", tmp_path,
                         "--levels", "3", "--no-sheet")
    assert code == 0, err
    assert sorted(p.name for p in wrote(out)) == ["anim.svg", "doc.svg"]


def test_engrave_rejects_dxf_input_but_continues(capsys, pics, tmp_path):
    code, out, err = run(capsys, "engrave", pics["dxf"], pics["png"], "--width", "25mm", "-o", tmp_path,
                         "--levels", "3", "--no-sheet")
    assert code == 1
    assert "plate.dxf" in err and "not a picture that can be engraved" in err
    assert [p.name for p in wrote(out)] == ["cam.svg"]


def test_engrave_bad_settings(capsys, pics, tmp_path):
    code, out, err = run(capsys, "engrave", pics["png"], "--levels", "1", "-o", tmp_path)
    assert code == 1 and "levels" in err and out == "" and list(tmp_path.iterdir()) == []
    code, out, err = run(capsys, "engrave", pics["png"], "--formats", "eps", "-o", tmp_path)
    assert code == 1 and "eps" in err
    with pytest.raises(SystemExit) as e:
        main(["engrave", str(pics["png"]), "--mode", "carve"])
    assert e.value.code == 2


def test_engrave_overwrite_policy_flag(capsys, pics, tmp_path):
    args = ("engrave", pics["png"], "--width", "20mm", "-o", tmp_path, "--levels", "3", "--no-sheet")
    run(capsys, *args)
    code, out, _ = run(capsys, *args)
    assert [p.name for p in wrote(out)] == ["cam (2).svg"]
    code, out, _ = run(capsys, *args, "--overwrite", "skip")
    assert code == 0 and wrote(out) == [] and "skipped" in out
    code, out, _ = run(capsys, *args, "--overwrite", "overwrite")
    assert [p.name for p in wrote(out)] == ["cam.svg"]


def test_engrave_default_output_is_beside_the_input(capsys, pics, tmp_path):
    src = tmp_path / "here.png"
    src.write_bytes(pics["png"].read_bytes())
    code, out, _ = run(capsys, "engrave", src, "--width", "20mm", "--levels", "3", "--no-sheet")
    assert code == 0 and wrote(out) == [tmp_path / "here.svg"]


# --------------------------------------------------------------------------
# presets
# --------------------------------------------------------------------------
def test_save_preset_then_preset_reproduces_the_same_output(capsys, pics, tmp_path):
    preset = tmp_path / "mine.json"
    code, out, err = run(
        capsys, "engrave", pics["png"], "--width", "30mm", "--mode", "hatch", "--levels", "4",
        "--stacking", "cumulative", "--formats", "svg,dxf", "--invert", "-o", tmp_path / "first",
        "--save-preset", preset,
    )
    assert code == 0, err
    assert preset in wrote(out)
    saved = EngraveSettings.load(preset)
    assert saved.mode == "hatch" and saved.hatch.levels == 4 and saved.hatch.stacking == "cumulative"
    assert saved.prep.width_mm == pytest.approx(30.0) and saved.prep.invert and saved.export.formats == ["svg", "dxf"]
    data = json.loads(preset.read_text(encoding="utf-8"))
    assert data["mode"] == "hatch"
    code, out2, err2 = run(capsys, "engrave", pics["png"], "--preset", preset, "-o", tmp_path / "second")
    assert code == 0, err2
    for name in ("cam.svg", "cam.layers.txt"):
        assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes(), name
    # DXF files carry timestamps and GUIDs, so compare what they draw
    a, b = read_dxf(tmp_path / "first" / "cam.dxf"), read_dxf(tmp_path / "second" / "cam.dxf")
    assert [l.name for l in a.layers] == [l.name for l in b.layers]
    assert [len(l.subpaths) for l in a.layers] == [len(l.subpaths) for l in b.layers]
    assert a.bbox() == pytest.approx(b.bbox())


def test_flags_override_the_preset(capsys, pics, tmp_path):
    preset = tmp_path / "p.json"
    s = EngraveSettings(mode="hatch")
    s.prep.width_mm = 30.0
    s.save(preset)
    code, out, err = run(capsys, "engrave", pics["png"], "--preset", preset, "--mode", "tone", "--width", "20mm",
                         "--levels", "3", "-o", tmp_path / "o", "--no-sheet")
    assert code == 0, err
    doc = read_svg(wrote(out)[0])
    assert doc.width_mm == pytest.approx(20.0, abs=0.01) and doc.non_empty_layers()[0].mode == "fill"


def test_preset_errors(capsys, pics, tmp_path):
    code, _, err = run(capsys, "engrave", pics["png"], "--preset", tmp_path / "missing.json")
    assert code == 1 and "preset file not found" in err
    broken = tmp_path / "broken.json"
    broken.write_text("{ nope")
    code, _, err = run(capsys, "engrave", pics["png"], "--preset", broken)
    assert code == 1 and "not valid JSON" in err
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps({"tone": {"levels": 99}}))
    code, _, err = run(capsys, "engrave", pics["png"], "--preset", invalid)
    assert code == 1 and "levels" in err


# --------------------------------------------------------------------------
# card, formats, info
# --------------------------------------------------------------------------
def test_card_default_and_options(capsys, tmp_path):
    out_name = tmp_path / "card"
    code, out, err = run(capsys, "card", "-o", out_name, "--levels", "4", "--formats", "svg,dxf")
    assert code == 0, err
    assert sorted(p.name for p in wrote(out)) == ["card.dxf", "card.layers.txt", "card.svg"]
    doc = read_svg(tmp_path / "card.svg")
    assert len(doc.non_empty_layers()) == 4  # 3 swatches + labels
    assert "Labels" in (tmp_path / "card.layers.txt").read_text(encoding="utf-8")
    assert doc.layers[-1].mode == "line" and all(l.mode == "fill" for l in doc.layers[:-1])
    code, out, _ = run(capsys, "card", "-o", tmp_path / "h.svg", "--mode", "hatch")
    assert code == 0 and (tmp_path / "h.svg").exists()
    assert all(l.mode == "line" for l in read_svg(tmp_path / "h.svg").non_empty_layers())


def test_card_from_outline_preset_falls_back_to_tone(capsys, tmp_path):
    preset = tmp_path / "o.json"
    EngraveSettings(mode="outline").save(preset)
    code, out, err = run(capsys, "card", "-o", tmp_path / "c", "--preset", preset)
    assert code == 0, err
    assert read_svg(tmp_path / "c.svg").non_empty_layers()[0].mode == "fill"


def test_card_bad_levels(capsys, tmp_path):
    code, _, err = run(capsys, "card", "-o", tmp_path / "c", "--levels", "1")
    assert code == 1 and "levels" in err


def test_formats_lists_every_kind(capsys):
    code, out, _ = run(capsys, "formats")
    assert code == 0
    for word in ("image:", "pdf:", "svg:", "dxf:", ".png", ".heic", ".dxf"):
        assert word in out
    image_line = next(l for l in out.splitlines() if l.strip().startswith("image:") and "png," in l)
    assert "dxf" in image_line and "svg" in image_line


def test_info_for_each_kind(capsys, pics):
    code, out, _ = run(capsys, "info", pics["png"])
    assert code == 0 and "Size: 128 x 96 px" in out and "Kind: image" in out and "Frames: 1" in out
    converts = out.split("Converts to:")[1].split()
    assert "png," not in converts and "png" not in converts and "jpeg," in converts  # never its own format
    code, out, _ = run(capsys, "info", pics["gif"])
    assert "Frames: 2" in out
    code, out, _ = run(capsys, "info", pics["pdf"])
    assert "Pages: 2" in out and "Size: 32.5 x 24.4 mm" in out  # 128 x 96 px at 100 dpi
    code, out, _ = run(capsys, "info", pics["svg"])
    assert "Size: 30.0 x 20.0 mm" in out
    code, out, _ = run(capsys, "info", pics["dxf"])
    assert code == 0 and "Size: 30.0 x 15.0 mm" in out and "Layers: 1" in out


def test_info_errors(capsys, tmp_path):
    code, out, err = run(capsys, "info", tmp_path / "ghost.png")
    assert code == 1 and "does not exist" in err and out == ""
    odd = tmp_path / "x.txt"
    odd.write_text("x")
    code, _, err = run(capsys, "info", odd)
    assert code == 1 and "not a supported" in err


def test_usage_errors_exit_two(capsys):
    for argv in ([], ["convert"], ["convert", "x.png"], ["frobnicate"], ["convert", "x.png", "--to"]):
        with pytest.raises(SystemExit) as e:
            main(argv)
        assert e.value.code == 2
        assert capsys.readouterr().err  # argparse explained itself


def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    assert "engrave" in capsys.readouterr().out


# --------------------------------------------------------------------------
# the newer flags: smoothing, feature limit, local contrast, lines, regions
# --------------------------------------------------------------------------
def test_new_flags_reach_the_settings(capsys, pics, tmp_path):
    preset = tmp_path / "p.json"
    code, out, err = run(
        capsys, "engrave", pics["png"], "--width", "20mm", "-o", tmp_path / "o", "--no-sheet",
        "--mode", "regions", "--levels", "4", "--stacking", "cumulative", "--thresholds", "natural",
        "--smoothing", "blur", "--min-feature", "0.5mm", "--local-contrast", "0.4",
        "--detail", "0.7", "--line-engine", "classic", "--shadows", "0.2",
        "--region-size", "2mm", "--merge", "0.3", "--save-preset", preset,
    )
    assert code == 0, err
    s = EngraveSettings.load(preset)
    assert s.mode == "regions"
    assert s.prep.local_contrast == pytest.approx(0.4)
    assert (s.lines.detail, s.lines.engine, s.lines.shadows) == (0.7, "classic", 0.2)
    assert s.clean.detail == 0.7  # --detail also sets the clean style
    assert (s.regions.region_mm, s.regions.merge) == (pytest.approx(2.0), 0.3)
    # the band flags go to every band-based mode
    for part in (s.tone, s.hatch, s.regions):
        assert part.levels == 4 and part.stacking == "cumulative" and part.thresholds == "natural"
        assert part.smoothing == "blur" and part.min_feature_mm == pytest.approx(0.5)


def test_new_flag_units_and_zero(capsys, pics, tmp_path):
    preset = tmp_path / "p.json"
    for text, mm in (("0.2cm", 2.0), ("0mm", 0.0), ("0.01in", 0.254)):
        code, out, err = run(capsys, "engrave", pics["png"], "-o", tmp_path / "o", "--no-sheet", "--min-feature",
                             text, "--width", "10mm", "--levels", "2", "--save-preset", preset)
        assert code == 0, err
        assert EngraveSettings.load(preset).tone.min_feature_mm == pytest.approx(mm)


@pytest.mark.parametrize("flag", ["--min-feature", "--region-size"])
def test_new_length_flags_need_units(capsys, pics, tmp_path, flag):
    with pytest.raises(SystemExit) as e:
        main(["engrave", str(pics["png"]), flag, "0.3", "-o", str(tmp_path)])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "no unit" in err and "add one" in err and flag in err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("argv", [
    ["--min-feature", "-1mm"], ["--min-feature", "abc"], ["--region-size", "0mm"], ["--region-size", "-2mm"],
    ["--smoothing", "gauss"], ["--thresholds", "magic"], ["--line-engine", "quantum"], ["--mode", "paint"],
    ["--local-contrast", "lots"],
])
def test_new_flag_garbage_is_a_usage_error(capsys, pics, tmp_path, argv):
    with pytest.raises(SystemExit) as e:
        main(["engrave", str(pics["png"]), "-o", str(tmp_path), *argv])
    assert e.value.code == 2
    assert argv[0] in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("argv, word", [
    (["--local-contrast", "1.5"], "local_contrast"),
    (["--detail", "-0.1"], "detail"),
    (["--shadows", "1"], "shadows"),
    (["--merge", "2"], "merge"),
    (["--min-feature", "9mm"], "min_feature_mm"),
    (["--region-size", "0.05mm"], "region_mm"),
])
def test_new_flags_out_of_range_name_the_setting(capsys, pics, tmp_path, argv, word):
    code, out, err = run(capsys, "engrave", pics["png"], "-o", tmp_path, *argv)
    assert code == 1 and word in err and out == "" and list(tmp_path.iterdir()) == []


def test_default_preset_carries_the_new_defaults(capsys, pics, tmp_path):
    preset = tmp_path / "p.json"
    code, _, err = run(capsys, "engrave", pics["png"], "-o", tmp_path / "o", "--width", "10mm", "--levels", "2",
                       "--save-preset", preset)
    assert code == 0, err
    s = EngraveSettings.load(preset)
    assert (s.tone.smoothing, s.tone.thresholds, s.tone.min_feature_mm) == ("edge", "natural", 0.3)
    assert (s.lines.engine, s.lines.two_layers, s.regions.region_mm) == ("auto", True, 1.5)


def test_thresholds_even_flag_changes_the_tones_in_the_sheet(capsys, pics, tmp_path):
    code, _, err = run(capsys, "engrave", pics["png"], "--width", "30mm", "-o", tmp_path / "even", "--mode", "tone", "--levels", "3",
                       "--thresholds", "even", "--smoothing", "blur", "--min-feature", "0mm")
    assert code == 0, err
    sheet = (tmp_path / "even" / "cam.layers.txt").read_text(encoding="utf-8")
    assert "83%" in sheet and "50%" in sheet  # tones 1/6 and 1/2
    code, _, err = run(capsys, "engrave", pics["png"], "--width", "30mm", "-o", tmp_path / "nat", "--mode", "tone", "--levels", "3",
                       "--thresholds", "natural")
    assert code == 0, err
    natural = (tmp_path / "nat" / "cam.layers.txt").read_text(encoding="utf-8")
    assert "83%" not in natural
    assert (tmp_path / "even" / "cam.svg").read_bytes() != (tmp_path / "nat" / "cam.svg").read_bytes()


def test_engrave_regions_mode(capsys, pics, tmp_path):
    code, out, err = run(capsys, "engrave", pics["png"], "--width", "40mm", "-o", tmp_path, "--mode", "regions",
                         "--levels", "4", "--region-size", "4mm", "--merge", "0.6", "--formats", "svg,pdf")
    assert code == 0 and err == "", err
    assert sorted(p.name for p in wrote(out)) == ["cam.layers.txt", "cam.pdf", "cam.svg"]
    doc = read_svg(tmp_path / "cam.svg")
    assert len(doc.non_empty_layers()) == 3 and all(l.mode == "fill" for l in doc.layers)
    fine = tmp_path / "fine"
    run(capsys, "engrave", pics["png"], "--width", "40mm", "-o", fine, "--mode", "regions", "--levels", "4",
        "--region-size", "0.8mm", "--merge", "0")
    assert read_svg(fine / "cam.svg").node_count > doc.node_count


def test_engrave_lines_mode(capsys, pics, tmp_path):
    code, out, err = run(capsys, "engrave", pics["png"], "--width", "40mm", "-o", tmp_path, "--mode", "lines",
                         "--line-engine", "classic", "--detail", "0.8", "--shadows", "0.2", "--preview")
    assert code == 0 and err == "", err
    assert {p.name for p in wrote(out)} == {"cam.svg", "cam.layers.txt", "cam.preview.png"}
    doc = read_svg(tmp_path / "cam.svg")
    kinds = [l.mode for l in doc.non_empty_layers()]
    assert "line" in kinds and "fill" in kinds  # strokes, plus the shadows asked for
    colours = [l.color for l in doc.layers]
    assert len(set(colours)) == len(colours)
    sheet = (tmp_path / "cam.layers.txt").read_text(encoding="utf-8")
    assert "Line" in sheet and "Fill" in sheet
    # less detail draws less
    less = tmp_path / "less"
    run(capsys, "engrave", pics["png"], "--width", "40mm", "-o", less, "--mode", "lines", "--line-engine", "classic",
        "--detail", "0.0", "--no-sheet")
    more = tmp_path / "more"
    run(capsys, "engrave", pics["png"], "--width", "40mm", "-o", more, "--mode", "lines", "--line-engine", "classic",
        "--detail", "1.0", "--no-sheet")
    assert read_svg(less / "cam.svg").node_count < read_svg(more / "cam.svg").node_count


def test_engrave_local_contrast_and_feature_flags_change_the_output(capsys, pics, tmp_path):
    base = ("engrave", pics["png"], "--width", "30mm", "--mode", "tone", "--levels", "4", "--no-sheet")
    run(capsys, *base, "-o", tmp_path / "a")
    run(capsys, *base, "-o", tmp_path / "b", "--local-contrast", "1")
    run(capsys, *base, "-o", tmp_path / "c", "--min-feature", "1.5mm")
    a, b, c = (tmp_path / x / "cam.svg" for x in "abc")
    assert a.read_bytes() != b.read_bytes() and a.read_bytes() != c.read_bytes()
    # a wider minimum feature can only remove detail
    assert read_svg(c).node_count < read_svg(a).node_count


@pytest.mark.parametrize("mode", ["tone", "hatch", "regions"])
def test_engrave_outline_regions_flag_adds_the_outlines_layer(capsys, pics, tmp_path, mode):
    base = ["engrave", pics["png"], "--width", "40mm", "--mode", mode, "--levels", "4", "--formats", "svg"]
    code, out, err = run(capsys, *base, "-o", tmp_path / "off")
    assert code == 0 and err == "", err
    off = read_svg(tmp_path / "off" / "cam.svg")
    code, out, err = run(capsys, *base, "--outline-regions", "-o", tmp_path / "on")
    assert code == 0 and err == "", err
    on = read_svg(tmp_path / "on" / "cam.svg")
    assert len(on.non_empty_layers()) == len(off.non_empty_layers()) + 1
    assert on.non_empty_layers()[-1].mode == "line"
    sheet = (tmp_path / "on" / "cam.layers.txt").read_text(encoding="utf-8")
    assert "Outlines" in sheet and "Outlines" not in (tmp_path / "off" / "cam.layers.txt").read_text(encoding="utf-8")


def test_engrave_outline_regions_flag_is_saved_in_the_preset_for_every_band_style(capsys, pics, tmp_path):
    preset = tmp_path / "p.json"
    code, out, err = run(capsys, "engrave", pics["png"], "--width", "30mm", "-o", tmp_path, "--outline-regions",
                         "--save-preset", preset)
    assert code == 0, err
    saved = EngraveSettings.load(preset)
    assert saved.tone.outline and saved.hatch.outline and saved.regions.outline
    assert not EngraveSettings().tone.outline


# --------------------------------------------------------------------------
# clean lines: the default style
# --------------------------------------------------------------------------
CLEAN_MODELS = Path(r"L:\_scratch\greylayers\models\all")


@pytest.fixture
def models(monkeypatch):
    """The subject-finder and edge-finder models, or skip."""
    from universalconvert import neural, subject

    missing = [n for n in (neural.MODEL_FILE, subject.MODEL_FILE) if not (CLEAN_MODELS / n).is_file()]
    if missing:
        pytest.skip(f"model file(s) {', '.join(missing)} not found in {CLEAN_MODELS}")
    monkeypatch.setenv(neural.MODELS_ENV, str(CLEAN_MODELS))
    neural._clear_cache()
    subject._reset()
    yield
    neural._clear_cache()
    subject._reset()


def test_engrave_in_clean_mode_draws_line_layers(capsys, pics, tmp_path, models):
    preset = tmp_path / "p.json"
    code, out, err = run(capsys, "engrave", pics["png"], "--width", "30mm", "-o", tmp_path / "o",
                         "--save-preset", preset)
    assert code == 0 and err == "", err
    assert EngraveSettings.load(preset).mode == "clean"
    sheet = (tmp_path / "o" / "cam.layers.txt").read_text(encoding="utf-8")
    assert "Outline" in sheet and "Tone " not in sheet
    doc = read_svg(tmp_path / "o" / "cam.svg")
    assert doc.non_empty_layers() and all(l.mode == "line" for l in doc.non_empty_layers())
    assert len(doc.non_empty_layers()) <= 3
    # the sheet lists line layers without a darkness figure
    rows = [ln for ln in sheet.splitlines() if ln[:2].isdigit()]
    assert rows and all(" Line " in ln for ln in rows)


def test_convert_picture_to_svg_gives_the_clean_trace(capsys, pics, tmp_path, models):
    code, out, err = run(capsys, "convert", pics["png"], "--to", "svg", "-o", tmp_path / "o")
    assert code == 0, err
    doc = read_svg(wrote(out)[0])
    layers = doc.non_empty_layers()
    assert layers and all(l.mode == "line" for l in layers)
    assert any(l.color == (0, 0, 0) for l in layers)  # the outline is the black layer


def test_a_preset_keeps_its_own_mode_and_the_mode_flag_overrides_it(capsys, pics, tmp_path, models):
    preset = tmp_path / "p.json"
    s = EngraveSettings(mode="tone")
    s.tone.levels = 3
    s.save(preset)
    code, _, err = run(capsys, "engrave", pics["png"], "--width", "30mm", "-o", tmp_path / "t", "--preset", preset)
    assert code == 0, err
    assert "Tone " in (tmp_path / "t" / "cam.layers.txt").read_text(encoding="utf-8")
    code, _, err = run(capsys, "engrave", pics["png"], "--width", "30mm", "-o", tmp_path / "c", "--preset", preset,
                       "--mode", "clean")
    assert code == 0, err
    assert "Tone " not in (tmp_path / "c" / "cam.layers.txt").read_text(encoding="utf-8")


def test_clean_flags_reach_the_settings(capsys, pics, tmp_path):
    saved = tmp_path / "p.json"
    code, _, err = run(capsys, "engrave", pics["png"], "--width", "20mm", "-o", tmp_path / "o", "--no-sheet",
                       "--mode", "clean", "--whole-picture", "--fill-features", "--no-outline", "--keep-doubles",
                       "--no-straighten", "--detail", "0.6", "--save-preset", saved)
    assert code == 0, err
    c = EngraveSettings.load(saved).clean
    assert (c.subject_only, c.fill_features, c.outline) == (False, True, False)
    assert (c.merge_doubles_mm, c.straighten_mm, c.detail) == (0.0, 0.0, 0.6)
    # without the flags the defaults stay
    code, _, err = run(capsys, "engrave", pics["png"], "--width", "20mm", "-o", tmp_path / "o2", "--no-sheet",
                       "--mode", "clean", "--whole-picture", "--save-preset", saved)
    assert code == 0, err
    c = EngraveSettings.load(saved).clean
    assert (c.subject_only, c.fill_features, c.outline, c.straighten_mm) == (False, False, True, 0.45)
    assert c.merge_doubles_mm == 0.9 and c.detail == 0.3


def test_whole_picture_gives_no_outline_layer(capsys, pics, tmp_path, models):
    code, _, err = run(capsys, "engrave", pics["png"], "--width", "30mm", "-o", tmp_path / "w", "--whole-picture")
    assert code == 0 and err == "", err
    assert "Outline" not in (tmp_path / "w" / "cam.layers.txt").read_text(encoding="utf-8")


def test_fill_features_makes_a_fill_layer_in_the_file(capsys, pics, tmp_path, models):
    code, _, err = run(capsys, "engrave", pics["png"], "--width", "30mm", "-o", tmp_path / "f", "--fill-features",
                       "--whole-picture")
    assert code == 0, err
    sheet = (tmp_path / "f" / "cam.layers.txt").read_text(encoding="utf-8")
    row = next(ln for ln in sheet.splitlines() if "Features" in ln)
    assert " Fill " in row and "92%" in row


def test_a_missing_subject_model_is_a_note_not_a_failure(capsys, pics, tmp_path, monkeypatch):
    from universalconvert import neural, subject

    monkeypatch.setenv(neural.MODELS_ENV, str(tmp_path / "empty"))
    if subject.model_path() is not None:
        pytest.skip("a subject model is installed in the package's own models folder")
    subject._reset()
    code, out, err = run(capsys, "engrave", pics["png"], "--width", "20mm", "-o", tmp_path / "o")
    assert code == 0 and err == "", err
    notes = [ln for ln in out.splitlines() if ln.startswith("note: cam.png:")]
    assert len(notes) == 1 and subject.MODEL_FILE in notes[0] and "whole picture" in notes[0]
    # asking for the whole picture on purpose is not worth a note
    code, out, err = run(capsys, "engrave", pics["png"], "--width", "20mm", "-o", tmp_path / "w", "--whole-picture")
    assert code == 0 and not [ln for ln in out.splitlines() if ln.startswith("note:")]


def test_card_from_a_clean_preset_falls_back_to_tone(capsys, tmp_path):
    preset = tmp_path / "c.json"
    EngraveSettings(mode="clean").save(preset)
    code, out, err = run(capsys, "card", "-o", tmp_path / "c", "--preset", preset)
    assert code == 0, err
    assert read_svg(tmp_path / "c.svg").non_empty_layers()[0].mode == "fill"


def test_fill_letters_flag_turns_the_keep_letters_empty_option_off(capsys, pics, tmp_path):
    from universalconvert import cli

    assert "--fill-letters" in cli.__doc__
    kept, filled = tmp_path / "kept.json", tmp_path / "filled.json"
    code, out, err = run(capsys, "engrave", pics["png"], "--mode", "tone", "--width", "30mm", "-o", tmp_path / "a",
                         "--no-sheet", "--save-preset", kept)
    assert code == 0, err
    code, out, err = run(capsys, "engrave", pics["png"], "--mode", "tone", "--width", "30mm", "-o", tmp_path / "b",
                         "--no-sheet", "--fill-letters", "--save-preset", filled)
    assert code == 0, err
    assert EngraveSettings.load(kept).tone.keep_letters_empty is True
    assert EngraveSettings.load(filled).tone.keep_letters_empty is False
    # it also overrides a preset that keeps them empty
    code, out, err = run(capsys, "engrave", pics["png"], "--preset", kept, "--fill-letters", "-o", tmp_path / "c",
                         "--no-sheet", "--save-preset", tmp_path / "again.json")
    assert code == 0, err
    assert EngraveSettings.load(tmp_path / "again.json").tone.keep_letters_empty is False
