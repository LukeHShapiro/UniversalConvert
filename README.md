# UniversalConvert

A file conversion tool for images, documents and vector drawings. It can also
turn photos and line art into layered vector files for laser engraving.

Status: the conversion engine, the batch command, the desktop window and the
Windows installer all work on the PC they were built on.

## The desktop app

Drop files or folders on the window (or use Add files / Add folder), pick what
each should become, and press Convert. Choosing a "Laser" output opens the
engraving options with a live preview. Sizes are shown in inches; Settings
switches to millimetres.

## Building the installer

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build.ps1
```

This gets the three bundled models ready (`packaging\fetch_model.py`, see
below), freezes the app with PyInstaller and wraps it with Inno Setup 6 (which
must be installed). It needs the build extras:
`uv pip install -e ".[dev,build]"`. The result is
`dist\UniversalConvert-Setup-<version>.exe`, a few hundred MB, most of it the
models and their runtime.

To build without downloading the models, pass `-ModelSource` a folder that
holds any of the original files, and whatever is found there is used:

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -ModelSource C:\models
```

The folder may hold `edge_detection_dexined_2024sep.onnx`, `u2netp.onnx`,
`isnet-general-use.onnx`, `LICENSE-U2Net.txt` and `LICENSE-ISNet.txt`. Anything
missing is downloaded. `-ModelSource` can still be the single DexiNed file, as
before. Every model is checked against its expected SHA-256 and the build stops
if one is wrong. A model already prepared in `packaging\models` is not fetched
again.

It installs for the current user without an administrator prompt, and adds a
desktop icon, a Start-menu entry and an uninstaller. The installer is not
code-signed, so Windows shows an "unknown publisher" warning on other PCs.
The app needs the Microsoft Edge WebView2 Runtime, which is part of Windows 11
and most Windows 10 PCs; the installer says so if it is missing.

## Updates

The installed app keeps itself up to date from this repository's Releases on
GitHub. Each time it starts, and then once an hour while it stays open, it asks
GitHub for the latest release (never more than once in ten minutes). A newer
installer is downloaded in the background and checked against the SHA-256
published with the release. The next time the app is started the update is
installed first: the installer shows its own window with a progress bar, then
the app opens by itself. Nothing about the PC or the person is sent, only the
request for the latest release. Setting the environment variable
`UNIVERSALCONVERT_NO_UPDATE` to `1` switches this off.

To publish a version: commit, run `packaginguild.ps1`, then
`packagingelease.ps1`. That pushes the app folder to
`LukeHShapiro/UniversalConvert` and creates the release `v<version>` with the
installer and its `.sha256` file.

## Bundled models

The app carries three neural networks, all run on your own PC. They are
copied into the installed app's `models` folder, and their licences are in
`THIRD-PARTY-NOTICES.txt`.

| Model | What it does | Size | Licence |
|---|---|---|---|
| DexiNed (edge finder, OpenCV's published copy, `dexined_half.onnx`) | follows the outlines of objects | about 70 MB | MIT |
| U2-Net small, `u2netp` | finds the main subject (a small network) | 4.6 MB | Apache 2.0 |
| IS-Net general use, `isnet-general-use` | finds the main subject (a larger network) | 179 MB | Apache 2.0 |

## What converts to what

| From | To |
|---|---|
| JPEG, PNG, BMP, GIF, TIFF, WebP, HEIC, AVIF, ICO | PNG, JPEG, WebP, BMP, TIFF, GIF, AVIF, ICO, PDF, and SVG or DXF as engraving layers |
| PDF | one image per page in any image format, and SVG or DXF as engraving layers |
| SVG | any image format, PDF and DXF (geometry stays vector) |
| DXF | SVG and PDF (geometry stays vector), and any image format |

HEIC is read, not written.

## Batch command

Lengths always need a unit (`4in`, `100mm`); a bare number is refused.

```powershell
uconvert convert photo.heic --to jpeg
```

```powershell
uconvert convert C:\scans --recursive --to pdf -o C:\out
```

```powershell
uconvert convert drawing.dxf --to svg --dxf-unit in
```

```powershell
uconvert engrave portrait.jpg --width 4in
```

```powershell
uconvert engrave portrait.jpg --mode tone --width 4in --levels 6 --formats svg,dxf,pdf --preview
```

```powershell
uconvert engrave portrait.jpg --mode hatch --width 4in --levels 5
```

```powershell
uconvert engrave logo.png --mode outline --width 60mm
```

```powershell
uconvert card --mode tone --levels 6
```

`uconvert formats` lists every supported type. `uconvert info FILE` describes
one file. `--save-preset FILE` and `--preset FILE` store and reuse settings.

## Engraving output

* **Sketch** (`--mode sketch`, the default style): a soft pencil-like greyscale
  picture made from the bundled edge finder's own picture of the photo. It is
  written as one PNG at the page size, which the laser software engraves as an
  image. It has no layers, so speed and power are set for the whole picture.
* **Clean lines** (`--mode clean`): only the main subject
  of the picture, drawn as its outline, the outlines of its features and its
  main lines, with no shading. The app finds the subject with the two bundled
  subject-finder models. If neither can run, the whole picture is traced
  instead and the app says so.
* **Tone layers**: the picture is split into a chosen number of greys. Each
  grey becomes filled shapes in its own colour, lightest first, with black as
  the darkest. The lightest grey is bare material and is not in the file.
  A logo (flat artwork on a plain background) is recognised by looking at the
  picture and is split by how strongly each colour should burn instead of by
  brightness: dark colours, greens and blues and pure strong colours burn,
  while white, pale tints, greys and warm fills are left as bare material.
  With 2 greys that gives one black layer; with more greys, lighter layers
  hold the weaker colours. Its outlines are smoothed into clean curves, with
  real corners kept sharp. `--logo` and `--photo` on the command line override
  the guess. With more than 2 greys the large fills of a logo, such as its
  letters, are left empty while small light details keep their grey; the window
  has a "Keep letters empty" box for this and `--fill-letters` turns it off.
* **Hatch layers**: each grey becomes parallel lines, closer together where
  the picture is darker.
* **Outline**: edges of logos and line art as strokes, or the centre line of
  each stroke with `--centerline`.
* **Line drawing** (`--mode lines`): a photo as single-line strokes. The
  neural line finder (a small pretrained network, DexiNed) follows object
  outlines and ignores texture; the classic one is plain edge detection.
  Strong and fine strokes go on two layers. The neural finder uses the
  graphics card when there is one (a few seconds) and the processor otherwise.
* **Flat regions** (`--mode regions`): the picture is first divided into
  patches that follow its edges, then traced as tone layers.

Tone layers and flat regions smooth the picture in a way that keeps edges
sharp, choose the grey steps from the picture's own tones, and drop marks
thinner than 0.3 mm. `--smoothing blur --thresholds even --min-feature 0mm`
gives the earlier behaviour.

The colours are LightBurn's own layer colours, so each grey lands on its own
LightBurn layer; any software that separates work by colour will split them
the same way. A `.layers.txt` sheet beside each export lists every layer, its
colour and its darkness. **Speed and power are not in the files**: set them
per colour in the laser software. `uconvert card` makes a strip of swatches,
one per layer, for finding those values on scrap.

## Known limits

* Imported SVG fills are treated as even-odd; a self-overlapping shape drawn
  with the non-zero rule can fill differently after conversion.
* Text, embedded pictures and gradients in SVG, and text and dimensions in
  DXF, are not converted. The command says how many were skipped.
* A DXF that does not state its units is taken as millimetres unless
  `--dxf-unit` says otherwise.
* DXF has no dependable filled shape, so tone layers are written there as
  closed outlines for the laser software to fill.
* Smooth curves take several seconds on a large photo.
* Files have not yet been opened in LightBurn or xTool Creative Space.

## Development setup

The project folder sits under OneDrive, so the virtual environment lives
outside it (`greylayers` in these paths is the project's earlier working name):

```powershell
uv venv --python 3.12 L:\_scratch\greylayers\venv
```

```powershell
uv pip install --python L:\_scratch\greylayers\venv\Scripts\python.exe --link-mode=copy -e ".[dev]"
```

```powershell
L:\_scratch\greylayers\venv\Scripts\python.exe -m pytest --basetemp L:\_scratch\greylayers\pytest
```
