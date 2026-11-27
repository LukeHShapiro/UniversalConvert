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

This downloads and converts the neural model (`packaging\fetch_model.py`;
pass `-ModelSource FILE` to use a copy you already have), freezes the app with
PyInstaller and wraps it with Inno Setup 6 (which must be installed). It needs
the build extras: `uv pip install -e ".[dev,build]"`. The result is
`dist\UniversalConvert-Setup-<version>.exe`, about 225 MB, most of it the
neural model and its runtime.
It installs for the current user without an administrator prompt, and adds a
desktop icon, a Start-menu entry and an uninstaller. The installer is not
code-signed, so Windows shows an "unknown publisher" warning on other PCs.
The app needs the Microsoft Edge WebView2 Runtime, which is part of Windows 11
and most Windows 10 PCs; the installer says so if it is missing.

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

* **Tone layers**: the picture is split into a chosen number of greys. Each
  grey becomes filled shapes in its own colour, lightest first, with black as
  the darkest. The lightest grey is bare material and is not in the file.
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
