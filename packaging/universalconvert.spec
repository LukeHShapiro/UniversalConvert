# PyInstaller build description: one folder holding the desktop app
# (UniversalConvert.exe) and the batch command (uconvert.exe) with shared
# libraries.  Run through packaging/build.ps1.
import os

from PyInstaller.utils.hooks import collect_all, collect_data_files

HERE = os.path.abspath(SPECPATH)

datas, binaries, hiddenimports = [], [], []
# Packages whose native libraries or data files PyInstaller does not find on
# its own.
for pkg in ("pypdfium2", "pypdfium2_raw", "pi_heif", "resvg_py", "ezdxf", "onnxruntime"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h
datas += collect_data_files("universalconvert", includes=["app/static/*"])
# The bundled models and their licences, prepared by fetch_model.py: the
# neural edge finder (DexiNed) and the two subject finders (U2-Net small and
# IS-Net). Without the edge finder the app offers only the classic line
# finder; without the subject finders it cannot pick out the main subject.
for name in (
    "dexined_float.onnx", "LICENSE-DexiNed.txt",
    "u2netp.onnx", "LICENSE-U2Net.txt",
    "isnet-general-use.onnx", "LICENSE-ISNet.txt",
):
    model_file = os.path.join(HERE, "models", name)
    if os.path.exists(model_file):
        datas.append((model_file, os.path.join("universalconvert", "models")))
notices = os.path.join(HERE, "THIRD-PARTY-NOTICES.txt")
if os.path.exists(notices):
    datas.append((notices, "."))

EXCLUDES = ["tkinter", "matplotlib", "pytest", "IPython", "PyQt5", "PyQt6", "PySide2", "PySide6"]
ICON = os.path.join(HERE, "app.ico")


def analysis(script):
    return Analysis(
        [os.path.join(HERE, script)],
        pathex=[],
        binaries=binaries,
        datas=datas,
        hiddenimports=hiddenimports,
        excludes=EXCLUDES,
        noarchive=False,
    )


a_app = analysis("launch_app.py")
a_cli = analysis("launch_cli.py")

exe_app = EXE(
    PYZ(a_app.pure),
    a_app.scripts,
    [],
    exclude_binaries=True,
    name="UniversalConvert",
    console=False,
    icon=ICON,
    upx=False,
)
exe_cli = EXE(
    PYZ(a_cli.pure),
    a_cli.scripts,
    [],
    exclude_binaries=True,
    name="uconvert",
    console=True,
    icon=ICON,
    upx=False,
)
coll = COLLECT(
    exe_app,
    a_app.binaries,
    a_app.datas,
    exe_cli,
    a_cli.binaries,
    a_cli.datas,
    upx=False,
    name="UniversalConvert",
)
