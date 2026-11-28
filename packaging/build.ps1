# Builds the UniversalConvert installer.
#
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1
#
# Steps: draw the icon, collect third-party licences, freeze the app with
# PyInstaller (one folder), then wrap that folder with Inno Setup.
# Intermediate files go to -Work (kept outside OneDrive); the finished
# installer goes to <project>\dist.
param(
    [string]$Python = "L:\_scratch\greylayers\venv\Scripts\python.exe",
    [string]$Work = "L:\_scratch\greylayers\package",
    [string]$Iscc = "",
    # Where to find the models without downloading them: a folder holding any of
    # edge_detection_dexined_2024sep.onnx, u2netp.onnx, isnet-general-use.onnx
    # and the licence files LICENSE-U2Net.txt and LICENSE-ISNet.txt, or the
    # single DexiNed file. Anything not found there is downloaded; if empty,
    # everything is downloaded.
    [string]$ModelSource = "",
    [switch]$SkipInstaller,
    [switch]$SkipFreeze
)
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$proj = Split-Path -Parent $here

$init = Get-Content (Join-Path $proj "src\universalconvert\__init__.py") -Raw
if ($init -notmatch '__version__\s*=\s*"([^"]+)"') { throw "cannot find __version__" }
$version = $Matches[1]
Write-Host "UniversalConvert $version"

& $Python (Join-Path $here "make_icon.py") (Join-Path $here "app.ico")
if ($LASTEXITCODE -ne 0) { throw "icon step failed" }
$modelArgs = @((Join-Path $here "fetch_model.py"), (Join-Path $here "models"))
if ($ModelSource) {
    if (-not (Test-Path $ModelSource)) { throw "model source not found: $ModelSource" }
    if (Test-Path $ModelSource -PathType Container) {
        # A folder: any of the three models and their licences found in it are used.
        $modelArgs += @("--source-dir", $ModelSource)
    } else {
        # A single file (the original DexiNed download); models beside it are used too.
        $modelArgs += @("--source", $ModelSource, "--source-dir", (Split-Path -Parent (Resolve-Path $ModelSource)))
    }
}
& $Python @modelArgs
if ($LASTEXITCODE -ne 0) { throw "model step failed" }
& $Python (Join-Path $here "make_notices.py") (Join-Path $here "THIRD-PARTY-NOTICES.txt")
if ($LASTEXITCODE -ne 0) { throw "notices step failed" }

if (-not $SkipFreeze) {
# PyInstaller reports progress on stderr, which Windows PowerShell treats as an
# error when captured, so run it as a separate process with its output in a log.
New-Item -ItemType Directory -Force $Work | Out-Null
$log = Join-Path $Work "pyinstaller.log"
$spec = Join-Path $here "universalconvert.spec"
$pyiArgs = "-m PyInstaller `"$spec`" --noconfirm --log-level WARN --distpath `"$(Join-Path $Work 'dist')`" --workpath `"$(Join-Path $Work 'build')`""
$run = Start-Process -FilePath $Python -ArgumentList $pyiArgs -Wait -NoNewWindow -PassThru `
    -RedirectStandardOutput (Join-Path $Work "pyinstaller.out.log") -RedirectStandardError $log
if ($run.ExitCode -ne 0) { throw "PyInstaller failed; see $log" }
}
$frozen = Join-Path $Work "dist\UniversalConvert"
Write-Host "frozen app: $frozen"

if ($SkipInstaller) { return }

if (-not $Iscc) {
    $candidates = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe"),
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe"
    )
    $Iscc = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $Iscc) { throw "Inno Setup (ISCC.exe) was not found; install it or pass -Iscc" }

$out = Join-Path $proj "dist"
& $Iscc "/Q" "/DSourceDir=$frozen" "/DOutputDir=$out" "/DAppVersion=$version" (Join-Path $here "installer.iss")
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }
$setup = Join-Path $out "UniversalConvert-Setup-$version.exe"
Write-Host "installer: $setup"

# The checksum the installed app compares a downloaded update against.
$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $setup).Hash.ToLower()
$sumPath = "$setup.sha256"
[System.IO.File]::WriteAllText($sumPath, "$hash  $(Split-Path -Leaf $setup)`n", [System.Text.Encoding]::ASCII)
Write-Host "checksum: $sumPath"
