# Publishes a built UniversalConvert version as a GitHub Release.
#
#   powershell -ExecutionPolicy Bypass -File packaging\release.ps1
#
# Run packaging\build.ps1 first and commit your changes. This pushes the app
# folder (alone) to the public repository and attaches the installer and its
# checksum to a release tagged v<version>, which installed copies look for.
param(
    [string]$Version = "",
    [string]$Repo = "LukeHShapiro/UniversalConvert",
    [string]$Notes = ""
)
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$proj = Split-Path -Parent $here

function Stop-Release([string]$Message) {
    Write-Host "Stopped: $Message" -ForegroundColor Red
    exit 1
}

if (-not $Version) {
    $init = Get-Content (Join-Path $proj "src\universalconvert\__init__.py") -Raw
    if ($init -notmatch '__version__\s*=\s*"([^"]+)"') { Stop-Release "cannot find __version__ in __init__.py" }
    $Version = $Matches[1]
}
if (-not $Notes) { $Notes = "UniversalConvert $Version" }
Write-Host "Releasing UniversalConvert $Version to $Repo"

$exe = Join-Path $proj "dist\UniversalConvert-Setup-$Version.exe"
$sum = "$exe.sha256"
if (-not (Test-Path -LiteralPath $exe)) { Stop-Release "the installer was not found: $exe. Run packaging\build.ps1 first." }
if (-not (Test-Path -LiteralPath $sum)) { Stop-Release "the checksum file was not found: $sum. Run packaging\build.ps1 first." }

$expected = ((Get-Content -LiteralPath $sum -Raw).Trim() -split '\s+')[0].ToLower()
$actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $exe).Hash.ToLower()
if ($expected -ne $actual) { Stop-Release "the checksum file does not match the installer. Run packaging\build.ps1 again." }

$top = (& git -C $proj rev-parse --show-toplevel)
if ($LASTEXITCODE -ne 0) { Stop-Release "this is not inside a git repository" }
$top = "$top".Trim()

$dirty = (& git -C $top status --porcelain -- universalconvert)
if ($LASTEXITCODE -ne 0) { Stop-Release "git status failed" }
if ($dirty) { Stop-Release "there are uncommitted changes in universalconvert. Commit them first, then run this again." }

# The app folder alone, as its own history. No -b: that fails once the branch
# exists; the commit is taken from the output and the branch is moved to it.
$split = (& git -C $top subtree split --prefix=universalconvert)
if ($LASTEXITCODE -ne 0 -or -not $split) { Stop-Release "could not split the app folder out of the repository" }
$split = ("$split".Trim() -split '\s+')[-1]
if ($split -notmatch '^[0-9a-f]{40}$') { Stop-Release "git did not name a commit for the app folder" }
& git -C $top branch -f uc-publish $split
if ($LASTEXITCODE -ne 0) { Stop-Release "could not update the uc-publish branch" }

# GitHub's command-line tool supplies the sign-in for this one push.
& git -C $top -c credential.helper= -c "credential.helper=!gh auth git-credential" push "https://github.com/$Repo.git" "${split}:refs/heads/main"
if ($LASTEXITCODE -ne 0) { Stop-Release "pushing the code to GitHub failed" }

# The notes go through a file: Windows PowerShell 5.1 mangles double quotes and a
# trailing backslash when text is passed to a program as an argument.
$notesFile = Join-Path ([System.IO.Path]::GetTempPath()) ("uc-release-notes-" + [guid]::NewGuid().ToString("N") + ".txt")
[System.IO.File]::WriteAllText($notesFile, $Notes, (New-Object System.Text.UTF8Encoding($false)))
try {
    & gh release create "v$Version" $exe $sum --repo $Repo --title "UniversalConvert $Version" --notes-file $notesFile
    $ghExit = $LASTEXITCODE
} finally {
    Remove-Item -LiteralPath $notesFile -ErrorAction SilentlyContinue
}
if ($ghExit -ne 0) { Stop-Release "creating the GitHub release failed" }

Write-Host "Release: https://github.com/$Repo/releases/tag/v$Version"
