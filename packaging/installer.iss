; Inno Setup script for UniversalConvert.
; Compile through packaging/build.ps1, which passes SourceDir, OutputDir and
; AppVersion with /D.

#ifndef AppVersion
  #define AppVersion "0.3.3"
#endif
#ifndef SourceDir
  #error SourceDir must be passed with /DSourceDir=...
#endif
#ifndef OutputDir
  #define OutputDir "."
#endif
#define AppName "UniversalConvert"

[Setup]
AppId={{8B5C2B5E-7C1D-4F0B-9E57-5A2B6C1D9F31}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppName}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
DisableDirPage=auto
; Installs for the current user only, so no administrator prompt is needed.
PrivilegesRequired=lowest
OutputDir={#OutputDir}
OutputBaseFilename=UniversalConvert-Setup-{#AppVersion}
SetupIconFile=app.ico
UninstallDisplayIcon={app}\UniversalConvert.exe
UninstallDisplayName={#AppName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
; Two installers (two copies of the app both handing over) never run at once.
; NEVER RENAME: every installed copy of the app looks for exactly this name to
; know that an installer is running (update.SETUP_MUTEX). The same goes for the
; /RELAUNCH=1 switch and the installer's file name, which installed copies use.
SetupMutex=UniversalConvertSetupMutex
; Windows must not "restart applications" once the files are in place: that step
; holds the app's files for a moment, and the copy of the app opened by [Run]
; below could not load them. [Run] reopens the app instead.
RestartApplications=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\UniversalConvert.exe"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\UniversalConvert.exe"; Tasks: desktopicon

[Messages]
; Shown on the progress window while files are copied. During a silent update
; (the app starts the installer with /SILENT) this is the line the person sees.
StatusExtractFiles=Installing {#AppName}. This takes about a minute.

; The edge finder shipped under another name up to 0.3.0; remove the old copy (140 MB).
[InstallDelete]
Type: files; Name: "{app}\_internal\universalconvert\models\dexined_float.onnx"

[Run]
; --after-install tells the app that the installer opened it: it then waits for
; the installer to finish before it loads its files.
Filename: "{app}\UniversalConvert.exe"; Parameters: "--after-install"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent; Check: not RelaunchRequested
; After a self-update the app started this installer with /RELAUNCH=1: open the app again.
; The entry above is left out then, so the app is never started twice.
Filename: "{app}\UniversalConvert.exe"; Parameters: "--after-install"; Flags: nowait; Check: RelaunchRequested

[Code]
function RelaunchRequested: Boolean;
begin
  Result := ExpandConstant('{param:RELAUNCH|0}') = '1';
end;

function WebView2Installed: Boolean;
var
  Version: String;
begin
  Result := RegQueryStringValue(HKLM, 'SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', Version)
            and (Version <> '') and (Version <> '0.0.0.0');
  if not Result then
    Result := RegQueryStringValue(HKCU, 'Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', Version)
              and (Version <> '') and (Version <> '0.0.0.0');
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and (not WebView2Installed) then
    SuppressibleMsgBox(
      'UniversalConvert needs the Microsoft Edge WebView2 Runtime, which was not found on this PC.' + #13#10 + #13#10 +
      'It is part of Windows 11 and most Windows 10 PCs. Install it from Microsoft (search for "WebView2 Runtime download"), then start UniversalConvert.',
      mbInformation, MB_OK, IDOK);
end;
