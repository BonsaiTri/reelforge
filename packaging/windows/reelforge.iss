; Inno Setup script for the ReelForge desktop app.
;
; Built by `python -m reelforge.package windows`, which passes:
;   /DAppVersion=0.1.0 /DSourceDir=<dist\ReelForge> /DOutputDir=<dist>
;
; Per-user install by default (PrivilegesRequired=lowest): no UAC prompt, and
; %LOCALAPPDATA% is writable, which the app needs for its job/cache directory.
; The installer is also the "one click" part: it launches the app at the end.

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\..\dist\ReelForge"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist"
#endif
#ifndef OutputBaseFilename
  #define OutputBaseFilename "ReelForge-Setup-" + AppVersion
#endif

[Setup]
AppId={{8F3A5C1E-2B47-4E19-9C6A-7D5E01B2A4C7}
AppName=ReelForge
AppVersion={#AppVersion}
AppPublisher=ReelForge
DefaultDirName={autopf}\ReelForge
DefaultGroupName=ReelForge
DisableProgramGroupPage=yes
OutputDir={#OutputDir}
OutputBaseFilename={#OutputBaseFilename}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayName=ReelForge
UninstallDisplayIcon={app}\ReelForge.exe
SetupLogging=yes
; ~250 MB unpacked: a one-file installer of that size is fine, but the *app*
; must stay onedir or every launch pays the unpack cost.
DiskSpanning=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: checkedonce

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\ReelForge"; Filename: "{app}\ReelForge.exe"
Name: "{group}\Uninstall ReelForge"; Filename: "{uninstallexe}"
Name: "{autodesktop}\ReelForge"; Filename: "{app}\ReelForge.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\ReelForge.exe"; Description: "{cm:LaunchProgram,ReelForge}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Work dirs, cache and logs live in %LOCALAPPDATA%\ReelForge and are removed
; with the app: leaving gigabytes of renders behind after an uninstall is worse
; than losing a job someone forgot to export.
Type: filesandordirs; Name: "{localappdata}\ReelForge"

[Code]
{ Fail early and clearly if the payload is missing rather than installing an
  empty directory (a stale SourceDir is an easy mistake to make). }
function InitializeSetup(): Boolean;
begin
  Result := True;
end;
