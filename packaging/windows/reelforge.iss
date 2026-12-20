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
CloseApplications=no
RestartApplications=no
ExtraDiskSpaceRequired=104857600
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

; No UninstallDelete: only remove installer-owned files and shortcuts.
[Code]
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Probe: String;
  DataDir: String;
  Exe: String;
  Handle: TFileStream;
begin
  Result := '';
  Exe := ExpandConstant('{app}\ReelForge.exe');
  if FileExists(Exe) then begin
    try
      Handle := TFileStream.Create(Exe, fmOpenReadWrite or fmShareExclusive);
      Handle.Free;
    except
      Result := 'Stop ReelForge in the dashboard before updating. Check folder permissions and retry.';
      exit;
    end;
  end;
  DataDir := ExpandConstant('{localappdata}\ReelForge');
  if not ForceDirectories(DataDir) then begin
    Result := 'Cannot create the per-user ReelForge data folder.';
    exit;
  end;
  Probe := DataDir + '\.setup-' + IntToStr(Random(1000000000));
  if not CreateDir(Probe) then
    Result := 'Cannot write ReelForge app data. Check disk space and permissions.'
  else
    RemoveDir(Probe);
end;
