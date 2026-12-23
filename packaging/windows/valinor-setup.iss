; Valinor Windows Installer (Inno Setup 6)
; Installs per-user by default (%LOCALAPPDATA%\Valinor\app) so in-app self-updates
; never require UAC elevation. User config/profiles remain in %APPDATA%\Valinor\.

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#ifndef AppCommit
  #define AppCommit "main"
#endif
#ifndef StageDir
  #define StageDir "..\..\dist\stage-win"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist"
#endif

[Setup]
AppId={{8F6A4F7D-3C1A-4D2B-A96E-9B8312D5E410}
AppName=Valinor
AppVersion={#AppVersion}
AppVerName=Valinor ({#AppCommit})
AppPublisher=Valinor
AppPublisherURL=https://github.com/chaples55/valinor-llm
AppSupportURL=https://github.com/chaples55/valinor-llm/issues
DefaultDirName={localappdata}\Valinor\app
DefaultGroupName=Valinor
AllowNoIcons=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
DisableProgramGroupPage=yes
OutputDir={#OutputDir}
OutputBaseFilename=Valinor-Setup-win-x64
SetupIconFile=..\..\tools\valinor-launcher\valinor.ico
UninstallDisplayIcon={app}\valinor-launcher.exe
CloseApplications=yes
CloseApplicationsFilter=valinor-launcher.exe,llama-server.exe

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &Desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked
Name: "addpath";     Description: "Add Valinor binaries to your user PATH"; GroupDescription: "Command-line integration:"; Flags: unchecked

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Valinor Launcher"; Filename: "{app}\valinor-launcher.exe"; WorkingDir: "{app}"; Comment: "Launch Valinor AI Inference Server"
Name: "{autodesktop}\Valinor Launcher";  Filename: "{app}\valinor-launcher.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Registry]
; Optional user PATH addition
Root: HKCU; Subkey: "Environment"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}"; Tasks: addpath; Check: NeedsAddPath(ExpandConstant('{app}'))

[Run]
Filename: "{app}\valinor-launcher.exe"; Description: "Launch Valinor now"; Flags: nowait postinstall skipifsilent

[Code]
function NeedsAddPath(Param: string): boolean;
var
  OrigPath: string;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', OrigPath) then begin
    Result := True;
    exit;
  end;
  Result := Pos(';' + Uppercase(Param) + ';', ';' + Uppercase(OrigPath) + ';') = 0;
end;
