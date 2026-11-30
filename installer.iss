; Resub installer (Inno Setup 6). Per-user install, no admin rights needed.
#ifndef AppVer
  #define AppVer "0"
#endif

[Setup]
AppId={{B3D5F0A2-7E41-4C8B-9A61-2F7C5D1E8B34}
AppName=Resub
AppVersion={#AppVer}
AppPublisher=Elior
DefaultDirName={localappdata}\Programs\Resub
DefaultGroupName=Resub
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=dist
OutputBaseFilename=Resub-Setup
Compression=lzma2/fast
SolidCompression=no
WizardStyle=modern
CloseApplications=yes
RestartApplications=no
UninstallDisplayIcon={app}\Resub.exe
SetupLogging=yes
SetupIconFile=assets\icon.ico
WizardSmallImageFile=assets\icon_wizard.bmp

[Languages]
Name: "he"; MessagesFile: "compiler:Languages\Hebrew.isl"
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "dist\Resub\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Resub"; Filename: "{app}\Resub.exe"; AppUserModelID: "Elior.Resub"
Name: "{group}\{cm:UninstallProgram,Resub}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Resub"; Filename: "{app}\Resub.exe"; AppUserModelID: "Elior.Resub"; Tasks: desktopicon

[Run]
Filename: "{app}\Resub.exe"; Description: "{cm:LaunchProgram,Resub}"; Flags: nowait postinstall skipifsilent
; after a silent self-update the app is started again automatically
Filename: "{app}\Resub.exe"; Flags: nowait; Check: WizardSilent
