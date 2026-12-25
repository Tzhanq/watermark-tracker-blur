; 视频水印跟踪区域模糊 64 位安装包（Inno Setup）
; 编译：ISCC /DMyAppVersion=2.7.5 /DPkgDir=<便携包目录> installer.iss
; 只出 64 位：识别依赖 onnxruntime、OpenCV 均无 Windows 32 位版，32 位装上也用不了。
#ifndef MyAppVersion
  #define MyAppVersion "2.7.5"
#endif
#ifndef PkgDir
  #define PkgDir "视频水印跟踪区域模糊-v2便携包"
#endif

[Setup]
AppId={{8F3A2C41-6D5E-4B7A-9C21-5E0A7D3B2F10}
AppName=视频水印跟踪区域模糊
AppVersion={#MyAppVersion}
AppPublisher=Tzhanq
AppPublisherURL=https://github.com/Tzhanq/watermark-tracker-blur
AppSupportURL=https://github.com/Tzhanq/watermark-tracker-blur/issues
DefaultDirName={localappdata}\Programs\视频水印跟踪区域模糊
DefaultGroupName=视频水印跟踪区域模糊
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
SetupIconFile=assets\app.ico
UninstallDisplayIcon={app}\视频水印跟踪区域模糊.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
OutputDir=.
OutputBaseFilename=watermark-tracker-blur-v{#MyAppVersion}-setup-x64

[Languages]
Name: "chinesesimplified"; MessagesFile: "ChineseSimplified.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; GroupDescription: "快捷方式："

[Files]
Source: "{#PkgDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\视频水印跟踪区域模糊"; Filename: "{app}\视频水印跟踪区域模糊.exe"; IconFilename: "{app}\视频水印跟踪区域模糊.exe"
Name: "{autodesktop}\视频水印跟踪区域模糊"; Filename: "{app}\视频水印跟踪区域模糊.exe"; IconFilename: "{app}\视频水印跟踪区域模糊.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\视频水印跟踪区域模糊.exe"; Description: "立即运行视频水印跟踪区域模糊"; Flags: nowait postinstall skipifsilent
