# Set up (or update) the Windows meeting body. Run as the user "anima" (an administrator) over ssh, from a copy of
# deploy/meeting/windows/ in the VM:
#   powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1
# Safe to run repeatedly (installs only what is missing; always copies body.py and restarts the helper).
#   Audio: VB-Audio Virtual Cable and VB-Audio Hi-Fi Cable (two virtual cables, donationware from vb-audio.com)
#          Zoom speaker → Hi-Fi Cable Input → meeting-page mic Hi-Fi Cable Output
#          meeting-page voice → CABLE Input → Zoom mic CABLE Output
#   Camera: OBS Studio's virtual camera (fed by the helper with pyvirtualcam; OBS itself does not run)
#   Zoom, Google Chrome, Python (+ uiautomation, pycaw, pyvirtualcam, websockets, Pillow, numpy, psutil)
#   Helper: scheduled task AnimaMeetingControl (at logon of anima, in the desktop session; 127.0.0.1:18510)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonVersion = '3.13.17'
$Python = "$env:ProgramFiles\Python313\python.exe"
$Share = "$env:USERPROFILE\.local\share\anima-meeting"
$Bin = "$env:USERPROFILE\.local\bin"
$Conf = "$env:USERPROFILE\.config\anima-meeting"
$State = "$env:USERPROFILE\.local\state\anima-meeting"
$Dl = "$env:TEMP\anima-meeting-setup"
New-Item -ItemType Directory -Force -Path $Share, $Bin, $Conf, $State, $Dl | Out-Null

function Get-File([string]$Url, [string]$Name) {
    $out = Join-Path $Dl $Name
    if (-not (Test-Path $out)) {
        Write-Host "download $Name"
        Invoke-WebRequest -UseBasicParsing -TimeoutSec 900 -Uri $Url -OutFile "$out.part"
        Move-Item -Force "$out.part" $out
    }
    return $out
}

function Assert-Signed([string]$Path, [string]$Publisher = '') {
    # A valid Authenticode signature (and, if given, this publisher in the certificate's subject)
    $s = Get-AuthenticodeSignature $Path
    if ($s.Status -ne 'Valid' -or ($Publisher -and $s.SignerCertificate.Subject -notlike "*$Publisher*")) {
        throw "$Path is not signed by $Publisher ($($s.Status), $($s.SignerCertificate.Subject))"
    }
    Write-Host "signed: $(Split-Path -Leaf $Path) by $($s.SignerCertificate.Subject -replace ',.*$', '')"
    return $s.SignerCertificate
}

function Install-Msi([string]$Path, [string[]]$Properties = @()) {
    $p = Start-Process msiexec.exe -ArgumentList (@('/i', "`"$Path`"", '/qn', '/norestart') + $Properties) -Wait -PassThru
    if ($p.ExitCode -notin 0, 3010) { throw "msiexec $Path exited with $($p.ExitCode)" }
}

function Set-RegValue([string]$Key, [string]$Name, $Value, [string]$Type = 'DWord') {
    # Creates the key only if missing (New-Item -Force on an existing key would empty it)
    if (-not (Test-Path $Key)) { New-Item -Path $Key -Force | Out-Null }
    New-ItemProperty -Path $Key -Name $Name -Value $Value -PropertyType $Type -Force | Out-Null
}

function Get-GitHubAsset([string]$Repo, [string]$Pattern) {
    $rel = Invoke-RestMethod -TimeoutSec 60 "https://api.github.com/repos/$Repo/releases/latest"
    $a = $rel.assets | Where-Object { $_.name -match $Pattern } | Select-Object -First 1
    if (-not $a) { throw "no release asset of $Repo matches $Pattern" }
    return Get-File $a.browser_download_url $a.name
}

# Python
if (-not (Test-Path $Python)) {
    $f = Get-File "https://www.python.org/ftp/python/$PythonVersion/python-$PythonVersion-amd64.exe" "python-$PythonVersion-amd64.exe"
    Assert-Signed $f 'Python Software Foundation' | Out-Null
    $p = Start-Process $f -ArgumentList '/quiet', 'InstallAllUsers=1', 'PrependPath=1', 'Include_test=0' -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw "Python installer exited with $($p.ExitCode)" }
}
& $Python -m pip install --quiet --disable-pip-version-check --upgrade `
    uiautomation pycaw comtypes pyvirtualcam websockets pillow numpy psutil
if ($LASTEXITCODE -ne 0) { throw 'pip install failed' }

# Google Chrome
if (-not (Test-Path "$env:ProgramFiles\Google\Chrome\Application\chrome.exe")) {
    $f = Get-File 'https://dl.google.com/chrome/install/googlechromestandaloneenterprise64.msi' 'chrome.msi'
    Install-Msi $f
}

# Zoom (per machine; no automatic updates in the middle of a meeting)
if (-not (Test-Path "$env:ProgramFiles\Zoom\bin\Zoom.exe")) {
    $f = Get-File 'https://zoom.us/client/latest/ZoomInstallerFull.msi?archType=x64' 'ZoomInstallerFull.msi'
    Assert-Signed $f 'Zoom' | Out-Null
    Install-Msi $f @('zNoDesktopShortCut=true', 'ZoomAutoUpdate=false')
}
# Zoom policies: computer audio without asking, system default devices, no video preview, toolbar always shown,
# no onboarding
foreach ($sub in 'General', 'Meetings') {
    $k = "HKLM:\SOFTWARE\Policies\Zoom\Zoom Meetings\$sub"
    $values = @{
        AutoJoinVoIP = 1; MuteVoipWhenJoin = 0; AlwaysShowVideoPreviewDialog = 0; TurnOffVideoCameraOnJoin = 0
        SetUseSystemDefaultMicForVOIP = 1; SetUseSystemDefaultSpeakerForVOIP = 1; AutoHideToolBar = 0
        DisableZoomOnboarding = 1; DisableDiscoverWhatsNew = 1; EnableAutoUpdate = 0
    }
    foreach ($kv in $values.GetEnumerator()) { Set-RegValue $k $kv.Key $kv.Value }
}

# OBS Studio (only for its virtual camera; the module's folder differs between OBS versions)
function Find-ObsCamera { Get-ChildItem "$env:ProgramFiles\obs-studio" -Recurse -Filter obs-virtualcam-module64.dll `
    -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName }
$obsCam = Find-ObsCamera
if (-not $obsCam) {
    $f = Get-GitHubAsset 'obsproject/obs-studio' '^OBS-Studio-[\d.]+-Windows(-x64)?-Installer\.exe$'
    Assert-Signed $f | Out-Null
    $p = Start-Process $f -ArgumentList '/S' -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw "OBS installer exited with $($p.ExitCode)" }
    $obsCam = Find-ObsCamera
}
foreach ($r in @(@("$env:SystemRoot\System32\regsvr32.exe", $obsCam),
                 @("$env:SystemRoot\SysWOW64\regsvr32.exe", ($obsCam -replace 'module64', 'module32')))) {
    if (Test-Path $r[1]) { Start-Process $r[0] -ArgumentList '/s', "`"$($r[1])`"" -Wait }
}

# VB-Audio cables: trust the publisher first, so the driver installs without a prompt
function Install-VbCable([string]$Url, [string]$Zip, [string]$Setup, [string]$Name) {
    $installed = Get-ChildItem 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Render' |
        Where-Object { (Get-ItemProperty (Join-Path $_.PSPath 'Properties') -ErrorAction SilentlyContinue).'{a45c254e-df1c-4efd-8020-67d146a850e0},2' -eq $Name }
    if ($installed) { return }
    $f = Get-File $Url $Zip
    $dir = Join-Path $Dl ($Zip -replace '\.zip$', '')
    Expand-Archive -Force $f $dir
    $exe = Get-ChildItem $dir -Recurse -Filter $Setup | Select-Object -First 1
    $cert = Assert-Signed $exe.FullName
    $cat = Get-ChildItem $dir -Recurse -Filter *.cat | Select-Object -First 1
    if ($cat) { $cert = (Get-AuthenticodeSignature $cat.FullName).SignerCertificate }
    $store = New-Object Security.Cryptography.X509Certificates.X509Store('TrustedPublisher', 'LocalMachine')
    $store.Open('ReadWrite'); $store.Add($cert); $store.Close()
    Write-Host "install $Name"
    $p = Start-Process $exe.FullName -ArgumentList '-i', '-h' -Wait -PassThru
    if ($p.ExitCode -ne 0) { Write-Warning "$Setup exited with $($p.ExitCode)" }
}
Install-VbCable 'https://download.vb-audio.com/Download_CABLE/VBCABLE_Driver_Pack46.zip' 'VBCABLE_Driver_Pack46.zip' `
    'VBCABLE_Setup_x64.exe' 'CABLE Input'
Install-VbCable 'https://download.vb-audio.com/Download_CABLE/HiFiCableAsioBridgeSetup_v1007.zip' `
    'HiFiCableAsioBridgeSetup_v1007.zip' 'HiFiCableAsioBridgeSetup.exe' 'Hi-Fi Cable Input'

# Microphone and camera allowed for desktop apps
foreach ($cap in 'microphone', 'webcam') {
    $k = "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\$cap"
    Set-RegValue $k 'Value' 'Allow' 'String'
}
# Windows Update: never restart while anima is signed in (a meeting may be running)
$k = 'HKLM:\SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate\AU'
Set-RegValue $k 'NoAutoRebootWithLoggedOnUsers' 1
Set-RegValue $k 'AUOptions' 3  # download automatically, install when told
# No notifications on the desktop (they can cover Zoom's buttons)
Set-RegValue 'HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\PushNotifications' 'ToastEnabled' 0

# Helper and command
Copy-Item -Force (Join-Path $Here 'body.py') (Join-Path $Share 'body.py')
$cmd = "@echo off`r`nset PYTHONUTF8=1`r`nset PYTHONIOENCODING=utf-8`r`n`"$Python`" `"$Share\body.py`" %*`r`n"
[IO.File]::WriteAllText((Join-Path $Bin 'anima-meeting-body.cmd'), $cmd, [Text.Encoding]::ASCII)
$tokenFile = Join-Path $Conf 'control.token'
if (-not (Test-Path $tokenFile) -or -not (Get-Content $tokenFile -Raw).Trim()) {
    $bytes = New-Object byte[] 24
    [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    [IO.File]::WriteAllText($tokenFile, ([Convert]::ToBase64String($bytes) -replace '[+/=]', ''))
}
icacls $Conf /inheritance:r /grant "${env:USERNAME}:(OI)(CI)F" /grant 'SYSTEM:(OI)(CI)F' /grant 'Administrators:(OI)(CI)F' | Out-Null

# Scheduled task: the helper in the desktop session of anima (at logon; restarted if it stops)
$pythonw = $Python -replace 'python\.exe$', 'pythonw.exe'
$action = New-ScheduledTaskAction -Execute $pythonw -Argument "`"$Share\body.py`" serve" -WorkingDirectory $Share
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
    -MultipleInstances IgnoreNew
$task = New-ScheduledTask -Action $action -Trigger $trigger -Principal $principal -Settings $settings
Register-ScheduledTask -TaskName 'AnimaMeetingControl' -InputObject $task -Force | Out-Null
Stop-ScheduledTask -TaskName 'AnimaMeetingControl' -ErrorAction SilentlyContinue
Get-CimInstance Win32_Process -Filter "Name='pythonw.exe'" |
    Where-Object { $_.CommandLine -like '*anima-meeting\body.py*serve*' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 1
Start-ScheduledTask -TaskName 'AnimaMeetingControl'
Start-Sleep -Seconds 5
& (Join-Path $Bin 'anima-meeting-body.cmd') audio
Write-Host 'setup-ok'
