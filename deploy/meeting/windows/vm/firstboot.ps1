# First logon of the Windows meeting body (run once by autounattend.xml, as the administrator "anima").
# Makes the VM reachable over ssh and keeps its desktop session alive; everything else is setup.ps1 (run over ssh).
#   - OpenSSH server (Windows capability; the Win32-OpenSSH MSI if that fails), keys from authorized_keys on this
#     drive (administrators_authorized_keys: anima is an administrator)
#   - automatic logon for good, no lock screen, no sleep, no screen saver
$ErrorActionPreference = 'Continue'
$media = Split-Path -Parent $MyInvocation.MyCommand.Path
Start-Transcript -Path C:\Windows\Temp\anima-firstboot.log -Append | Out-Null

# OpenSSH server
$cap = Get-WindowsCapability -Online -Name 'OpenSSH.Server*' -ErrorAction SilentlyContinue | Select-Object -First 1
if ($cap -and $cap.State -ne 'Installed') {
    Add-WindowsCapability -Online -Name $cap.Name -ErrorAction SilentlyContinue | Out-Null
}
if (-not (Get-Service sshd -ErrorAction SilentlyContinue)) {
    $msi = "$env:TEMP\OpenSSH-Win64.msi"
    $ProgressPreference = 'SilentlyContinue'
    $rel = Invoke-RestMethod -TimeoutSec 60 'https://api.github.com/repos/PowerShell/Win32-OpenSSH/releases/latest'
    $asset = $rel.assets | Where-Object { $_.name -match '^OpenSSH-Win64-v[\d.]+\.msi$' } | Select-Object -First 1
    Invoke-WebRequest -UseBasicParsing -TimeoutSec 300 $asset.browser_download_url -OutFile $msi
    Start-Process msiexec.exe -ArgumentList '/i', $msi, '/qn' -Wait
}
Set-Service sshd -StartupType Automatic
Start-Service sshd
if (-not (Get-NetFirewallRule -Name 'OpenSSH-Server-In-TCP' -ErrorAction SilentlyContinue)) {
    New-NetFirewallRule -Name 'OpenSSH-Server-In-TCP' -DisplayName 'OpenSSH Server (sshd)' -Enabled True `
        -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22 | Out-Null
}
# The rule Windows adds is for private networks only, and the VM's network comes up as public
Set-NetFirewallRule -Name 'OpenSSH-Server-In-TCP' -Profile Any -Enabled True
$keys = Join-Path $media 'authorized_keys'
if (Test-Path $keys) {
    $dst = 'C:\ProgramData\ssh\administrators_authorized_keys'
    Get-Content $keys | Set-Content -Encoding ascii $dst
    icacls $dst /inheritance:r /grant 'Administrators:F' /grant 'SYSTEM:F' | Out-Null
}

# Keep the desktop session alive: automatic logon for good (setup stored the password; drop the countdown),
# no lock screen, no sleep, no screen saver, no "sign in again after sleep"
$wl = 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon'
Remove-ItemProperty -Path $wl -Name AutoLogonCount -ErrorAction SilentlyContinue
Set-ItemProperty -Path $wl -Name AutoAdminLogon -Value '1'
# (keys are created only if missing: New-Item -Force on an existing key would empty it)
$k = 'HKLM:\SOFTWARE\Policies\Microsoft\Windows\Personalization'
if (-not (Test-Path $k)) { New-Item -Path $k -Force | Out-Null }
New-ItemProperty -Path $k -Name NoLockScreen -Value 1 -PropertyType DWord -Force | Out-Null
New-ItemProperty -Path 'HKCU:\Control Panel\Desktop' -Name ScreenSaveActive -Value '0' -PropertyType String -Force | Out-Null
New-ItemProperty -Path 'HKCU:\Control Panel\Desktop' -Name DelayLockInterval -Value 0 -PropertyType DWord -Force | Out-Null
powercfg /change monitor-timeout-ac 0
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
powercfg /setacvalueindex SCHEME_CURRENT SUB_NONE CONSOLELOCK 0
powercfg /setactive SCHEME_CURRENT

New-Item -ItemType File -Force -Path C:\Windows\Temp\anima-firstboot.done | Out-Null
Stop-Transcript | Out-Null
Restart-Computer -Force
