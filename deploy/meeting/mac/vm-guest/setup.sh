#!/bin/bash
# Install the meeting body into the macOS meeting VM (tart, user admin). Run it once from the host over ssh:
#   setup.sh < <file with the admin password>
# Stage these files in the VM's /tmp/am-install first (scp), and stage them again after changing the helper or the CLI:
#   zoomusInstallerFull.pkg, BlackHole16ch.pkg, BlackHole64ch.pkg  (downloaded from Zoom and Existential Audio; their
#   Developer ID signatures are checked below), us.zoom.config.plist, anima-meeting-control.plist (template),
#   anima-meeting (the CLI) and AnimaMeetingControl.app.tar (the helper, built and signed on the host by
#   mac/control/build.sh). tcc.sh is staged the same way (it writes the privacy permissions to TCC.db).
# Installs: Zoom, BlackHole 16ch/64ch, Zoom's join preferences, Chrome, OBS, SwitchAudioSource, the CLI (with a venv
# for its Python dependencies) and the helper with its LaunchAgent.
#   LABEL_PREFIX (default "animaworks"): the helper's LaunchAgent label is <LABEL_PREFIX>.anima-meeting-control
set -euo pipefail
I=/tmp/am-install
PREFIX="${LABEL_PREFIX:-animaworks}"
PW="$(cat)"  # the admin password comes on stdin
s() { printf '%s\n' "$PW" | sudo -S -p '' "$@"; }
export PATH=/opt/homebrew/bin:$PATH HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_INSTALL_CLEANUP=1
for p in zoomusInstallerFull.pkg BlackHole16ch.pkg BlackHole64ch.pkg; do
  pkgutil --check-signature "$I/$p" | /usr/bin/grep -Eq 'Developer ID Installer: (Zoom Communications, Inc\. \(BJ4HAAB9B3\)|Existential Audio Inc\. \(Q5C99V536K\))' || { echo "unexpected signature: $p"; exit 1; }
done
s install -m 644 -o root -g wheel "$I/us.zoom.config.plist" /Library/Preferences/us.zoom.config.plist
installed() { case "$1" in zoomus*) [ -d /Applications/zoom.us.app ];; BlackHole16ch*) [ -d /Library/Audio/Plug-Ins/HAL/BlackHole16ch.driver ];; BlackHole64ch*) [ -d /Library/Audio/Plug-Ins/HAL/BlackHole64ch.driver ];; esac; }
for p in zoomusInstallerFull.pkg BlackHole16ch.pkg BlackHole64ch.pkg; do
  if installed "$p"; then echo "already installed: $p"; else s installer -pkg "$I/$p" -target / >/dev/null; echo "installed: $p"; fi
done
s killall coreaudiod || true
brew install --cask google-chrome obs 2>&1 | tail -2
brew install switchaudio-osx 2>&1 | tail -1
# The "downloaded from the internet" confirmation would block these apps from starting in a VM nobody looks at
for a in "/Applications/Google Chrome.app" /Applications/OBS.app; do xattr -dr com.apple.quarantine "$a" 2>/dev/null || true; done
mkdir -p ~/.local/bin ~/.local/share/anima-meeting ~/.config/anima-meeting ~/.cache/anima-meeting ~/Applications ~/Library/LaunchAgents ~/.animaworks/animas
[ -x ~/.local/share/anima-meeting/venv/bin/python ] || /usr/bin/python3 -m venv ~/.local/share/anima-meeting/venv
~/.local/share/anima-meeting/venv/bin/pip -q install websockets 2>&1 | grep -v notice || true
install -m 755 "$I/anima-meeting" ~/.local/bin/anima-meeting
rm -rf ~/Applications/AnimaMeetingControl.app && tar -xf "$I/AnimaMeetingControl.app.tar" -C ~/Applications
codesign -v ~/Applications/AnimaMeetingControl.app
[ -s ~/.config/anima-meeting/control.token ] || { openssl rand -hex 24 > ~/.config/anima-meeting/control.token; chmod 600 ~/.config/anima-meeting/control.token; }
AGENT=~/Library/LaunchAgents/$PREFIX.anima-meeting-control.plist
sed -e "s|@LABEL_PREFIX@|$PREFIX|g" -e "s|@HOME@|$HOME|g" "$I/anima-meeting-control.plist" > "$AGENT"
chmod 644 "$AGENT"
launchctl bootout "gui/$(id -u)/$PREFIX.anima-meeting-control" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$AGENT"
sleep 3
SwitchAudioSource -t output -s "BlackHole 16ch" >/dev/null; SwitchAudioSource -t input -s "BlackHole 64ch" >/dev/null; SwitchAudioSource -t system -s "BlackHole 16ch" >/dev/null
echo "default audio: output=$(SwitchAudioSource -c -t output), input=$(SwitchAudioSource -c -t input)"
# After a restart, don't reopen the apps that were open before (such as a plain Chrome window)
defaults write com.apple.loginwindow TALLogoutSavesState -bool false
defaults write com.apple.loginwindow LoginwindowLaunchesRelaunchApps -bool false
# Postpone the screen-recording re-confirmation ("… can bypass the window picker", asked again every 30 days).
# The entries only exist after the helper and OBS have captured once and "Allow" was clicked (over VNC): run this
# script once more after that.
P="$HOME/Library/Group Containers/group.com.apple.replayd/ScreenCaptureApprovals.plist"
if [ -f "$P" ]; then
  ~/.local/share/anima-meeting/venv/bin/python - "$P" <<'PY'
import datetime, pathlib, plistlib, sys
p = pathlib.Path(sys.argv[1]); d = plistlib.loads(p.read_bytes())
for k, v in d.items():
    if "obs-studio" in k or "AnimaMeetingControl" in k or "zoom.us" in k:
        v["kScreenCapturePrivacyHintDate"] = datetime.datetime(2099, 12, 31)
p.write_bytes(plistlib.dumps(d, fmt=plistlib.FMT_BINARY))
PY
  killall replayd 2>/dev/null || true
fi
# Manual steps, once (over VNC: the vnc:// URL in the VM's log):
# 1) OBS's camera extension: start OBS once (anima-meeting's start_obs) and the extension waits for approval. The
#    password dialog does not take VNC input, so allow the approval right for a moment, turn on OBS's Media Extension
#    in System Settings > General > Login Items & Extensions, put the right back and restart the VM (the camera
#    device appears only after the restart):
#      security authorizationdb read com.apple.system-extensions.admin > ~/.cache/anima-meeting/sysext-admin-right.plist
#      sudo security authorizationdb write com.apple.system-extensions.admin allow
#      (after turning it on) sudo security authorizationdb write com.apple.system-extensions.admin < ~/.cache/anima-meeting/sysext-admin-right.plist
#    Marking the extension enabled by editing db.plist does not work (OBS keeps saying it is not installed).
# 2) Click "Allow" on the helper's screen-recording confirmation, then run this script again (the 30-day postponement).
# 3) Look at the dialogs Zoom shows on the first join (update notices and the like).
echo done
