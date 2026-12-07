#!/bin/bash
# Build AnimaMeetingControl.app from main.swift and replace the installed copy in ~/Applications.
# The app is signed with a local self-signed identity ("AnimaMeeting Local Signing") kept in its own keychain under
# ~/.config/anima-meeting/signing (see README). With ad-hoc signing every rebuild looks like a new app to macOS and
# the Accessibility and Screen Recording permissions are lost.
#   LABEL_PREFIX (default "animaworks"): the bundle id and LaunchAgent label are <LABEL_PREFIX>.anima-meeting-control
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
prefix="${LABEL_PREFIX:-animaworks}"
app="$HOME/Applications/AnimaMeetingControl.app"
sign="$HOME/.config/anima-meeting/signing"
kc="$sign/anima-signing.keychain-db"
out=$(mktemp -d)
# -target: swiftc builds for the running macOS by default; an older macOS's LaunchServices then refuses to open the
# app ("made for a newer macOS") and it cannot be added to Accessibility. Keep in step with Info.plist.
swiftc -O -swift-version 5 -target arm64-apple-macos14.0 -o "$out/AnimaMeetingControl" "$here/main.swift" -framework AppKit -framework ApplicationServices -framework Network
mkdir -p "$app/Contents/MacOS"
sed "s|@LABEL_PREFIX@|$prefix|g" "$here/Info.plist" > "$app/Contents/Info.plist"
cp "$out/AnimaMeetingControl" "$app/Contents/MacOS/AnimaMeetingControl"
rm -rf "$out"
security unlock-keychain -p "$(cat "$sign/keychain.password")" "$kc"
id=$(security find-identity -p codesigning "$kc" | awk '/AnimaMeeting Local Signing/{print $2; exit}')
codesign --force --sign "$id" --keychain "$kc" --identifier "$prefix.anima-meeting-control" "$app"
codesign -dr - "$app" 2>&1 | grep -q 'certificate leaf' || { echo "unexpected signature (not signed by the local identity)" >&2; exit 1; }
if launchctl print "gui/$(id -u)/$prefix.anima-meeting-control" >/dev/null 2>&1; then
  launchctl kickstart -k "gui/$(id -u)/$prefix.anima-meeting-control"
  echo "replaced and restarted"
else
  echo "replaced (the LaunchAgent is not loaded)"
fi
