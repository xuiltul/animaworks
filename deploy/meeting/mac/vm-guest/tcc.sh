#!/bin/bash
# Grant, inside the meeting VM, the privacy permissions that would otherwise be clicked one by one, by writing them to
# TCC.db (only possible while the VM's SIP is disabled): tcc.sh < <file with the admin password>
#   helper AnimaMeetingControl: Accessibility, Screen Recording / OBS: Screen Recording / Chrome (bridge page):
#   Microphone / Zoom: Microphone, Camera, Screen Recording (sharing the Anima's board)
#   LABEL_PREFIX (default "animaworks"): the helper's bundle id is <LABEL_PREFIX>.anima-meeting-control
set -euo pipefail
PREFIX="${LABEL_PREFIX:-animaworks}"
PW="$(cat)"  # the admin password comes on stdin
s() { printf '%s\n' "$PW" | sudo -S -p '' "$@"; }
SQL="INSERT OR REPLACE INTO access (service, client_type, client, auth_value, auth_reason, auth_version, indirect_object_identifier_type, indirect_object_identifier) VALUES
('kTCCServiceAccessibility', 0, '$PREFIX.anima-meeting-control', 2, 0, 1, NULL, 'UNUSED'),
('kTCCServiceScreenCapture', 0, '$PREFIX.anima-meeting-control', 2, 0, 1, NULL, 'UNUSED'),
('kTCCServiceScreenCapture', 0, 'com.obsproject.obs-studio', 2, 0, 1, NULL, 'UNUSED'),
('kTCCServiceMicrophone', 0, 'com.google.Chrome', 2, 0, 1, NULL, 'UNUSED'),
('kTCCServiceMicrophone', 0, 'us.zoom.xos', 2, 0, 1, NULL, 'UNUSED'),
('kTCCServiceCamera', 0, 'us.zoom.xos', 2, 0, 1, NULL, 'UNUSED'),
('kTCCServiceScreenCapture', 0, 'us.zoom.xos', 2, 0, 1, NULL, 'UNUSED');"
s sqlite3 "/Library/Application Support/com.apple.TCC/TCC.db" "$SQL"
s sqlite3 "$HOME/Library/Application Support/com.apple.TCC/TCC.db" "$SQL"
s killall tccd 2>/dev/null || true
echo "written"
