#!/bin/bash
# Run as the user anima inside the Ubuntu meeting VM (libvirt domain anima-meeting-ubuntu on linux-host).
# Safe to run repeatedly.
#   Screens: Xvfb :99 (Zoom, 1920x1080) and :98 (meeting page only, 1280x720 = exactly the camera picture)
#   Audio (PulseAudio): Zoom speaker → AnimaEars → meeting-page mic AnimaEarsMic
#                       meeting-page voice → AnimaMouth → Zoom mic AnimaMouthMic
#   Camera: ffmpeg streams the :98 screen into the v4l2loopback device /dev/video10 "Anima Camera"
#   Helper: 127.0.0.1:18510 (the meeting page and the anima-meeting controller press and read Zoom's buttons)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export DEBIAN_FRONTEND=noninteractive

# Packages (Ubuntu 24.04 cloud image; without linux-modules-extra, v4l2loopback cannot find videodev)
need=(xvfb openbox xdotool wmctrl x11-utils imagemagick ffmpeg pulseaudio pulseaudio-utils v4l2loopback-dkms v4l-utils
      "linux-modules-extra-$(uname -r)" python3-gi gir1.2-atspi-2.0 at-spi2-core dbus-x11 dbus-user-session
      python3-websockets fonts-noto-cjk fonts-noto-color-emoji curl)
missing=()
for p in "${need[@]}"; do dpkg -s "$p" >/dev/null 2>&1 || missing+=("$p"); done
if [ ${#missing[@]} -gt 0 ]; then
  sudo -E apt-get -qq update
  sudo -E apt-get -qq install -y "${missing[@]}"
fi
for deb in "google-chrome-stable https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb" \
           "zoom https://zoom.us/client/latest/zoom_amd64.deb"; do
  set -- $deb
  if ! dpkg -s "$1" >/dev/null 2>&1; then
    curl -fsSL -o "/tmp/$1.deb" "$2"
    sudo -E apt-get -qq install -y "/tmp/$1.deb"
    rm -f "/tmp/$1.deb"
  fi
done

# Virtual camera (exclusive_caps=1: it shows up as a camera only while frames are streamed, so Chrome and Zoom
# pick it up)
echo 'options v4l2loopback devices=1 video_nr=10 card_label="Anima Camera" exclusive_caps=1' | sudo tee /etc/modprobe.d/anima-camera.conf >/dev/null
echo v4l2loopback | sudo tee /etc/modules-load.d/anima-camera.conf >/dev/null
lsmod | grep -q '^v4l2loopback' || sudo modprobe v4l2loopback
sudo loginctl enable-linger "$USER"

# Audio routing
mkdir -p ~/.config/pulse
cat > ~/.config/pulse/default.pa <<'PA'
.include /etc/pulse/default.pa
load-module module-null-sink sink_name=anima_ears sink_properties=device.description=AnimaEars
load-module module-null-sink sink_name=anima_mouth sink_properties=device.description=AnimaMouth
load-module module-remap-source master=anima_ears.monitor source_name=anima_ears_mic source_properties=device.description=AnimaEarsMic
load-module module-remap-source master=anima_mouth.monitor source_name=anima_mouth_mic source_properties=device.description=AnimaMouthMic
set-default-sink anima_ears
set-default-source anima_mouth_mic
PA
# Headless machine: keep PulseAudio running while nothing is listening
mkdir -p ~/.config/pulse/daemon.conf.d
printf 'exit-idle-time = -1\n' > ~/.config/pulse/daemon.conf.d/anima.conf

# openbox: no window decorations (keeps Zoom's window placement simple)
mkdir -p ~/.config/openbox
cp /etc/xdg/openbox/rc.xml ~/.config/openbox/rc.xml
python3 - <<'PY'
from pathlib import Path
p = Path.home() / ".config/openbox/rc.xml"
s = p.read_text()
rule = '<application class="*"><decor>no</decor></application>'
if rule not in s:
    s = s.replace("<applications>", "<applications>\n    " + rule, 1)
p.write_text(s)
PY

mkdir -p ~/.config/systemd/user ~/.local/share/anima-meeting ~/.local/bin ~/.config/anima-meeting
cp "$HERE"/units/*.service ~/.config/systemd/user/
install -m 755 "$HERE/body.py" ~/.local/bin/anima-meeting-body
[ -s ~/.config/anima-meeting/control.token ] || (umask 077; head -c 24 /dev/urandom | base64 | tr -d '/+=' > ~/.config/anima-meeting/control.token)
systemctl --user daemon-reload
systemctl --user enable --now xvfb@98.service xvfb@99.service openbox.service
# The camera runs only during meetings (join starts it, leave stops it)
systemctl --user disable anima-camera.service 2>/dev/null || true
systemctl --user restart pulseaudio.service 2>/dev/null || true
systemctl --user enable anima-meeting-control.service
systemctl --user restart anima-meeting-control.service
echo setup-ok
