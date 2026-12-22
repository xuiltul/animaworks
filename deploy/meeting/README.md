# Meeting bodies — Animas in Zoom meetings

These tools let an Anima attend Zoom meetings: it joins with its own name and camera picture, listens, answers
when it is called by name, writes in the meeting chat, and leaves when the meeting ends. The meeting itself is
handled by the AnimaWorks server and the bridge page (`server/static/meeting.html`, "meeting mode"). This folder holds
everything that runs *outside* the server:

- **a body**: the machine that runs Zoom for the Anima, the bridge page in a browser, a virtual camera, two audio
  loopbacks and a small helper service that reads and presses Zoom's buttons;
- **the controller** `anima-meeting`: a command that starts and stops a body for a meeting, keeps a schedule, joins
  scheduled meetings by itself and tells the Anima when something went wrong.

Status: experimental. Zoom only. Three kinds of body are supported:

| Body | Where | Notes |
|---|---|---|
| `mac` | this Mac, or a macOS VM run with [tart](https://tart.run) on it (`vm.json`) | Zoom for macOS driven through the Accessibility API. The VM lets the host Mac stay locked (Zoom cannot join while the screen is locked). |
| `ubuntu` | an Ubuntu VM (libvirt) on a Linux machine (`bodies.json`) | Zoom for Linux on a virtual display, driven through AT-SPI. Needs no screen at all. |
| `windows` | a Windows 11 VM (libvirt) on a Linux machine (`bodies.json`) | Zoom for Windows in the VM's desktop session (automatic logon), driven through UI Automation. |

Each body runs one meeting at a time; different bodies can be in different meetings at the same time.

## How it fits together

```
 controller (a Mac)                                   body
 ┌──────────────────────────────┐   ssh    ┌───────────────────────────────────────────────┐
 │ anima-meeting join/leave/... │────────▶ │ helper (127.0.0.1:18510): Zoom's buttons      │
 │ anima-meeting tick (1/min)   │          │ Zoom ◀── virtual camera ◀── bridge page window │
 │  schedule, calendar import,  │          │ Zoom speaker ──▶ loopback ──▶ bridge page mic  │
 │  notices to the Anima        │          │ bridge page voice ──▶ loopback ──▶ Zoom mic    │
 └──────────────────────────────┘          └───────────────┬───────────────────────────────┘
                                                           │ http://127.0.0.1:18500 (forwarded)
                                                           ▼
                                            AnimaWorks server where the Anima lives
                                            (/meeting.html, /api/voice/…, meeting mode)
```

- The bridge page must be opened as `http://127.0.0.1:18500/meeting.html` (browsers allow the microphone only on
  localhost or HTTPS), so the server's port is forwarded into the body with ssh.
- The bridge page asks the helper to unmute before the Anima speaks, reads the participants and Zoom's screen through
  it, and writes to the chat through it. The helper token is passed to the page in its URL.
- The board (`mac` and `ubuntu` bodies). On the `mac` body the controller opens a second window of the bridge's browser,
  `/meeting-board.html?title=<name>のボード`. When the Anima runs `animaworks-tool meeting meeting_board --file <md>`
  (which posts to `/api/internal/voice/meeting-board`), the bridge page passes it to that window (a BroadcastChannel) and asks the helper to share the window in Zoom
  (`POST /share?title=…`: Zoom's share picker, the window with that title, Share). Each post replaces the whole board;
  an empty text stops sharing. Tables, lists and ```` ```mermaid ```` diagrams are drawn as large as fits. Zoom needs
  the Screen Recording permission (`vm-guest/tcc.sh`), and the meeting must let participants share their screen.
  On the `ubuntu` body Zoom can share only windows of its own screen (`:99`), so the body opens the board in a second
  Chrome there; the bridge page sends the Markdown to the helper (`POST /board`, `?board_via=control`), which puts it
  in that window, and then asks for the share the same way. Zoom for Linux sends the whole screen with everything but
  the shared window masked, and blacks out its own windows where they cover it, so while it is shared the board fills
  the screen and Zoom's sharing toolbar, video strip and annotation button are moved away. Zoom also hides the meeting
  window while it shares; the helper brings it back ("Show meeting") and keeps it under the board, so the Anima still
  sees the meeting, its participants and its chat. The `windows` body has no board yet.
- Optional: a GPU "face server" turns the Anima's voice into a talking face for the camera (see
  [Face server](#face-server-optional)). Without it the camera shows the Anima's usual picture with a moving mouth.

## The controller: `anima-meeting`

Install it on the Mac that schedules meetings (the host of a macOS VM body, if you use one). It runs with the Python
of your AnimaWorks install, because it notifies Animas with the `animaworks` command next to that interpreter; it
needs `websockets` and `python-dateutil` (both come with AnimaWorks).

```bash
install -m 755 deploy/meeting/anima-meeting ~/.local/bin/anima-meeting
# point the shebang at the AnimaWorks Python (the venv you run `animaworks` from)
sed -i '' "1s|.*|#!$(dirname "$(command -v animaworks)")/python|" ~/.local/bin/anima-meeting
anima-meeting doctor
```

Commands (run `anima-meeting` without arguments for the full help):

| Command | What it does |
|---|---|
| `join <anima> <zoom-url> [title]` | start the body's bridge page, camera and Zoom and join now |
| `leave [anima]` | leave the meeting and close everything (the Anima gets the end of the meeting) |
| `schedule <anima> <zoom-url> <start> [title]` | join at a time (`10:00`, `12/3 10:00`, `2026-12-03 10:00`, `now`); `current` instead of the URL reuses the meeting the Anima is in |
| `schedule` / `unschedule <n>` | list the schedule / remove an item |
| `tick` | run every minute by a LaunchAgent: import calendars, join scheduled meetings 2 minutes early, leave ended meetings, leave 10 minutes after everyone else left |
| `status` / `doctor` | the state of every body / check the parts and permissions of every body |
| `mic [on\|off]`, `video [on\|off]`, `dismiss`, `audio`, `shot [file]` | control or inspect the body that is in a meeting |
| `profile <anima>`, `face <anima> [loop\|flashhead\|frames]` | show an Anima's meeting settings / choose its face |

When two bodies are in meetings, say which one with `--body=<body or anima>` (for example `mic on --body=ubuntu`,
`shot --body=alice`); `leave` also takes the Anima's name (`leave alice`).

An Anima can schedule meetings itself (for example `ssh mac-host anima-meeting schedule …` from a skill) and leave a
meeting by calling the server's `POST /api/internal/voice/meeting-leave`.

In Zoom the Anima is named `<display_name>（AI）`, so everyone knows an AI is attending, and greets the meeting when
it joins (`"greeting": ""` in its `meeting.json` for no greeting). It does not talk over people: its voice starts only
after the meeting has been quiet for a second.

Whenever one of its wake words is heard, the Anima gets the conversation so far and decides what to do. Called by name
(「さくら、…」「さくらさん？」) it says its `ack` at once and answers; when its name only comes up while others talk
(「さくらちゃんが参加してますね」) it says nothing unless it has something to answer. A call heard while it is still
answering another is answered next.

### Per-Anima settings

`~/.animaworks/animas/<anima>/meeting.json` (every key is optional; the server reads it when a meeting starts):
`display_name`, `wake_words`, `wake_exclude`, `tts`, `look`, `keyterms`, `greeting`, `instructions`, `ack`, `face`, `face_image`,
`face_fit`. `anima-meeting profile <anima>` shows the values in effect; the CLI help explains each key.

### Configuration files

All in `~/.config/anima-meeting/` on the controller; examples are in [`config/`](config/).

| File | Purpose |
|---|---|
| `config.json` | `label_prefix` of the LaunchAgents (default `animaworks`), `shots_dir` for `shot` |
| `vm.json` | use a macOS VM as the `mac` body: tart VM name, user, local port of the forwarded helper |
| `bodies.json` | Ubuntu and Windows bodies (`kind`): VM address, ssh jump host and key, tunnel unit, face port and container, the Animas that use it |
| `remotes.json` | Animas that live on another machine's AnimaWorks: ssh host and server port (their files are copied for each meeting and notices go through that machine's `animaworks send`) |
| `face.json` | the GPU machine of the face server (required for the `loop` and `flashhead` faces) |
| `weekly.json` | Optional weekly schedule managed by the host. See below. |
| `calendars.json` | Google Calendar private iCal URLs: events whose title or description matches `match` and contain a Zoom URL are scheduled for `anima` up to 24 hours ahead |
| `control.token`, `vm-control.token`, `face.token` | shared secrets for the helper and the face server (created on first use) |

### Weekly meetings

Use the controller's existing one-minute tick for a fixed weekly room. Keep
`~/.config/anima-meeting/weekly.json` private (mode 0600). Each unique rule name maps to one room.
Use ISO weekdays (Monday = 1) and the host's local time. Example with a fictitious room:

```json
{"weekly-team": {"anima": "alice", "weekday": 1, "start": "11:00", "title": "Team", "url": "https://example.zoom.us/j/123456789"}}
```

Tick registers the occurrence 30 minutes before the start and catches up until the normal late-join cutoff.
An existing entry for the same anima and room from one hour before to 30 minutes after the start takes precedence.
After verifying the saved entry, tick records the date in `weekly-<rule>.date` in the state directory.
Use `unschedule` after registration to skip that occurrence. Remove the rule to stop future registrations.
Update the rule when the invitation changes. No write access to the host schedule is needed by the anima.

### Mac guest camera and audio

After Zoom setup, the guest checks the dedicated meeting page's focus every two seconds and raises
it if another window has covered it. Zoom audio setup takes priority. The guard exits when the meeting
ends or its browser process changes. The host camera check can restart the guard and compares small
OBS scene snapshots in memory to detect a frozen output even when the face connection is live.
The host's own desktop is unaffected.

On a Mac guest, if a Zoom audio selection does not take effect,
the guest attempts to move the Settings window out from under a centered prompt before retrying.
It never answers the prompt. If verification still fails, the guest reports exit code 42 to the host,
which alerts the anima without disconnecting the meeting. Install the controller on both host and guest.

## macOS body

What runs on the Mac (or in the macOS VM):

- Zoom (`/Applications/zoom.us.app`), with `us.zoom.config.plist` installed as
  `/Library/Preferences/us.zoom.config.plist` so it joins without confirmation dialogs;
- [BlackHole](https://existential.audio/blackhole/) 16ch (Zoom's speaker → the page's microphone) and 64ch (the page's
  voice → Zoom's microphone), and `SwitchAudioSource` (`brew install switchaudio-osx`);
- Google Chrome for the bridge page (its own profile in `~/.local/state/anima-meeting/browser`);
- OBS with its virtual camera, showing the bridge page's window (`brew install --cask obs`);
- the helper **AnimaMeetingControl** (`mac/control/main.swift`), run as the LaunchAgent
  `<label_prefix>.anima-meeting-control`, with the Accessibility and Screen Recording permissions.

### Building the helper

The helper is signed with a local self-signed identity, so that macOS keeps its permissions across rebuilds. Create the
identity once:

```bash
d=~/.config/anima-meeting/signing; mkdir -p "$d" && chmod 700 "$d"
openssl rand -hex 24 > "$d/keychain.password"; chmod 600 "$d/keychain.password"
/usr/bin/openssl req -x509 -newkey rsa:2048 -nodes -days 7300 -subj "/CN=AnimaMeeting Local Signing" \
  -addext "keyUsage=critical,digitalSignature" -addext "extendedKeyUsage=critical,codeSigning" \
  -keyout "$d/key.pem" -out "$d/cert.pem"
/usr/bin/openssl pkcs12 -export -inkey "$d/key.pem" -in "$d/cert.pem" -out "$d/identity.p12" -passout pass:import
kc="$d/anima-signing.keychain-db"; before=$(security list-keychains -d user | tr -d '"')
security create-keychain -p "$(cat "$d/keychain.password")" "$kc"
security import "$d/identity.p12" -k "$kc" -P import -T /usr/bin/codesign
security set-key-partition-list -S apple-tool:,apple: -s -k "$(cat "$d/keychain.password")" "$kc"
security list-keychains -d user -s $before   # keep the signing keychain out of the search list
rm "$d/key.pem" "$d/identity.p12"
```

Then build with `LABEL_PREFIX=<label_prefix> deploy/meeting/mac/control/build.sh` (needs the Xcode command line
tools). It writes `~/Applications/AnimaMeetingControl.app` and restarts the helper if its LaunchAgent is loaded.

### On the Mac itself

Install the parts above, build the helper, install its LaunchAgent from `mac/vm-guest/anima-meeting-control.plist`
(replace `@LABEL_PREFIX@` and `@HOME@`), grant the permissions in System Settings and write a random token to
`~/.config/anima-meeting/control.token`. The Mac's screen must stay unlocked while the Anima is in a meeting.

### In a macOS VM (recommended for a Mac that stays locked)

1. Create a macOS VM with tart named `anima-meeting-vm` (user `admin`, automatic login, no screen lock, no
   sleep). Give the controller an ssh key: `~/.config/anima-meeting/vm_ed25519` (+ `vm_known_hosts`), and put its
   public key in the VM's `~/.ssh/authorized_keys`. The VM never gets a key to the host.
2. Build the helper on the host and stage the files in the VM's `/tmp/am-install`: the three installer packages
   (Zoom, BlackHole 16ch and 64ch), `mac/vm-guest/us.zoom.config.plist`, `mac/vm-guest/anima-meeting-control.plist`,
   `anima-meeting` and `AnimaMeetingControl.app.tar` (`tar -cf … -C ~/Applications AnimaMeetingControl.app`). Then run
   `LABEL_PREFIX=<label_prefix> /tmp/am-install/setup.sh < <file with the admin password>` in the VM.
   `mac/vm-guest/setup.sh` lists the few steps that must be done once by hand over VNC (OBS's camera extension and the
   first Screen Recording confirmation). With SIP disabled in the VM, `tcc.sh` grants the other permissions.
3. On the host, install `mac/host/vm-tunnel.sh` as `~/.local/share/anima-meeting/vm-tunnel.sh` and the LaunchAgents
   from `mac/host/` (`anima-meeting-vm`: runs the VM headless, bridged to `en0` because tart's NAT does not pass TCP;
   `anima-meeting-vm-tunnel`: forwards the helper to host port 18511 and the server into the VM; `anima-meeting-calendar`:
   `tick` every minute):

   ```bash
   p=animaworks   # your label_prefix
   for n in vm vm-tunnel calendar; do
     sed -e "s|@LABEL_PREFIX@|$p|g" -e "s|@HOME@|$HOME|g" deploy/meeting/mac/host/anima-meeting-$n.plist \
       > ~/Library/LaunchAgents/$p.anima-meeting-$n.plist
     launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/$p.anima-meeting-$n.plist
   done
   ```
4. Copy the VM's `~/.config/anima-meeting/control.token` to the host as `vm-control.token`, write `vm.json`
   (see `config/vm.example.json`) and run `anima-meeting doctor`.

## Ubuntu body

The body is an Ubuntu 24.04 VM under libvirt on a Linux machine (here `linux-host`). The controller reaches it with
`ssh -J linux-host`, and the VM reaches the AnimaWorks server on `linux-host` through a reverse tunnel, so the Animas
that use this body live on `linux-host`'s AnimaWorks (list them in `remotes.json` as well).

What runs inside the VM (`ubuntu/setup.sh` installs it; it can be run again at any time):

- Xvfb `:99` (1920x1080) with openbox for Zoom for Linux, and Xvfb `:98` (1280x720) for the bridge page's Chrome;
- ffmpeg copying `:98` into a v4l2loopback camera `/dev/video10` "Anima Camera" (on cloud kernels this needs
  `linux-modules-extra-$(uname -r)`);
- PulseAudio null sinks `anima_ears` (Zoom's speaker → the page's microphone "AnimaEarsMic") and `anima_mouth` (the
  page's voice → Zoom's microphone "AnimaMouth");
- `ubuntu/body.py`, installed as `~/.local/bin/anima-meeting-body`: the helper (`serve`, the systemd user unit
  `anima-meeting-control`, same API as the macOS helper, Zoom driven through AT-SPI) and the commands the controller
  calls over ssh (`join`, `leave`, `status`, `doctor`, `shot`, `ctl`, …).

Steps:

1. Create the VM from the Ubuntu cloud image with cloud-init (a user `anima` with passwordless sudo and the ssh public
   keys of the controller and of `linux-host`), for example:

   ```bash
   virt-install --connect qemu:///system --name anima-meeting-ubuntu --memory 8192 --vcpus 6 --cpu host-passthrough \
     --os-variant ubuntu24.04 --import --disk vol=default/anima-meeting-ubuntu.qcow2,bus=virtio \
     --disk vol=default/anima-meeting-ubuntu-cidata.iso,device=cdrom --network network=default,model=virtio \
     --graphics none --noautoconsole --autostart
   ```
2. Copy `deploy/meeting/ubuntu/` to `~/stage` in the VM and run `bash ~/stage/setup.sh` (it installs the packages,
   Google Chrome and Zoom, the units and the helper).
3. On `linux-host`, install `ubuntu/host/anima-meeting-ubuntu-tunnel.service` as a systemd user unit (set the VM's
   address in it; it uses the key `~/.config/anima-meeting/ubuntu_vm_ed25519`) and enable it. Enable lingering for
   that user so it runs without a login.
4. On the controller, write `bodies.json` (see `config/bodies.example.json`; `animas` lists who joins with this body)
   and run `anima-meeting doctor`.

## Windows body

The body is a Windows 11 VM under libvirt on a Linux machine (here `linux-host`), reached and forwarded the same way as
the Ubuntu body (`ssh -J linux-host`, a reverse tunnel for port 18500 run by `linux-host`). The VM's login shell is
`cmd.exe`, so the controller passes the arguments of `anima-meeting-body` base64-encoded instead of quoting them.

An ssh session on Windows cannot open windows on the desktop, so the helper does everything that needs the desktop:
it runs in the desktop session of the user `anima` (the scheduled task `AnimaMeetingControl`, started at logon; the
VM logs in automatically and never locks) and, besides the usual API, starts and stops Zoom, the bridge page's Chrome
and the camera feed when the ssh commands ask (only for requests without an `Origin`, so the bridge page cannot).

What runs inside the VM (`windows/setup.ps1` installs it; it can be run again at any time):

- Zoom for Windows (MSI, no automatic updates) with policies for computer audio, the system default devices and no
  video preview; Google Chrome for the bridge page; Python with `uiautomation`, `pycaw`, `pyvirtualcam`,
  `websockets`, Pillow, numpy and psutil;
- sound: two [VB-Audio](https://vb-audio.com/Cable/) cables (donationware). Zoom's speaker → "Hi-Fi Cable Input" →
  the page's microphone "Hi-Fi Cable Output"; the page's voice → "CABLE Input" → Zoom's microphone "CABLE Output".
  Zoom uses the Windows default devices, which the helper keeps on these two;
- camera: the bridge page's picture, taken with the Chrome DevTools screencast at 1280x720 (so Zoom covering the
  page's window does not matter), sent to OBS Studio's virtual camera with `pyvirtualcam` (OBS is installed for its
  camera driver and never runs);
- Zoom's buttons: the helper reads the mic and camera state and the participants from the names of the video tiles
  ("Video content Alice(Me), Computer audio unmuted,Video on") and presses the toolbar's buttons through UI
  Automation. Zoom hides the toolbar from UI Automation while the pointer rests; if it is missing, the helper presses
  Alt once in the meeting window (Zoom's "always show meeting controls"). Zoom is started with the meeting's
  `zoommtg:` link the way Windows' own handler does (`Zoom.exe "--url=…"`);
- `windows/body.py`, installed in `%USERPROFILE%\.local\share\anima-meeting\` with the command
  `%USERPROFILE%\.local\bin\anima-meeting-body.cmd`: the helper (`serve`), the camera feed (`camera`) and the
  commands the controller calls over ssh (`join`, `leave`, `status`, `doctor`, `shot`, `ctl`, …).

Tried with Windows 11 Enterprise LTSC 2024 (evaluation) and Zoom Workplace 7.2.5, with the `frames` face.

Steps:

1. On `linux-host`, create the VM with `windows/vm/create-vm.sh <windows.iso> <public keys>…` (UEFI with Secure Boot,
   a TPM 2.0, and only devices Windows has drivers for: SATA, e1000e, standard VGA at 1920x1080). It installs Windows
   unattended (`vm/autounattend.xml`: local administrator `anima` with a generated password kept in
   `~/.config/anima-meeting/windows_vm_password`, automatic logon, no OOBE) and at first logon `vm/firstboot.ps1`
   turns on the OpenSSH server with the given keys and turns off the lock screen and sleep. Give it the controller's
   key and `linux-host`'s key. When ssh answers, remove the answer ISO (it holds the password; the script prints
   how) and mark the VM to start with the host (`virsh autostart`). Windows needs a licence: the Windows 11
   Enterprise LTSC evaluation ISO runs for 90 days and is meant for trying this out.
2. Copy `deploy/meeting/windows/` into the VM (`scp -r`) and run
   `powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1` there over ssh.
3. On `linux-host`, install `windows/host/anima-meeting-windows-tunnel.service` as a systemd user unit (set the VM's
   address in it; it uses the key `~/.config/anima-meeting/windows_vm_ed25519`) and enable it.
4. On the controller, add the body to `bodies.json` with `"kind": "windows"` (see `config/bodies.example.json`) and
   run `anima-meeting doctor`.

## Face server (optional)

`face/face_server.py` is the server side of `server/static/meeting/face-stream.js`: the bridge page sends the Anima's
voice in 0.96-second windows over a WebSocket and gets back the video frames for each window. It runs in Docker on a
machine with an NVIDIA GPU, started and stopped by the controller over ssh for each meeting (one container and port
per body). Faces (`meeting.json` `face`, or `anima-meeting face <anima> <mode>`):

- `frames` (default): no server; the Anima's usual picture with a moving mouth;
- `loop`: an idle loop (blinks, breathing, small head movements, made once per picture with LivePortrait) with the
  mouth redrawn by MuseTalk 1.5 only while the Anima speaks (`face/face_loop.py`);
- `flashhead`: a talking-head video generated from the voice with SoulX-FlashHead.

Requirements on the GPU machine: Docker with the NVIDIA container toolkit, and the images and model folders named in
`face.json` (`image`/`repo` for `flashhead`, `loop_image`/`loop_repo` for `loop`). Building those images is not
covered here yet. The loop uses InsightFace for face detection, whose models are licensed for non-commercial use
only — replace it before any commercial use. If the server is not ready the page keeps the `frames` face, so a meeting
never waits for it.

## Ports

| Port | Where | What |
|---|---|---|
| 18500 | body (forwarded) | the AnimaWorks server |
| 18510 | body | the helper |
| 18511 | controller | the macOS VM's helper, forwarded |
| 18520, 18521, … | GPU machine | the face server, one per body |
| 9337 | body | Chrome's DevTools port for the bridge page (localhost only; on Windows also the camera's source) |
