#!/usr/bin/env python3
"""anima-meeting-body — the Ubuntu meeting body (runs inside the libvirt VM anima-meeting-ubuntu on linux-host)

  serve                                  Zoom button helper (127.0.0.1:18510, same API as the macOS helper
                                         AnimaMeetingControl; run by systemd --user anima-meeting-control.service)
  join <anima> <zoom-url> [title] [--face=JSON]  meeting page (Chrome on :98) → camera (:98 → /dev/video10)
                                         → Zoom (:99)
  leave                                  leave Zoom, close the meeting page and the camera
  status | doctor                        current state | check that every part is in place
  shot <file>                            capture the meeting page, the camera picture and the Zoom meeting window
                                         (<file>, plus -camera and -zoom variants)
  mic [on|off] | video [on|off] | dismiss | audio
  ctl <GET|POST> <path>                  send one request to the helper and print the JSON (used by the controller)
  locked | bridge-pid | mkdir <anima> | rm-shot <file>   small queries used by the controller

Called over ssh by the anima-meeting controller CLI (~/.local/bin/anima-meeting, entry "ubuntu" in
~/.config/anima-meeting/bodies.json). The controller handles schedules, ticks and notifying the anima;
this VM is only the Zoom body.

How it works (everything inside this VM):
  Screens  Xvfb :99 (Zoom, 1920x1080, openbox) and :98 (meeting page only, 1280x720 = exactly the camera picture,
           no window manager)
  Audio    Zoom speaker → anima_ears (AnimaEars) → meeting-page mic anima_ears_mic (AnimaEarsMic)
           meeting-page voice → anima_mouth (AnimaMouth) → Zoom mic anima_mouth_mic (AnimaMouthMic)
           (PulseAudio null sinks and remapped sources; every few seconds the helper checks where Zoom and Chrome
           send and take audio, and fixes it)
  Camera   ffmpeg (anima-camera.service) streams the :98 screen into v4l2loopback /dev/video10 "Anima Camera"
  Buttons  reads and presses the buttons in Zoom's windows through AT-SPI (Zoom is started with
           QT_LINUX_ACCESSIBILITY_ALWAYS_ON=1)
  Board    a second Chrome on :99 (Zoom shares windows of its own screen only) shows /meeting-board.html. The
           meeting page hands the Anima's Markdown to the helper (POST /board), which puts it in that window, and
           then asks for the window to be shared (POST /share: Zoom's share picker, the window, Share). Zoom for
           Linux sends the whole screen with everything but the shared window masked, and blacks out its own windows
           where they lie over it: while shared the board fills the screen, and Zoom's sharing toolbar, preview,
           video strip and annotation button are moved off the screen or hidden
           Zoom also hides the meeting window while it shares: the helper brings it back ("Show meeting") and
           keeps it under the board, so the chat, the participants, Leave and the picture of the meeting the Anima
           looks at (read through Composite, as the window is covered) go on working
  Meeting page  http://127.0.0.1:18500/meeting.html (port 18500 in the VM is forwarded with ssh -R to animaworks
                on linux-host, by anima-meeting-ubuntu-tunnel.service under systemd --user on linux-host)
Rebuild: copy deploy/meeting/ubuntu/ (setup.sh, units/, this body.py) into the VM and run setup.sh
"""

from __future__ import annotations

import base64
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOME = Path.home()
RUN = f"/run/user/{os.getuid()}"
ANIMAS = HOME / ".animaworks/animas"
SERVER = "http://127.0.0.1:18500"
PORT = 18510
CONTROL = f"http://127.0.0.1:{PORT}"
CONF = HOME / ".config/anima-meeting"
TOKEN_FILE = CONF / "control.token"
FACE_TOKEN = CONF / "face.token"
STATE = HOME / ".local/state/anima-meeting"
BROWSER_DIR = STATE / "browser"
CURRENT = STATE / "current.json"
CDP_PORT = 9337
BOARD_DIR = STATE / "board"  # the board window's own Chrome profile (it runs on Zoom's screen)
BOARD_CDP_PORT = 9338
BOARD_RECT = (
    0,
    0,
    1280,
    720,
)  # x, y, w, h on :99 while not shared (under the meeting window); full screen while shared
# Zoom's windows over the shared screen: the first is moved off the screen (its Stop share button is still needed, and
# the preview follows it), the others are hidden (Zoom shows them again at the next share)
SHARE_MOVE, SHARE_HIDE = ("as_toolbar",), ("annotate_toolbar", "zoom_linux_float_video_window")
SHARE_PICKER = "Select a window or an application that you want to share"
SHARE_STOP = ("stop share", "stop sharing")
SHARE_BAR = "as_toolbar"  # the frame of Zoom's toolbar while sharing
SHARE_MEETING = "Show meeting"  # on that toolbar: brings the hidden meeting window back ("Hide meeting" once shown)
ZOOM_DISPLAY, PAGE_DISPLAY = ":99", ":98"
PAGE_SIZE = (1280, 720)
EARS_SINK, EARS_MIC = "anima_ears", "anima_ears_mic"  # Zoom speaker → meeting-page mic
MOUTH_SINK, MOUTH_MIC = "anima_mouth", "anima_mouth_mic"  # meeting-page voice → Zoom mic
PAGE_MIC, PAGE_SPEAKER = "AnimaEarsMic", "AnimaMouth"  # the meeting page picks devices by these names
CAMERA_DEV = "/dev/video10"
ZOOM_BIN = "/usr/bin/zoom"
CHROME_BIN = "/usr/bin/google-chrome"
ALLOWED_ORIGINS = {"http://127.0.0.1:18500", "http://localhost:18500"}
ANIMA_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,40}")
MEETING_TITLES = ("Meeting", "Zoom Meeting", "Zoom ミーティング", "ミーティング")
# Buttons that are safe to press in dialogs (earlier ones first): recording, transcription and AI notices,
# joining audio, etc.
SAFE_BUTTONS = (
    "Join with Computer Audio",
    "Join Audio by Computer",
    "Got it",
    "Got It",
    "OK",
    "Ok",
    "Continue",
    "Done",
    "Not now",
    "Later",
    "Maybe later",
    "No thanks",
    "No, thanks",
    "Dismiss",
    "Skip",
    "Close",
)


def log(*parts: object) -> None:
    print(time.strftime("%H:%M:%S"), *parts, file=sys.stderr, flush=True)


def die(*parts: object) -> None:
    log(*parts)
    sys.exit(1)


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def env_for(display: str, **extra: str) -> dict:
    e = dict(os.environ)
    e.update(DISPLAY=display, XDG_RUNTIME_DIR=RUN, DBUS_SESSION_BUS_ADDRESS=f"unix:path={RUN}/bus", **extra)
    return e


def run(cmd: list[str], timeout: float = 30, display: str = ZOOM_DISPLAY, **kw) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            cmd, capture_output=True, text=kw.pop("text", True), timeout=timeout, env=env_for(display), **kw
        )
    except (OSError, subprocess.SubprocessError) as e:
        return subprocess.CompletedProcess(cmd, 127, "", str(e))


def processes(pattern: str) -> list[tuple[int, str]]:
    out = run(["ps", "-eo", "pid=,args="]).stdout
    found = []
    for line in out.splitlines():
        pid, _, command = line.strip().partition(" ")
        if pattern in command and pid.isdigit():
            found.append((int(pid), command))
    return found


def unit_active(unit: str) -> bool:
    return run(["systemctl", "--user", "is-active", unit]).stdout.strip() == "active"


# ── Requests to the helper (from the CLI) ──────────────────────


def token() -> str:
    try:
        return TOKEN_FILE.read_text().strip()
    except OSError:
        return ""


def control(method: str, path: str, timeout: float = 20) -> dict:
    req = urllib.request.Request(CONTROL + path, method=method, headers={"X-Anima-Meeting-Token": token()})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            return {**json.loads(res.read() or b"{}"), "_status": res.status}
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read() or b"{}")
        except ValueError:
            body = {}
        return {**body, "_status": e.code}
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
        return {"error": str(e), "_status": 0}


def _query(**params: str) -> str:
    return urllib.parse.urlencode(params, quote_via=urllib.parse.quote)


# ── Zoom windows (AT-SPI) ─────────────────────────────────────


class Zoom:
    """Reads and presses Zoom's windows through AT-SPI. One call at a time (lock)."""

    def __init__(self) -> None:
        import gi

        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi

        self.A = Atspi
        self.S = Atspi.StateType
        self.lock = threading.Lock()
        try:
            Atspi.set_timeout(4000, 15000)  # a frozen Zoom must not hang the whole helper
        except Exception:  # noqa: BLE001
            pass

    # Small helpers
    def name(self, n) -> str:
        try:
            return n.get_name() or ""
        except Exception:  # noqa: BLE001
            return ""

    def role(self, n) -> str:
        try:
            return n.get_role_name() or ""
        except Exception:  # noqa: BLE001
            return ""

    def desc(self, n) -> str:
        try:
            return n.get_description() or ""
        except Exception:  # noqa: BLE001
            return ""

    def has(self, n, state) -> bool:
        try:
            return n.get_state_set().contains(state)
        except Exception:  # noqa: BLE001
            return False

    def showing(self, n) -> bool:
        return self.has(n, self.S.SHOWING)

    def children(self, n) -> list:
        try:
            count = n.get_child_count()
        except Exception:  # noqa: BLE001
            return []
        out = []
        for i in range(min(count, 2000)):
            try:
                c = n.get_child_at_index(i)
            except Exception:  # noqa: BLE001
                c = None
            if c is not None:
                out.append(c)
        return out

    def walk(self, root, limit: int = 5000):
        stack, seen = [root], 0
        while stack and seen < limit:
            n = stack.pop()
            seen += 1
            yield n
            stack.extend(reversed(self.children(n)))

    def find(self, root, pred, limit: int = 5000):
        for n in self.walk(root, limit):
            try:
                if pred(n):
                    return n
            except Exception:  # noqa: BLE001
                pass
        return None

    def press(self, n) -> bool:
        if n is None:
            return False
        try:
            return bool(self.A.Action.do_action(n, 0))
        except Exception:  # noqa: BLE001
            return False

    def app(self):
        d = self.A.get_desktop(0)
        try:
            d.clear_cache()
        except Exception:  # noqa: BLE001
            pass
        for a in self.children(d):
            if self.name(a) == "zoom":
                try:
                    a.set_cache_mask(self.A.Cache.NONE)
                except Exception:  # noqa: BLE001
                    pass
                try:
                    a.clear_cache()
                except Exception:  # noqa: BLE001
                    pass
                return a
        return None

    def frames(self) -> list:
        a = self.app()
        return self.children(a) if a is not None else []

    def meeting(self):
        for f in self.frames():
            if self.name(f) in MEETING_TITLES and self.showing(f):
                return f
        return None

    def sharing_bar(self):
        """Zoom's toolbar while it shares a window. The meeting window is hidden then, and this bar has its mic and
        video buttons (but no Leave)."""
        for f in self.frames():
            if self.name(f) == SHARE_BAR and self.showing(f):
                return f
        return None

    def controls(self):
        """Where the mic and video buttons are now: the meeting window, or the sharing toolbar while sharing."""
        m = self.meeting()
        return m if m is not None else self.sharing_bar()

    def toolbar(self, m) -> dict:
        """Buttons in the meeting window's bottom toolbar: mic (Mute/Unmute), video, leave, chat, view, join_audio."""
        found: dict = {}
        for n in self.walk(m, 4000):
            if self.role(n) != "push button":
                continue
            nm = self.name(n)
            if nm in ("Mute", "Unmute") and "mic" not in found:
                if any(self.name(c).startswith("Audio Settings") for c in self.children(n)):
                    found["mic"] = n
            elif nm in ("Stop video", "Start video") and "video" not in found:
                if any(self.name(c).startswith("Video Settings") for c in self.children(n)):
                    found["video"] = n
            elif nm in ("Join Audio", "Join audio", "Join Audio/Video") and self.showing(n):
                found.setdefault("join_audio", n)
            elif nm == "Leave" and self.showing(n):
                found.setdefault("leave", n)
            elif nm == "Chat" and any(self.name(c).startswith("more options for chat") for c in self.children(n)):
                found.setdefault("chat", n)
            elif nm == "View" and self.showing(n):
                found.setdefault("view", n)
            if all(k in found for k in ("mic", "video", "leave", "chat", "view")):
                break
        return found

    # Reading
    def state(self, debug: bool = False) -> dict:
        out: dict = {"ax": True, "zoom": zoom_running(), "meeting": False, "muted": None, "video": None, "audio": None}
        if not out["zoom"]:
            return out
        m = self.controls()
        tb = self.toolbar(m) if m is not None else {}
        if "leave" in tb or (m is not None and self.name(m) == SHARE_BAR):
            out["meeting"] = True
            out["sharing"] = self.sharing_bar() is not None
            if "mic" in tb:
                out["audio"] = True
                out["muted"] = self.name(tb["mic"]) == "Unmute"
            elif "join_audio" in tb:
                out["audio"] = False
            if "video" in tb:
                out["video"] = self.name(tb["video"]) == "Stop video"
        if debug:
            out["windows"] = [
                {
                    "title": self.name(f),
                    "showing": self.showing(f),
                    "buttons": sorted(
                        {
                            self.name(b)
                            for b in self.walk(f, 3000)
                            if self.role(b) == "push button" and self.showing(b) and self.name(b)
                        }
                    ),
                }
                for f in self.frames()
                if self.showing(f)
            ]
        return out

    def settle(self, changed) -> dict:
        s = self.state()
        for _ in range(30):
            if changed(s):
                break
            time.sleep(0.1)
            s = self.state()
        return s

    def participants(self) -> list[dict]:
        """From the gallery tiles ("video item <name>[ Active Speaker]"). Mute state only when a Mute/Unmute
        button can be read in that tile or in the participants panel (otherwise null)."""
        m = self.meeting()
        if m is None:
            return []
        people: dict[str, dict] = {}
        for n in self.walk(m, 6000):
            if self.role(n) != "push button":
                continue
            nm = self.name(n).strip()
            if not nm.startswith("video item "):
                continue
            name = nm[len("video item ") :]
            for suffix in (" Active Speaker", " active speaker", " Pinned", " Spotlighted"):
                if name.endswith(suffix):
                    name = name[: -len(suffix)]
            name = name.strip()
            if not name or name in people:
                continue
            muted = None
            for c in self.children(n):
                label = self.name(c)
                if label in ("Mute", "Unmute") and self.role(c) == "push button":
                    # Own tile: the button shows what pressing it does → "Unmute" means muted now
                    muted = label == "Unmute"
                elif re.search(r"\bmuted\b", label, re.I):
                    muted = not re.search(r"\bunmuted\b", label, re.I)
            people[name] = {"name": name, "muted": muted}
        # If the participants panel is open, read its rows too ("<name>" / "<name>(Me)")
        for n in self.walk(m, 6000):
            if self.role(n) != "label" or not self.showing(n):
                continue
            kids = self.children(n)
            if len(kids) < 20 or not any(self.name(k).endswith("Profile Button") for k in kids[:2]):
                continue
            name = re.sub(r"\s*\((Me|Host|Co-host|Guest)\)", "", self.name(n)).strip()
            if not name:
                continue
            muted = None
            for k in kids:
                if (
                    self.role(k) == "push button"
                    and self.showing(k)
                    and self.name(k) in ("Mute", "Unmute", "Ask to Unmute")
                ):
                    muted = self.name(k) != "Mute"
            row = people.setdefault(name, {"name": name, "muted": None})
            if muted is not None:
                row["muted"] = muted
        return list(people.values())

    # Pressing
    def set_mic(self, want_on: bool) -> tuple[int, dict]:
        s = self.state()
        if not s["meeting"]:
            return 409, {**s, "error": "not in a meeting"}
        tb = self.toolbar(self.controls())
        changed = False
        if want_on and s["audio"] is False and tb.get("join_audio"):
            # Audio not connected: "Join Audio" → "Join with Computer Audio"
            if self.press(tb["join_audio"]):
                time.sleep(1.5)
                self.dismiss()
                s = self.settle(lambda st: st["audio"])
                tb = self.toolbar(self.controls()) if s["meeting"] else {}
        if want_on and s["muted"] is True:
            changed = self.press(tb.get("mic"))
        elif not want_on and s["muted"] is False:
            changed = self.press(tb.get("mic"))
        if changed:
            s = self.settle(lambda st: st["muted"] is (not want_on))
        return 200, {**s, "changed": changed}

    def set_video(self, want_on: bool) -> tuple[int, dict]:
        s = self.state()
        if not s["meeting"]:
            return 409, {**s, "error": "not in a meeting"}
        tb = self.toolbar(self.controls())
        changed = False
        if want_on and s["video"] is False or not want_on and s["video"] is True:
            changed = self.press(tb.get("video"))
        if changed:
            s = self.settle(lambda st: st["video"] is want_on)
        return 200, {**s, "changed": changed}

    def dismiss(self) -> list[str]:
        pressed = []
        for f in self.frames():
            title = self.name(f)
            if not self.showing(f) or title in MEETING_TITLES or title in ("Leave meeting panel",):
                continue
            if len(self.children(f)) > 40:  # Zoom's home window
                continue
            buttons = {
                self.name(b): b
                for b in self.walk(f, 600)
                if self.role(b) == "push button" and self.showing(b) and self.name(b) in SAFE_BUTTONS
            }
            for label in SAFE_BUTTONS:
                if label in buttons and self.press(buttons[label]):
                    pressed.append(f"{title}: {label}")
                    break
        return pressed

    def chat(self, text: str) -> tuple[int, dict]:
        text = text.strip()
        if not text:
            return 400, {"posted": False, "error": "empty text"}
        m = self.meeting()
        if m is None:
            return 409, {"posted": False, "error": "not in a meeting"}

        def box_of(m):
            return self.find(
                m,
                lambda n: (
                    self.role(n) == "text"
                    and self.desc(n) == "Editor"
                    and self.showing(n)
                    and self.name(n).startswith("Message")
                ),
            )

        box = box_of(m)
        if box is None:
            if not self.press(self.toolbar(m).get("chat")):
                return 409, {"posted": False, "error": "no chat in this meeting"}
            for _ in range(30):
                time.sleep(0.1)
                box = box_of(m)
                if box is not None:
                    break
        if box is None:
            return 500, {"posted": False, "error": "the chat box did not appear"}
        try:
            self.A.EditableText.set_text_contents(box, text)
        except Exception as e:  # noqa: BLE001
            return 500, {"posted": False, "error": f"could not type into the chat box: {e}"}
        time.sleep(0.2)
        send = self.find(m, lambda n: self.role(n) == "push button" and self.name(n) == "Send" and self.showing(n))
        self.press(send)

        def remaining() -> str:
            try:
                return self.A.Text.get_text(box, 0, -1) or ""
            except Exception:  # noqa: BLE001
                return ""

        for _ in range(20):
            if not remaining().strip():
                return 200, {"posted": True}
            time.sleep(0.1)
        return 500, {"posted": False, "error": "the message stayed in the chat box"}

    def leave(self) -> dict:
        was = zoom_running()
        left = False
        if self.meeting() is None and self.sharing_bar() is not None:
            self.share_stop()  # the Leave button is in the meeting window, which is hidden while sharing
        m = self.meeting()
        if m is not None and self.press(self.toolbar(m).get("leave")):
            for _ in range(20):
                time.sleep(0.15)
                panel = next((f for f in self.frames() if self.name(f) == "Leave meeting panel"), None)
                if panel is not None:
                    b = self.find(
                        panel,
                        lambda n: (
                            self.role(n) == "push button"
                            and self.name(n) in ("Leave meeting", "Leave Meeting", "Leave")
                        ),
                    )
                    left = self.press(b)
                    break
            time.sleep(1.5)
        quit_zoom()
        return {"left": was, "graceful": left, "zoom": zoom_running()}

    def gallery(self) -> bool:
        """View → Gallery (participants shown with their names). If already in gallery view, just close the menu."""
        m = self.meeting()
        if m is None:
            return False
        if not self.press(self.toolbar(m).get("view")):
            return False
        item = None
        for _ in range(20):
            time.sleep(0.15)
            menu = next((f for f in self.frames() if self.name(f) == "menu window" and self.showing(f)), None)
            if menu is not None:
                item = self.find(
                    menu,
                    lambda n: (
                        self.role(n) in ("check box", "radio menu item", "check menu item", "menu item")
                        and self.name(n) == "Gallery"
                    ),
                )
                break
        if item is None:
            run(["xdotool", "key", "Escape"])
            return False
        if self.has(item, self.S.CHECKED):
            run(["xdotool", "key", "Escape"])
            return True
        return self.press(item)

    def stop_share_button(self):
        for f in self.frames():
            if not self.showing(f):
                continue
            n = self.find(
                f,
                lambda n: self.role(n) == "push button" and self.name(n).lower() in SHARE_STOP and self.showing(n),
                3000,
            )
            if n is not None:
                return n
        return None

    def meeting_under_board(self, title: str) -> bool:
        """Zoom hides the meeting window while it shares; "Show meeting" on the sharing toolbar brings it back. Under
        the board it stays out of the shared picture, and the chat, the participants, Leave and the anima's view of
        the meeting work as they do without a share."""
        bar = self.sharing_bar()
        button = bar and self.find(bar, lambda n: self.role(n) == "push button" and self.name(n) == SHARE_MEETING)
        if not button or not self.press(button):
            return False
        for _ in range(40):
            time.sleep(0.1)
            wid = meeting_window_id()
            if wid:
                run(["wmctrl", "-i", "-r", wid, "-b", "add,below"])
                maximize_meeting()
                board_layer(title, front=True)
                return True
        return False

    def share_picker(self):
        return next((f for f in self.frames() if self.name(f) == SHARE_PICKER and self.showing(f)), None)

    def share(self, title: str) -> tuple[int, dict]:
        """Share the window titled `title` (the board): Zoom's Share button, the window in the picker, Share."""
        if not title:
            return 400, {"shared": False, "error": "title=<window title>"}
        m = self.meeting()
        if self.stop_share_button() is not None:
            board_layer(title, front=True)
            return 200, {"shared": True, "already": True}
        if m is None:
            return 409, {"shared": False, "error": "not in a meeting"}
        picker = self.share_picker()
        if picker is None:
            button = self.find(
                m,
                lambda n: (
                    self.role(n) == "push button"
                    and self.name(n) == "Share"
                    and any("Share sub menu" in self.name(c) for c in self.children(n))
                ),
            )
            if button is None or not self.press(button):
                return 500, {"shared": False, "error": "no Share button in the meeting window"}
            for _ in range(20):
                time.sleep(0.3)
                picker = self.share_picker()
                if picker is not None:
                    break
        if picker is None:
            return 409, {"shared": False, "error": "the share picker did not open (may participants share?)"}
        item = self.find(picker, lambda n: self.role(n) == "filler" and self.name(n) == title)
        if item is None:
            seen = [self.name(n) for n in self.walk(picker, 600) if self.role(n) == "filler" and self.name(n)]
            run(["xdotool", "key", "Escape"])
            return 404, {"shared": False, "error": f"no window {title} in the share picker", "windows": seen}
        try:  # the picker's items have no action: click the middle of the item
            e = item.get_extents(self.A.CoordType.SCREEN)
            run(["xdotool", "mousemove", str(e.x + e.width // 2), str(e.y + e.height // 2), "click", "1"])
        except Exception as e:  # noqa: BLE001
            return 500, {"shared": False, "error": f"cannot choose the window: {e}"}
        time.sleep(0.5)
        go = self.find(
            picker, lambda n: self.role(n) == "push button" and self.name(n).startswith("Share") and self.showing(n)
        )
        if go is None or not self.press(go):
            return 500, {"shared": False, "error": "no Share button in the picker"}
        for _ in range(30):
            time.sleep(0.3)
            if self.stop_share_button() is not None:
                board_layer(title, front=True)
                run(["xdotool", "mousemove", "1919", "1079"])
                self.meeting_under_board(title)
                clear_shared_screen()
                return 200, {"shared": True}
        return 500, {"shared": False, "error": "the share did not start"}

    def share_stop(self, title: str = "") -> tuple[int, dict]:
        button = self.stop_share_button()
        if button is None:
            return 200, {"stopped": True, "already": True}
        self.press(button)
        for _ in range(20):
            time.sleep(0.3)
            if self.stop_share_button() is None:
                if title:
                    board_layer(title, front=False)
                run(["wmctrl", "-i", "-r", meeting_window_id(), "-b", "remove,below"])
                maximize_meeting()  # Zoom brings the meeting window back at its normal size
                return 200, {"stopped": True}
        return 500, {"stopped": False, "error": "the share did not stop"}

    def press_named(self, title: str, roles: tuple[str, ...] | None = None) -> bool:
        for f in self.frames():
            if not self.showing(f):
                continue
            n = self.find(
                f, lambda n: self.name(n) == title and self.showing(n) and (roles is None or self.role(n) in roles)
            )
            if n is not None:
                return self.press(n)
        return False

    def tree(self, window: str = "", depth: int = 14, budget: int = 4000) -> list[dict]:
        left = [budget]

        def node(n, d: int) -> dict:
            left[0] -= 1
            out = {"role": self.role(n), "title": self.name(n), "desc": self.desc(n), "showing": self.showing(n)}
            if d < depth and left[0] > 0:
                kids = [node(c, d + 1) for c in self.children(n) if left[0] > 0]
                if kids:
                    out["children"] = kids
            return out

        return [node(f, 0) for f in self.frames() if not window or window in self.name(f)]


ZOOM: Zoom | None = None


def zoom_running() -> bool:
    return bool(processes("/opt/zoom/zoom"))


def zoom_pids() -> list[int]:
    """Zoom's local launcher (/usr/bin/zoom → ZoomLauncher) and the processes under /opt/zoom/."""
    return [
        pid
        for pid, c in processes("zoom")
        if c.split() and (c.split()[0].startswith("/opt/zoom/") or c.split()[0] in ("zoom", ZOOM_BIN))
    ]


def quit_zoom() -> None:
    if unit_active("anima-zoom.service"):
        run(["systemctl", "--user", "stop", "anima-zoom.service"], timeout=30)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        pids = zoom_pids()
        if not pids:
            break
        for pid in pids:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        for _ in range(30):
            time.sleep(0.2)
            if not zoom_pids():
                break
    run(["systemctl", "--user", "reset-failed", "anima-zoom.service"])


def meeting_window_id() -> str:
    for title in MEETING_TITLES:
        out = run(["xdotool", "search", "--onlyvisible", "--name", f"^{re.escape(title)}$"]).stdout.split()
        if out:
            return out[0]
    return ""


def window_picture(wid: str, out: str, *convert: str) -> subprocess.CompletedProcess:
    """A picture of the meeting window. While the board is shared the window lies under the board, and X has the
    pixels of a covered window only while the window is redirected (Composite): `grab` does that."""
    if run(["xdotool", "search", "--onlyvisible", "--name", f"^{SHARE_BAR}$"]).stdout.split():
        return run([sys.executable, __file__, "grab", wid, out, *convert], timeout=30)
    return run(["import", "-silent", "-window", wid, *convert, out], timeout=30)


def cmd_grab(wid: int, out: str, convert: list[str]) -> None:
    import ctypes

    class XImage(ctypes.Structure):
        _fields_ = [(k, ctypes.c_int) for k in ("width", "height", "xoffset", "format")]
        _fields_ += [("data", ctypes.c_void_p)]
        _fields_ += [(k, ctypes.c_int) for k in ("byte_order", "unit", "bit_order", "pad", "depth", "bytes_per_line")]

    x, composite = ctypes.CDLL("libX11.so.6"), ctypes.CDLL("libXcomposite.so.1")
    x.XOpenDisplay.restype = ctypes.c_void_p
    x.XGetImage.restype = ctypes.POINTER(XImage)
    x.XGetImage.argtypes = [ctypes.c_void_p, ctypes.c_ulong, *[ctypes.c_int] * 2, *[ctypes.c_uint] * 2]
    x.XGetImage.argtypes += [ctypes.c_ulong, ctypes.c_int]
    x.XGetGeometry.argtypes = [ctypes.c_void_p, ctypes.c_ulong, *[ctypes.c_void_p] * 7]
    composite.XCompositeRedirectWindow.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int]
    composite.XCompositeNameWindowPixmap.restype = ctypes.c_ulong
    composite.XCompositeNameWindowPixmap.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    display = x.XOpenDisplay(ZOOM_DISPLAY.encode())
    if not display:
        die("Cannot open the display", ZOOM_DISPLAY)
    composite.XCompositeRedirectWindow(display, wid, 0)  # until this process ends
    x.XSync(ctypes.c_void_p(display), 0)
    time.sleep(0.6)  # Zoom draws the window again
    root, n, w, h = ctypes.c_ulong(), ctypes.c_int(), ctypes.c_uint(), ctypes.c_uint()
    x.XGetGeometry(display, wid, *[ctypes.byref(v) for v in (root, n, n, w, h, n, n)])
    image = x.XGetImage(display, composite.XCompositeNameWindowPixmap(display, wid), 0, 0, w, h, 0xFFFFFFFF, 2)
    if not image:
        die("Cannot read the window", wid)
    raw = ctypes.string_at(image.contents.data, image.contents.bytes_per_line * image.contents.height)
    size = f"{image.contents.bytes_per_line // 4}x{image.contents.height}"
    cmd = ["convert", "-size", size, "-depth", "8", "bgra:-", "-alpha", "off", *convert, out]
    sys.exit(subprocess.run(cmd, input=raw, timeout=30, check=False).returncode)


def screen_jpeg() -> tuple[int, dict]:
    wid = meeting_window_id()
    if not wid:
        return 409, {"error": "no meeting window"}
    out = STATE / "screen.jpg"
    STATE.mkdir(parents=True, exist_ok=True)
    done = window_picture(wid, f"jpeg:{out}", "-resize", "1600x>", "-quality", "70")
    if done.returncode != 0 or not out.is_file():
        return 500, {"error": "capture failed: " + done.stderr.strip()[-200:]}
    size = run(["identify", "-format", "%w %h", str(out)]).stdout.split()
    data = out.read_bytes()
    return 200, {
        "media_type": "image/jpeg",
        "data": base64.b64encode(data).decode(),
        "width": int(size[0]) if size else 0,
        "height": int(size[1]) if len(size) > 1 else 0,
    }


# ── Audio routing ────────────────────────────────────────────


def pactl_json(*what: str) -> list[dict]:
    done = run(["pactl", "-f", "json", "list", *what], timeout=15)
    try:
        data = json.loads(done.stdout or "[]")
        return data if isinstance(data, list) else []
    except ValueError:
        return []


def fix_audio() -> list[str]:
    """Zoom: speaker = anima_ears, mic = anima_mouth_mic. Chrome (meeting page): voice = anima_mouth,
    mic = anima_ears_mic. Moves any stream routed elsewhere (returns what was moved)."""
    sinks = {s.get("index"): s.get("name") for s in pactl_json("sinks")}
    sources = {s.get("index"): s.get("name") for s in pactl_json("sources")}
    moved = []
    for si in pactl_json("sink-inputs"):
        binary = str((si.get("properties") or {}).get("application.process.binary") or "")
        want = EARS_SINK if binary == "zoom" else MOUTH_SINK if binary in ("chrome", "google-chrome") else None
        if want and sinks.get(si.get("sink")) != want:
            if run(["pactl", "move-sink-input", str(si["index"]), want]).returncode == 0:
                moved.append(f"{binary} audio → {want}")
    for so in pactl_json("source-outputs"):
        binary = str((so.get("properties") or {}).get("application.process.binary") or "")
        want = MOUTH_MIC if binary == "zoom" else EARS_MIC if binary in ("chrome", "google-chrome") else None
        if want and sources.get(so.get("source")) != want:
            if run(["pactl", "move-source-output", str(so["index"]), want]).returncode == 0:
                moved.append(f"{binary} mic → {want}")
    return moved


def audio_summary() -> str:
    sinks = {s.get("index"): s.get("name") for s in pactl_json("sinks")}
    sources = {s.get("index"): s.get("name") for s in pactl_json("sources")}
    parts = []
    for si in pactl_json("sink-inputs"):
        b = (si.get("properties") or {}).get("application.process.binary")
        if b:
            parts.append(f"{b}→{sinks.get(si.get('sink'))}")
    for so in pactl_json("source-outputs"):
        b = (so.get("properties") or {}).get("application.process.binary")
        if b:
            parts.append(f"{b}←{sources.get(so.get('source'))}")
    return ", ".join(sorted(set(parts))) or "(no streams)"


# ── Helper (HTTP) ─────────────────────────────────────────────


def handle(method: str, path: str, q: dict) -> tuple[int, dict]:
    z = ZOOM
    if path == "/windows":
        return 200, {"windows": []}
    if (method, path) == ("GET", "/screen"):
        return screen_jpeg()
    if (method, path) == ("POST", "/board"):
        return board_show(q.get("_body", ""))
    if z is None:
        return 503, {"error": "AT-SPI is not available"}
    with z.lock:
        if (method, path) == ("POST", "/share"):
            return z.share(q.get("title", ""))
        if (method, path) == ("POST", "/share-stop"):
            return z.share_stop(read_json(CURRENT).get("board") or "")
        if (method, path) == ("GET", "/state"):
            return 200, z.state(debug=q.get("debug") == "1")
        if (method, path) == ("GET", "/participants"):
            if not z.state()["meeting"]:
                return 409, {"error": "not in a meeting", "participants": []}
            return 200, {"participants": z.participants()}
        if (method, path) == ("POST", "/chat"):
            return z.chat(q.get("text", ""))
        if (method, path) in (("POST", "/unmute"), ("POST", "/mute")):
            return z.set_mic(path == "/unmute")
        if (method, path) in (("POST", "/video-on"), ("POST", "/video-off")):
            return z.set_video(path == "/video-on")
        if (method, path) == ("POST", "/dismiss"):
            return 200, {"pressed": z.dismiss()}
        if (method, path) == ("POST", "/leave"):
            return 200, z.leave()
        if (method, path) == ("POST", "/gallery"):
            return 200, {"pressed": z.gallery()}
        if (method, path) == ("GET", "/tree"):
            return 200, {"windows": z.tree(q.get("window", ""), int(q.get("depth") or 14), int(q.get("max") or 4000))}
        if (method, path) == ("POST", "/press-text"):
            ok = z.press_named(q.get("title", ""))
            return (200 if ok else 404), {"pressed": ok}
        if (method, path) == ("POST", "/press-button"):
            ok = z.press_named(q.get("title", ""), ("push button",))
            return (200 if ok else 404), {"pressed": ok}
        if (method, path) == ("POST", "/press-menu"):
            return 404, {"pressed": False, "error": "Zoom on Linux has no menu bar"}
    if (method, path) == ("POST", "/close-window"):
        done = run(["wmctrl", "-c", q.get("title", "")])
        return (200 if done.returncode == 0 else 404), {"closed": done.returncode == 0}
    if (method, path) == ("POST", "/audio"):
        return 200, {"moved": fix_audio()}
    return 404, {"error": f"unknown {method} {path}"}


class Handler(BaseHTTPRequestHandler):
    server_version = "AnimaMeetingBody/1"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: object) -> None:  # noqa: D102
        pass

    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body, ensure_ascii=False, sort_keys=True).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        origin = self.headers.get("Origin")
        if origin in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "X-Anima-Meeting-Token")
            self.send_header("Access-Control-Allow-Private-Network", "true")
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send(200, {})

    def do_GET(self) -> None:  # noqa: N802
        self._route("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._route("POST")

    def _route(self, method: str) -> None:
        origin = self.headers.get("Origin")
        # Don't let pages in ordinary browser tabs drive Zoom: reject any other origin right away
        if origin and origin not in ALLOWED_ORIGINS:
            return self._send(403, {"error": "origin"})
        if self.headers.get("X-Anima-Meeting-Token") != SERVE_TOKEN:
            return self._send(401, {"error": "token"})
        u = urllib.parse.urlsplit(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query, keep_blank_values=True).items()}
        length = int(self.headers.get("Content-Length") or 0)
        if method == "POST" and 0 < length <= 1_000_000:  # /board: the board's Markdown
            q["_body"] = self.rfile.read(length).decode("utf-8", "replace")
        try:
            status, body = handle(method, u.path, q)
        except Exception as e:  # noqa: BLE001
            status, body = 500, {"error": f"{type(e).__name__}: {e}"}
        self._send(status, body)


SERVE_TOKEN = ""


def audio_guard() -> None:
    """During a meeting, check every few seconds where Zoom and the meeting page route audio and fix it
    (new streams start on the default devices)."""
    while True:
        time.sleep(4)
        try:
            if zoom_running() or bridge_pid():
                for line in fix_audio():
                    log("Fixed audio routing:", line)
        except Exception as e:  # noqa: BLE001
            log("Audio guard:", e)


def cmd_serve() -> None:
    global ZOOM, SERVE_TOKEN
    SERVE_TOKEN = token()
    if not SERVE_TOKEN:
        die(f"Token file not found: {TOKEN_FILE}")
    try:
        ZOOM = Zoom()
    except Exception as e:  # noqa: BLE001
        log("AT-SPI is not available (cannot press Zoom buttons):", e)
    threading.Thread(target=audio_guard, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    server.daemon_threads = True
    log(f"anima-meeting-body helper: 127.0.0.1:{PORT} (AT-SPI {'available' if ZOOM else 'unavailable'})")
    server.serve_forever()


# ── Meeting page (Chrome on :98) ──────────────────────────────


def bridge_pid() -> int | None:
    for pid, command in processes(f"--user-data-dir={BROWSER_DIR}"):
        if "--type=" not in command and "chrome" in command:
            return pid
    return None


def face_page_params(face: dict | None) -> dict:
    if not face or not face.get("face_url"):
        return {}
    try:
        key = FACE_TOKEN.read_text().strip()
    except OSError:
        log("Voice-driven face: no token file, using the frames face")
        return {}
    return {"face": "flashhead", **face, "face_token": key}


def bridge_url(anima: str, meeting_id: str, title: str, face: dict | None, board: str = "") -> str:
    q = {
        # the board window's title; its text goes through the helper (the board is another Chrome, on Zoom's screen)
        **({"board": board, "board_via": "control"} if board else {}),
        "anima": anima,
        "title": title,
        "meeting_id": meeting_id,
        "mic": PAGE_MIC,
        "speaker": PAGE_SPEAKER,
        "control": CONTROL,
        "control_token": token(),
        **face_page_params(face),
    }
    return f"{SERVER}/meeting.html?" + urllib.parse.urlencode(q)


def board_title(display: str) -> str:
    return f"{display}のボード"


def board_pid() -> int | None:
    for pid, command in processes(f"--user-data-dir={BOARD_DIR}"):
        if "--type=" not in command and "chrome" in command:
            return pid
    return None


def stop_board() -> None:
    if unit_active("anima-board.service"):
        run(["systemctl", "--user", "stop", "anima-board.service"], timeout=30)
    pid = board_pid()
    if pid:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    run(["systemctl", "--user", "reset-failed", "anima-board.service"])


def board_layer(title: str, front: bool) -> None:
    """While shared the board fills the screen, over Zoom's other windows; otherwise it lies under them, so that it
    never hides the meeting window the anima looks at."""
    if front:
        run(["wmctrl", "-F", "-r", title, "-b", "remove,below"])
        run(["wmctrl", "-F", "-r", title, "-b", "add,fullscreen"])
        run(["wmctrl", "-F", "-a", title])
    else:
        run(["wmctrl", "-F", "-r", title, "-b", "remove,fullscreen"])
        run(["wmctrl", "-F", "-r", title, "-b", "add,below"])


def clear_shared_screen() -> None:
    """Take Zoom's own windows off the shared screen (they would show as black patches on the board). They come up
    one after another when a share starts, so this is repeated for a few seconds."""
    for _ in range(6):
        for name in SHARE_MOVE:
            for wid in run(["xdotool", "search", "--name", f"^{name}$"]).stdout.split():
                run(["xdotool", "windowmove", wid, "0", "3000"])
        for name in SHARE_HIDE:
            for wid in run(["xdotool", "search", "--onlyvisible", "--name", f"^{name}$"]).stdout.split():
                run(["xdotool", "windowunmap", wid])
        # the notice "Participants can now see your screen": a small window titled "zoom"
        for wid in run(["xdotool", "search", "--onlyvisible", "--name", "^zoom$"]).stdout.split():
            size = re.search(r"Geometry: (\d+)x(\d+)", run(["xdotool", "getwindowgeometry", wid]).stdout)
            if size and int(size.group(2)) <= 120:
                run(["xdotool", "windowunmap", wid])
        time.sleep(0.5)


def start_board(title: str) -> bool:
    """The board window: /meeting-board.html in its own Chrome on Zoom's screen. Unshared until the anima writes."""
    stop_board()
    BOARD_DIR.mkdir(parents=True, exist_ok=True)
    bridge_prefs(BOARD_DIR)  # no translate bar on the shared board
    x, y, w, h = BOARD_RECT
    url = f"{SERVER}/meeting-board.html?" + urllib.parse.urlencode({"title": title, "x": x, "y": y, "w": w, "h": h})
    cmd = [
        "systemd-run",
        "--user",
        "--unit=anima-board",
        "--collect",
        "--quiet",
        f"--setenv=DISPLAY={ZOOM_DISPLAY}",
        f"--setenv=XDG_RUNTIME_DIR={RUN}",
        f"--setenv=DBUS_SESSION_BUS_ADDRESS=unix:path={RUN}/bus",
        CHROME_BIN,
        f"--user-data-dir={BOARD_DIR}",
        "--no-first-run",
        "--no-default-browser-check",
        "--test-type",
        "--password-store=basic",
        f"--remote-debugging-port={BOARD_CDP_PORT}",
        "--disable-backgrounding-occluded-windows",
        "--disable-renderer-backgrounding",
        "--disable-background-timer-throttling",
        "--disable-features=Translate,MediaRouter",
        f"--window-position={x},{y}",
        f"--window-size={w},{h}",
        f"--app={url}",
    ]
    if run(cmd, timeout=30).returncode != 0:
        return False
    for _ in range(40):
        time.sleep(0.5)
        if board_pid() and _page_ws(quiet=True, port=BOARD_CDP_PORT, page="meeting-board.html"):
            time.sleep(1)
            board_layer(title, front=False)
            return True
    return False


def board_show(text: str) -> tuple[int, dict]:
    """Put the Markdown on the board window (the whole board; "" empties it)."""
    if not board_pid():
        return 409, {"shown": False, "error": "no board window"}
    try:
        result = cdp_call(
            "Runtime.evaluate",
            {
                "expression": f"window.animaBoard.show({json.dumps(text)}).then(() => true)",
                "returnByValue": True,
                "awaitPromise": True,
            },
            port=BOARD_CDP_PORT,
            page="meeting-board.html",
        )
    except Exception as e:  # noqa: BLE001
        return 500, {"shown": False, "error": f"{type(e).__name__}: {e}"}
    if result.get("result", {}).get("value") is True:
        return 200, {"shown": True}
    return 500, {
        "shown": False,
        "error": str(result.get("exceptionDetails", {}).get("text") or "the board did not answer"),
    }


def bridge_prefs(profile: Path = BROWSER_DIR) -> None:
    path = profile / "Default/Preferences"
    prefs = read_json(path)
    prefs.setdefault("translate", {})["enabled"] = False  # keep the translate bar out of the camera picture
    prefs.setdefault("profile", {})["exit_type"] = "Normal"  # no "didn't shut down correctly" bar
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prefs))


def stop_bridge() -> None:
    if unit_active("anima-bridge.service"):
        run(["systemctl", "--user", "stop", "anima-bridge.service"], timeout=30)
    pid = bridge_pid()
    if pid:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
        for _ in range(25):
            time.sleep(0.2)
            if not bridge_pid():
                break
    run(["systemctl", "--user", "reset-failed", "anima-bridge.service"])


def start_bridge(url: str) -> int:
    stop_bridge()
    BROWSER_DIR.mkdir(parents=True, exist_ok=True)
    bridge_prefs()
    w, h = PAGE_SIZE
    cmd = [
        "systemd-run",
        "--user",
        "--unit=anima-bridge",
        "--collect",
        "--quiet",
        f"--setenv=DISPLAY={PAGE_DISPLAY}",
        f"--setenv=XDG_RUNTIME_DIR={RUN}",
        f"--setenv=DBUS_SESSION_BUS_ADDRESS=unix:path={RUN}/bus",
        # default audio devices are the meeting page's too (fallback if picking devices by name fails)
        f"--setenv=PULSE_SINK={MOUTH_SINK}",
        f"--setenv=PULSE_SOURCE={EARS_MIC}",
        CHROME_BIN,
        f"--user-data-dir={BROWSER_DIR}",
        "--no-first-run",
        "--no-default-browser-check",
        "--autoplay-policy=no-user-gesture-required",
        "--use-fake-ui-for-media-stream",
        "--test-type",
        "--password-store=basic",
        f"--remote-debugging-port={CDP_PORT}",
        "--disable-backgrounding-occluded-windows",
        "--disable-renderer-backgrounding",
        "--disable-background-timer-throttling",
        "--disable-features=Translate,MediaRouter",
        "--window-position=0,0",
        f"--window-size={w},{h}",
        "--kiosk",
        f"--app={url}",
    ]
    done = run(cmd, timeout=30, display=PAGE_DISPLAY)
    if done.returncode != 0:
        die("Could not start the meeting page browser:", done.stderr.strip()[-300:])
    for _ in range(60):
        time.sleep(0.5)
        pid = bridge_pid()
        if pid and _page_ws(quiet=True):
            return pid
    die("The meeting page browser did not come up")
    return 0


def _page_ws(quiet: bool = False, port: int = CDP_PORT, page: str = "meeting.html") -> str:
    try:
        tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=5))
        return next(t for t in tabs if page in t.get("url", ""))["webSocketDebuggerUrl"]
    except Exception:  # noqa: BLE001
        if quiet:
            return ""
        raise


def cdp_call(method: str, params: dict, port: int = CDP_PORT, page: str = "meeting.html") -> dict:
    import asyncio

    import websockets

    async def go() -> dict:
        async with websockets.connect(_page_ws(port=port, page=page), max_size=2**26) as ws:
            await ws.send(json.dumps({"id": 1, "method": method, "params": params}))
            while True:
                m = json.loads(await asyncio.wait_for(ws.recv(), 30))
                if m.get("id") == 1:
                    return m.get("result", {})

    return asyncio.run(go())


def cdp_eval(expression: str) -> object:
    result = cdp_call("Runtime.evaluate", {"expression": expression, "returnByValue": True, "awaitPromise": True})
    return result.get("result", {}).get("value")


# ── Zoom ─────────────────────────────────────────────────────


def zoom_join_url(url: str, name: str) -> tuple[str, str]:
    u = urllib.parse.urlparse(url)
    m = re.search(r"/(?:j|w|s|wc/join)/(\d+)", u.path)
    if not m:
        die(f"Not a Zoom meeting URL: {u.scheme}://{u.netloc}{u.path}")
    meeting_id = m.group(1)
    pwd = urllib.parse.parse_qs(u.query).get("pwd", [""])[0]
    q = {"action": "join", "confno": meeting_id, "uname": name}
    if pwd:
        q["pwd"] = pwd
    return meeting_id, f"zoommtg://{u.netloc or 'zoom.us'}/join?" + urllib.parse.urlencode(
        q, quote_via=urllib.parse.quote
    )


def start_zoom(zoom_url: str) -> None:
    quit_zoom()
    run(["systemctl", "--user", "reset-failed", "anima-zoom.service"])
    done = run(
        [
            "systemd-run",
            "--user",
            "--unit=anima-zoom",
            "--collect",
            "--quiet",
            f"--setenv=DISPLAY={ZOOM_DISPLAY}",
            f"--setenv=XDG_RUNTIME_DIR={RUN}",
            f"--setenv=DBUS_SESSION_BUS_ADDRESS=unix:path={RUN}/bus",
            "--setenv=QT_LINUX_ACCESSIBILITY_ALWAYS_ON=1",
            "--setenv=QT_ACCESSIBILITY=1",
            f"--setenv=PULSE_SINK={EARS_SINK}",
            f"--setenv=PULSE_SOURCE={MOUTH_MIC}",
            ZOOM_BIN,
            zoom_url,
        ],
        timeout=30,
    )
    if done.returncode != 0:
        die("Could not start Zoom:", done.stderr.strip()[-300:])


def dismiss_notices() -> None:
    for pressed in control("POST", "/dismiss").get("pressed") or []:
        log("Closed a Zoom dialog:", pressed)


def maximize_meeting() -> None:
    wid = meeting_window_id()
    if wid:
        run(["wmctrl", "-i", "-r", wid, "-b", "add,maximized_vert,maximized_horz"])
        run(["xdotool", "mousemove", "1919", "1079"])  # keep the pointer off the meeting view (what the anima sees)


# ── Commands ─────────────────────────────────────────────────


def cmd_join(anima: str | None, url: str | None, title: str, face: dict | None) -> None:
    if not anima or not ANIMA_NAME.fullmatch(anima):
        die("Give an anima name")
    if not url:
        die("Give a Zoom URL")
    s = control("GET", "/state")
    if s.get("_status") != 200:
        die("Helper not answering (systemctl --user status anima-meeting-control):", s.get("error") or s.get("_status"))
    if s.get("meeting") or bridge_pid():
        die(f"Already in a meeting ({read_json(CURRENT).get('anima') or 'someone'}). Run leave first")
    profile = read_json(ANIMAS / anima / "meeting.json")
    display = (profile.get("display_name") or anima).strip()
    meeting_id, zoom_url = zoom_join_url(url, f"{display}（AI）")
    log("Camera (:98 screen → /dev/video10)")
    run(["systemctl", "--user", "start", "anima-camera.service"], timeout=30)
    log(f"Meeting page ({anima}'s ears, voice and face{', face mode: ' + str(face.get('face')) if face else ''})")
    board = board_title(display)
    start_bridge(bridge_url(anima, meeting_id, title, face, board=board))
    STATE.mkdir(parents=True, exist_ok=True)
    CURRENT.write_text(
        json.dumps(
            {
                "anima": anima,
                "meeting_id": meeting_id,
                "title": title,
                "url": url,
                "joined_at": datetime.now().isoformat(timespec="seconds"),
                "board": board,
            },
            ensure_ascii=False,
        )
    )
    if not start_board(board):
        log("The board window did not open (the anima cannot share its board in this meeting)")
    time.sleep(3)
    log(f"Joining Zoom: meeting {meeting_id} (display name {display}（AI）)")
    start_zoom(zoom_url)
    joined = False
    for _ in range(60):
        time.sleep(3)
        dismiss_notices()
        if control("GET", "/state").get("meeting"):
            joined = True
            break
    if not joined:
        log("Could not confirm that Zoom joined the meeting (see status, doctor)")
        return
    dismiss_notices()
    maximize_meeting()
    moved = control("POST", "/audio").get("moved") or []
    mic = control("POST", "/unmute")
    video = control("POST", "/video-on")
    gallery = control("POST", "/gallery").get("pressed")
    log(
        f"Joined (mic: {'on' if mic.get('muted') is False else 'off'}, video: {'on' if video.get('video') else 'off'}"
        f", view: {'gallery' if gallery else 'unchanged'}, audio: {'fixed ' + ', '.join(moved) if moved else 'ok'})"
    )
    for _ in range(10):  # notices right after joining (recording, transcription, AI)
        time.sleep(3)
        dismiss_notices()
        maximize_meeting()


def cmd_leave() -> None:
    who = read_json(CURRENT).get("anima")
    for pid, command in processes("anima-meeting-body join"):
        if pid != os.getpid():
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
    control("POST", "/leave", timeout=40)
    quit_zoom()
    stop_bridge()
    stop_board()
    run(["systemctl", "--user", "stop", "anima-camera.service"], timeout=30)
    CURRENT.unlink(missing_ok=True)
    log(f"Closed Zoom, meeting page and camera (meeting-end notice to {who or 'the anima'} in 90 s if anyone spoke)")


def onoff(value: object) -> str:
    return "?" if value is None else ("on" if value else "off")


def cmd_status() -> None:
    current = read_json(CURRENT)
    print(
        "In meeting:",
        f"{current.get('anima')}, ID {current.get('meeting_id')} (since {current.get('joined_at')})"
        if current
        else "(none)",
    )
    s = control("GET", "/state")
    if s.get("_status") == 200:
        mic = None if s.get("muted") is None else not s.get("muted")
        print(
            f"Zoom: {'in a meeting' if s.get('meeting') else ('running' if s.get('zoom') else 'stopped')}"
            f", mic {onoff(mic)}, video {onoff(s.get('video'))}"
        )
    else:
        print("Zoom button helper:", s.get("error") or s.get("_status"))
    pid = bridge_pid()
    print(
        "Meeting page:",
        "running" if pid else "closed",
        "/ camera (:98 → /dev/video10):",
        "running" if unit_active("anima-camera.service") else "stopped",
    )
    print("Audio routing:", audio_summary())
    if pid:
        try:
            page = cdp_eval(
                "(() => { const v = window.__meetingVoice; const f = window.__meetingFace;"
                " return { state: document.getElementById('state').textContent,"
                " connected: !!(v && v._ws && v._ws.readyState === 1), listening: !!(v && v._vad),"
                " face: f ? f.state() : 'frames' }; })()"
            )
            print("  Page:", page)
        except Exception as e:  # noqa: BLE001
            print("  Cannot read the page:", e)


def cmd_shot(out: str | None) -> None:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    page = Path(out) if out else Path(f"/tmp/anima-meeting-{stamp}-page.png")
    try:
        page.write_bytes(base64.b64decode(cdp_call("Page.captureScreenshot", {"format": "png"})["data"]))
        print(page)
    except Exception as e:  # noqa: BLE001
        log("Could not capture the meeting page:", e)
    camera = page.with_name(page.stem.replace("-page", "") + "-camera.png")
    if (
        unit_active("anima-camera.service")
        and run(["import", "-silent", "-window", "root", str(camera)], display=PAGE_DISPLAY).returncode == 0
    ):
        print(camera)
    wid = meeting_window_id()
    zoom = page.with_name(page.stem.replace("-page", "") + "-zoom.png")
    if wid and window_picture(wid, str(zoom)).returncode == 0:
        print(zoom)


def cmd_doctor() -> None:
    def row(ok: bool, what: str, fix: str = "") -> None:
        print(f"  {'OK' if ok else 'NG'}  {what}{'' if ok else '  → ' + fix}")

    for unit, what in (
        ("xvfb@99.service", "Screen :99 (Zoom)"),
        ("xvfb@98.service", "Screen :98 (camera picture)"),
        ("openbox.service", "Window manager (:99)"),
        ("pulseaudio.service", "PulseAudio"),
        ("anima-meeting-control.service", "Zoom button helper"),
    ):
        row(unit_active(unit), what, f"systemctl --user restart {unit}")
    sinks = {s.get("name") for s in pactl_json("sinks")}
    sources = {s.get("name") for s in pactl_json("sources")}
    row(
        {EARS_SINK, MOUTH_SINK} <= sinks and {EARS_MIC, MOUTH_MIC} <= sources,
        f"Audio routing ({EARS_SINK}, {MOUTH_SINK}, {EARS_MIC}, {MOUTH_MIC})",
        "~/.config/pulse/default.pa (setup.sh)",
    )
    row(
        Path(CAMERA_DEV).exists(),
        f"Virtual camera {CAMERA_DEV} (v4l2loopback)",
        "sudo apt-get install linux-modules-extra-$(uname -r) && sudo modprobe v4l2loopback",
    )
    row(Path("/opt/zoom/zoom").is_file(), "Zoom", "install https://zoom.us/client/latest/zoom_amd64.deb")
    row(Path(CHROME_BIN).exists(), "Google Chrome", "install google-chrome-stable")
    s = control("GET", "/state")
    row(
        s.get("_status") == 200 and bool(s.get("ax")),
        "Helper can read Zoom through AT-SPI (127.0.0.1:18510)",
        "journalctl --user -u anima-meeting-control",
    )
    try:
        with urllib.request.urlopen(f"{SERVER}/", timeout=5) as res:
            reach = res.status == 200
    except Exception:  # noqa: BLE001
        reach = False
    row(reach, f"animaworks ({SERVER})", "on linux-host: systemctl --user restart anima-meeting-ubuntu-tunnel")
    print(
        "  Zoom devices: speaker = AnimaEars, mic = AnimaMouthMic, camera = Anima Camera"
        " (Zoom uses the default devices; the helper fixes audio routing every few seconds)"
    )


def main(argv: list[str]) -> None:
    cmd, args = (argv[0] if argv else ""), argv[1:]
    if cmd == "serve":
        cmd_serve()
    elif cmd == "join":
        face = None
        for arg in [a for a in args if a.startswith("--face=")]:
            args.remove(arg)
            try:
                face = json.loads(arg[len("--face=") :])
            except ValueError:
                log("Cannot parse --face, using the frames face")
        cmd_join(
            args[0] if args else None, args[1] if len(args) > 1 else None, args[2] if len(args) > 2 else "Meeting", face
        )
    elif cmd == "leave":
        cmd_leave()
    elif cmd == "status":
        cmd_status()
    elif cmd == "doctor":
        cmd_doctor()
    elif cmd == "shot":
        cmd_shot(args[0] if args else None)
    elif cmd == "grab" and len(args) >= 2 and args[0].isdigit():
        cmd_grab(int(args[0]), args[1], args[2:])
    elif cmd in ("mic", "video"):
        want = args[0] if args else None
        if want not in (None, "on", "off"):
            die("Give on or off")
        path = {"mic": {"on": "/unmute", "off": "/mute"}, "video": {"on": "/video-on", "off": "/video-off"}}[cmd].get(
            want or ""
        )
        s = control("POST", path) if path else control("GET", "/state")
        if s.get("_status") != 200:
            die("Cannot control Zoom:", s.get("error") or s.get("_status"))
        value = (None if s.get("muted") is None else not s.get("muted")) if cmd == "mic" else s.get("video")
        print(f"{'Mic' if cmd == 'mic' else 'Video'}: {onoff(value)}" + (" (changed)" if s.get("changed") else ""))
    elif cmd == "dismiss":
        print("\n".join(control("POST", "/dismiss").get("pressed") or ["(no dialogs to close)"]))
    elif cmd == "audio":
        moved = control("POST", "/audio").get("moved") or []
        print("\n".join(moved) or "Audio routing is already correct")
        print(audio_summary())
    elif cmd == "ctl" and len(args) >= 2 and args[0] in ("GET", "POST") and args[1].startswith("/"):
        print(
            json.dumps(control(args[0], args[1], timeout=float(args[2]) if len(args) > 2 else 30), ensure_ascii=False)
        )
    elif cmd == "locked":
        print("0")  # Xvfb has no screen lock
    elif cmd == "bridge-pid":
        print(bridge_pid() or "")
    elif cmd == "mkdir" and args and ANIMA_NAME.fullmatch(args[0]):
        (ANIMAS / args[0]).mkdir(parents=True, exist_ok=True)
    elif cmd == "rm-shot" and args and re.fullmatch(r"/tmp/anima-meeting-[\w.-]+\.png", args[0]):
        Path(args[0]).unlink(missing_ok=True)
    elif cmd == "debug":
        print(json.dumps(control("GET", "/state?debug=1"), ensure_ascii=False, indent=1))
    else:
        print(__doc__.strip())
        sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
