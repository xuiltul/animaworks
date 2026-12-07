"""anima-meeting-body — the Windows meeting body (runs inside a Windows 11 VM, e.g. the libvirt domain
anima-meeting-windows)

  serve                                  Zoom button helper (127.0.0.1:18510, same API as the macOS helper
                                         AnimaMeetingControl). Runs in the desktop session of the user "anima"
                                         (scheduled task AnimaMeetingControl, at logon)
  camera                                 camera feed: the meeting page (Chrome DevTools screencast) → OBS Virtual
                                         Camera (started by the helper during meetings)
  join <anima> <zoom-url> [title] [--face=JSON]  meeting page → camera → Zoom
  leave                                  leave Zoom, close the meeting page and the camera
  status | doctor                        current state | check that every part is in place
  shot <file>                            capture the meeting page, the camera picture and the Zoom meeting window
                                         (<file>, plus -camera and -zoom variants)
  mic [on|off] | video [on|off] | dismiss | audio
  ctl <GET|POST> <path>                  send one request to the helper and print the JSON (used by the controller)
  locked | bridge-pid | reaches <anima> | mkdir <anima> | rm-shot <file>   small queries used by the controller
  b64 <base64url of a JSON list>         run the command in the list (how the controller passes arguments through
                                         cmd.exe without quoting)

Called over ssh by the anima-meeting controller CLI (entry with "kind": "windows" in
~/.config/anima-meeting/bodies.json). The controller handles schedules, ticks and notifying the anima; this VM is
only the Zoom body. An ssh session cannot show windows on the desktop, so everything that opens or reads windows
(Zoom, Chrome, the camera feed, screenshots) is done by the helper, which runs in the desktop session; the commands
above ask it over HTTP.

How it works (everything inside this VM):
  Screen   the console session of "anima" (automatic logon, no lock screen), 1920x1080
  Audio    Zoom speaker → "Hi-Fi Cable Input" → meeting-page mic "Hi-Fi Cable Output" (VB-Audio Hi-Fi Cable)
           meeting-page voice → "CABLE Input" → Zoom mic "CABLE Output" (VB-Audio Virtual Cable)
           (Zoom uses the Windows default devices; the helper keeps the defaults on these two)
  Camera   the meeting page's picture (1280x720, Chrome DevTools screencast) → OBS Virtual Camera (pyvirtualcam;
           OBS itself does not run)
  Buttons  reads and presses the buttons in Zoom's windows through UI Automation
  Meeting page  http://127.0.0.1:18500/meeting.html (port 18500 in the VM is forwarded with ssh -R to animaworks
                on the host, by anima-meeting-windows-tunnel.service under systemd --user there)
Rebuild: copy deploy/meeting/windows/ into the VM and run setup.ps1
"""

from __future__ import annotations

import base64
import ctypes
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from ctypes import wintypes
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOME = Path.home()
ANIMAS = HOME / ".animaworks/animas"
SERVER = "http://127.0.0.1:18500"
PORT = 18510
CONTROL = f"http://127.0.0.1:{PORT}"
CONF = HOME / ".config/anima-meeting"
TOKEN_FILE = CONF / "control.token"
FACE_TOKEN = CONF / "face.token"
STATE = HOME / ".local/state/anima-meeting"
SHOTS = STATE / "shots"
BROWSER_DIR = STATE / "browser"
CURRENT = STATE / "current.json"
CAMERA_FRAME = STATE / "camera.jpg"  # the camera's latest picture (written every few seconds during meetings)
LOG_FILE = STATE / "helper.log"
CAMERA_LOG = STATE / "camera.log"
CDP_PORT = 9337
PAGE_SIZE = (1280, 720)
SCREEN_SIZE = (1920, 1080)
CAMERA_FPS = 20
# Zoom speaker → page mic (VB-Audio Hi-Fi Cable); page voice → Zoom mic (VB-Audio Virtual Cable)
EARS_OUT, EARS_IN = "Hi-Fi Cable Input", "Hi-Fi Cable Output"
MOUTH_OUT, MOUTH_IN = "CABLE Input", "CABLE Output"
# The meeting page picks devices whose label contains these (case-insensitive). "CABLE Input" alone would also
# match "Hi-Fi Cable Input", so the speaker names the driver too
PAGE_MIC, PAGE_SPEAKER = "Hi-Fi Cable Output", "CABLE Input (VB-Audio Virtual Cable)"
PROGRAM_FILES = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
ZOOM_EXE = PROGRAM_FILES / "Zoom/bin/Zoom.exe"
CHROME_EXE = PROGRAM_FILES / "Google/Chrome/Application/chrome.exe"
OBS_CAMERA_CLSID = r"CLSID\{A3FCE0F5-3493-419F-958A-ABA1250EC20B}"  # OBS Virtual Camera (DirectShow filter)
ALLOWED_ORIGINS = {"http://127.0.0.1:18500", "http://localhost:18500"}
ANIMA_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,40}")
SHOT_NAME = re.compile(r"anima-meeting-[\w.-]+\.png")
MEETING_TITLES = ("Zoom Meeting", "Zoom Webinar", "Meeting", "Zoom ミーティング", "ミーティング")
MEETING_CLASSES = ("ConfMultiTabContentWndClass", "ZPContentViewWndClass")
TOOLBAR_CLASS = (
    "ZPToolBarParentWndClass"  # an empty helper window of the toolbar (the buttons are in the meeting window)
)
# Video tiles are named "Video content <name>(Me), Computer audio unmuted,Video on, Active speaker"
TILE = re.compile(
    r"^Video content (.*?)((?:\s*\((?:Me|Host|Co-host|Guest)(?:,\s*(?:Me|Host|Co-host|Guest))*\))*)(?:,\s*(.*))?$"
)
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
CREATE_NO_WINDOW = 0x08000000
DETACHED_PROCESS = 0x00000008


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


def processes(name: str | None = None) -> list:
    """psutil processes (optionally only those with this executable name, case-insensitive)."""
    import psutil

    found = []
    for p in psutil.process_iter(["pid", "name"]):
        if name is None or (p.info.get("name") or "").lower() == name.lower():
            found.append(p)
    return found


def cmdline(p) -> list[str]:
    try:
        return p.cmdline()
    except Exception:  # noqa: BLE001
        return []


def log_to(path: Path) -> None:
    """Under pythonw (scheduled task, started by the helper) there is no console: keep a log file instead."""
    if sys.stderr is None or not sys.stderr.isatty():
        path.parent.mkdir(parents=True, exist_ok=True)
        sys.stderr = open(path, "a", encoding="utf-8", buffering=1)  # noqa: SIM115


def dpi_aware() -> None:
    """Window sizes and screenshots in real pixels (no DPI virtualisation)."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:  # noqa: BLE001
        pass


def python_exe(windowless: bool = False) -> str:
    exe = Path(sys.executable)
    if windowless and exe.name.lower() == "python.exe" and (exe.parent / "pythonw.exe").is_file():
        return str(exe.parent / "pythonw.exe")
    if not windowless and exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").is_file():
        return str(exe.parent / "python.exe")
    return str(exe)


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


# ── Windows (user32) ──────────────────────────────────────────

user32 = ctypes.WinDLL("user32", use_last_error=True) if os.name == "nt" else None
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True) if os.name == "nt" else None


def top_windows() -> list[tuple[int, str, str, int]]:
    """Visible top-level windows: (hwnd, title, class, pid)."""
    found: list[tuple[int, str, str, int]] = []
    proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def each(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        title = ctypes.create_unicode_buffer(512)
        user32.GetWindowTextW(hwnd, title, 512)
        cls = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cls, 256)
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        found.append((int(hwnd), title.value, cls.value, pid.value))
        return True

    user32.EnumWindows(proc(each), 0)
    return found


def window_rect(hwnd: int) -> tuple[int, int, int, int]:
    r = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(r))
    return r.left, r.top, r.right, r.bottom


def capture_window(hwnd: int):
    """The window's picture as a PIL image, even when other windows cover it (PrintWindow, full content)."""
    from PIL import Image

    left, top, right, bottom = window_rect(hwnd)
    w, h = max(1, right - left), max(1, bottom - top)
    hdc_window = user32.GetWindowDC(hwnd)
    hdc = gdi32.CreateCompatibleDC(hdc_window)
    bmp = gdi32.CreateCompatibleBitmap(hdc_window, w, h)
    gdi32.SelectObject(hdc, bmp)
    try:
        user32.PrintWindow(hwnd, hdc, 2)  # PW_RENDERFULLCONTENT

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", wintypes.DWORD),
                ("biWidth", wintypes.LONG),
                ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD),
                ("biBitCount", wintypes.WORD),
                ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD),
                ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG),
                ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD),
            ]

        info = BITMAPINFOHEADER()
        info.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        info.biWidth, info.biHeight, info.biPlanes, info.biBitCount = w, -h, 1, 32
        buf = ctypes.create_string_buffer(w * h * 4)
        gdi32.GetDIBits(hdc, bmp, 0, h, buf, ctypes.byref(info), 0)
        return Image.frombuffer("RGB", (w, h), buf.raw, "raw", "BGRX", 0, 1)
    finally:
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(hdc)
        user32.ReleaseDC(hwnd, hdc_window)


def set_resolution(width: int, height: int) -> bool:
    """Set the screen to width x height if it is not already (with the VM's standard VGA the firmware already
    starts at 1920x1080, and Windows' basic display driver cannot change it)."""

    class DEVMODEW(ctypes.Structure):
        _fields_ = [
            ("dmDeviceName", wintypes.WCHAR * 32),
            ("dmSpecVersion", wintypes.WORD),
            ("dmDriverVersion", wintypes.WORD),
            ("dmSize", wintypes.WORD),
            ("dmDriverExtra", wintypes.WORD),
            ("dmFields", wintypes.DWORD),
            ("dmPositionX", wintypes.LONG),
            ("dmPositionY", wintypes.LONG),
            ("dmDisplayOrientation", wintypes.DWORD),
            ("dmDisplayFixedOutput", wintypes.DWORD),
            ("dmColor", ctypes.c_short),
            ("dmDuplex", ctypes.c_short),
            ("dmYResolution", ctypes.c_short),
            ("dmTTOption", ctypes.c_short),
            ("dmCollate", ctypes.c_short),
            ("dmFormName", wintypes.WCHAR * 32),
            ("dmLogPixels", wintypes.WORD),
            ("dmBitsPerPel", wintypes.DWORD),
            ("dmPelsWidth", wintypes.DWORD),
            ("dmPelsHeight", wintypes.DWORD),
            ("dmDisplayFlags", wintypes.DWORD),
            ("dmDisplayFrequency", wintypes.DWORD),
            ("dmICMMethod", wintypes.DWORD),
            ("dmICMIntent", wintypes.DWORD),
            ("dmMediaType", wintypes.DWORD),
            ("dmDitherType", wintypes.DWORD),
            ("dmReserved1", wintypes.DWORD),
            ("dmReserved2", wintypes.DWORD),
            ("dmPanningWidth", wintypes.DWORD),
            ("dmPanningHeight", wintypes.DWORD),
        ]

    mode = DEVMODEW()
    mode.dmSize = ctypes.sizeof(DEVMODEW)
    if not user32.EnumDisplaySettingsW(None, -1, ctypes.byref(mode)):  # ENUM_CURRENT_SETTINGS
        return False
    if (mode.dmPelsWidth, mode.dmPelsHeight) == (width, height):
        return True
    mode.dmPelsWidth, mode.dmPelsHeight = width, height
    mode.dmFields = 0x00080000 | 0x00100000  # DM_PELSWIDTH | DM_PELSHEIGHT
    return user32.ChangeDisplaySettingsW(ctypes.byref(mode), 1) == 0  # CDS_UPDATEREGISTRY


def screen_locked() -> bool:
    """The lock or sign-in screen is up (LogonUI runs), or nobody is signed in on the console."""
    if processes("LogonUI.exe"):
        return True
    return not any((p.info.get("name") or "").lower() == "explorer.exe" for p in processes())


# ── Zoom windows (UI Automation) ──────────────────────────────


class Zoom:
    """Reads and presses Zoom's windows through UI Automation. One call at a time (lock); each request's thread
    sets up COM for it (UIAutomationInitializerInThread in handle)."""

    def __init__(self) -> None:
        import uiautomation as auto

        self.auto = auto
        auto.SetGlobalSearchTimeout(2)
        self.lock = threading.Lock()

    # Small helpers
    def name(self, c) -> str:
        try:
            return c.Name or ""
        except Exception:  # noqa: BLE001
            return ""

    def role(self, c) -> str:
        try:
            return c.ControlTypeName or ""
        except Exception:  # noqa: BLE001
            return ""

    def cls(self, c) -> str:
        try:
            return c.ClassName or ""
        except Exception:  # noqa: BLE001
            return ""

    def showing(self, c) -> bool:
        try:
            return not c.IsOffscreen
        except Exception:  # noqa: BLE001
            return False

    def children(self, c) -> list:
        try:
            return c.GetChildren()
        except Exception:  # noqa: BLE001
            return []

    def walk(self, root, limit: int = 3000):
        stack, seen = [root], 0
        while stack and seen < limit:
            n = stack.pop()
            seen += 1
            yield n
            stack.extend(reversed(self.children(n)))

    def find(self, root, pred, limit: int = 3000):
        for n in self.walk(root, limit):
            try:
                if pred(n):
                    return n
            except Exception:  # noqa: BLE001
                pass
        return None

    def press(self, c) -> bool:
        if c is None:
            return False
        for how in ("GetInvokePattern", "GetTogglePattern", "GetSelectionItemPattern", "GetLegacyIAccessiblePattern"):
            try:
                pattern = getattr(c, how)()
            except Exception:  # noqa: BLE001
                pattern = None
            if not pattern:
                continue
            try:
                if how == "GetInvokePattern":
                    pattern.Invoke()
                elif how == "GetTogglePattern":
                    pattern.Toggle()
                elif how == "GetSelectionItemPattern":
                    pattern.Select()
                else:
                    pattern.DoDefaultAction()
                return True
            except Exception:  # noqa: BLE001
                continue
        try:
            c.Click(simulateMove=False)
            return True
        except Exception:  # noqa: BLE001
            return False

    def frames(self) -> list:
        """Zoom's visible top-level windows."""
        pids = {p.pid for p in processes("Zoom.exe")}
        if not pids:
            return []
        out = []
        for hwnd, _title, _cls, pid in top_windows():
            if pid in pids:
                try:
                    out.append(self.auto.ControlFromHandle(hwnd))
                except Exception:  # noqa: BLE001
                    pass
        return [w for w in out if w is not None]

    def meeting(self):
        for f in self.frames():
            if self.cls(f) in MEETING_CLASSES or self.name(f) in MEETING_TITLES:
                return f
        return None

    def reveal(self, m) -> None:
        """Zoom hides the meeting toolbar (and its buttons from UI Automation) while the pointer rests. The Alt key in
        the meeting window switches "always show meeting controls" on, so this is needed once per meeting; it is
        only pressed when the toolbar's buttons cannot be found (pressing it again would hide them)."""
        try:
            m.SetActive()
            time.sleep(0.3)
            self.auto.SendKeys("{Alt}", waitTime=0.3)
        except Exception as e:  # noqa: BLE001
            log("Could not show the meeting toolbar:", e)

    def tiles(self, m) -> list[dict]:
        """Video tiles: {"name", "me", "muted" (None if unknown), "video" (None if unknown)}."""
        out = []
        for n in self.walk(m, 3000):
            if self.role(n) != "PaneControl":
                continue
            t = TILE.match(self.name(n).strip())
            if not t or not t.group(1).strip():
                continue
            rest = (t.group(3) or "").lower()
            muted = True if "audio muted" in rest else False if "audio unmuted" in rest else None
            video = True if "video on" in rest else False if "video off" in rest else None
            out.append({"name": t.group(1).strip(), "me": "Me" in (t.group(2) or ""), "muted": muted, "video": video})
        return out

    def toolbar(self, m, reveal: bool = True) -> dict:
        """Buttons in the meeting toolbar ("Meeting tools" in the meeting window): mic ("Mute, currently unmuted,
        Alt+A…" / "Unmute…"), video ("Stop my video, Alt+V" / "Start…"), leave, chat, view ("View options, Gallery
        view" at the top), join_audio. If the toolbar is not there at all (hidden), it is shown first (reveal=True);
        if it is there but a button is missing, the Alt key is not pressed (that would hide it)."""
        found = self._toolbar(m)
        if reveal and "leave" not in found and "panel" not in found:
            self.reveal(m)
            for _ in range(10):
                found = self._toolbar(m)
                if "leave" in found:
                    break
                time.sleep(0.2)
        return found

    def _toolbar(self, m) -> dict:
        found: dict = {}
        for n in self.walk(m, 3000):
            if self.cls(n) == "ZPControlPanelClass" and self.showing(n):
                found["panel"] = n  # the toolbar itself ("Meeting tools")
            if self.role(n) not in ("ButtonControl", "SplitButtonControl", "MenuItemControl"):
                continue
            nm = self.name(n).lower()
            if re.match(r"^(mute|unmute)\b", nm) and "mic" not in found and "all" not in nm:
                found["mic"] = n
            elif re.match(r"^(start|stop) (my )?video\b", nm) and "video" not in found:
                found["video"] = n
            elif re.match(r"^join audio\b", nm) and "join_audio" not in found:
                found["join_audio"] = n
            elif re.match(r"^leave\b", nm) and "leave" not in found:
                found["leave"] = n
            elif re.match(r"^(open )?(the )?chat\b", nm) and "chat" not in found:
                found["chat"] = n
            elif re.match(r"^view\b", nm) and "view" not in found:
                found["view"] = n
            if all(k in found for k in ("mic", "video", "leave", "chat", "view")):
                break
        return found

    # Reading
    def state(self, debug: bool = False) -> dict:
        out: dict = {"ax": True, "zoom": zoom_running(), "meeting": False, "muted": None, "video": None, "audio": None}
        if not out["zoom"]:
            return out
        m = self.meeting()
        if m is None:
            return out
        out["meeting"] = True
        # Our own tile says it without touching the toolbar; else the toolbar, if it is showing
        me = next((t for t in self.tiles(m) if t["me"]), None)
        if me is not None and me["muted"] is not None:
            out["audio"], out["muted"], out["video"] = True, me["muted"], me["video"]
        else:
            tb = self.toolbar(m, reveal=False)
            if "mic" in tb:
                out["audio"] = True
                out["muted"] = self.name(tb["mic"]).lower().startswith("unmute")
            elif "join_audio" in tb:
                out["audio"] = False
            if me is not None and me["video"] is not None:
                out["video"] = me["video"]
            elif "video" in tb:
                out["video"] = self.name(tb["video"]).lower().startswith("stop")
        if debug:
            out["windows"] = [
                {
                    "title": self.name(f),
                    "class": self.cls(f),
                    "buttons": sorted(
                        {
                            self.name(b)
                            for b in self.walk(f, 2000)
                            if self.role(b) in ("ButtonControl", "SplitButtonControl") and self.name(b)
                        }
                    ),
                }
                for f in self.frames()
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
        """From the video tiles (the gallery view shows everyone, with a camera or a name tile). Mute state when the
        tile says it (otherwise null)."""
        m = self.meeting()
        if m is None:
            return []
        people: dict[str, dict] = {}
        for t in self.tiles(m):
            people.setdefault(t["name"], {"name": t["name"], "muted": t["muted"]})
        return list(people.values())

    # Pressing
    def set_mic(self, want_on: bool) -> tuple[int, dict]:
        s = self.state()
        if not s["meeting"]:
            return 409, {**s, "error": "not in a meeting"}
        tb = self.toolbar(self.meeting())
        changed = False
        if want_on and s["audio"] is False and tb.get("join_audio"):
            # Audio not connected: "Join Audio" → "Join with Computer Audio"
            if self.press(tb["join_audio"]):
                time.sleep(1.5)
                self.dismiss()
                s = self.settle(lambda st: st["audio"])
                tb = self.toolbar(self.meeting()) if s["meeting"] else {}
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
        tb = self.toolbar(self.meeting())
        changed = False
        if want_on and s["video"] is False or not want_on and s["video"] is True:
            changed = self.press(tb.get("video"))
        if changed:
            s = self.settle(lambda st: st["video"] is want_on)
        return 200, {**s, "changed": changed}

    def dismiss(self) -> list[str]:
        pressed = []
        m = self.meeting()
        for f in self.frames():
            title = self.name(f)
            if m is not None and f.NativeWindowHandle == m.NativeWindowHandle:
                continue
            if title.startswith("Zoom Workplace") or title == "Zoom":  # Zoom's home window
                continue
            if title.lower().startswith("connecting") or self.cls(f) == TOOLBAR_CLASS:
                continue  # "Close" there would cancel joining
            buttons = {
                self.name(b): b
                for b in self.walk(f, 600)
                if self.role(b) == "ButtonControl" and self.name(b) in SAFE_BUTTONS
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

        def box_of():
            for f in [m, *self.frames()]:
                box = self.find(
                    f,
                    lambda n: (
                        self.role(n) in ("EditControl", "DocumentControl")
                        and self.showing(n)
                        and re.search(r"message|chat", self.name(n), re.I)
                    ),
                )
                if box is not None:
                    return box
            return None

        box = box_of()
        if box is None:
            if not self.press(self.toolbar(m).get("chat")):
                return 409, {"posted": False, "error": "no chat in this meeting"}
            for _ in range(30):
                time.sleep(0.1)
                box = box_of()
                if box is not None:
                    break
        if box is None:
            return 500, {"posted": False, "error": "the chat box did not appear"}
        try:
            box.GetValuePattern().SetValue(text)
        except Exception:  # noqa: BLE001
            try:
                box.SetFocus()
                self.auto.SetClipboardText(text)
                box.SendKeys("{Ctrl}v", waitTime=0.1)
            except Exception as e:  # noqa: BLE001
                return 500, {"posted": False, "error": f"could not type into the chat box: {e}"}
        time.sleep(0.2)
        try:
            box.SetFocus()
            box.SendKeys("{Enter}", waitTime=0.1)
        except Exception:  # noqa: BLE001
            pass

        def remaining() -> str:
            try:
                return box.GetValuePattern().Value or ""
            except Exception:  # noqa: BLE001
                return ""

        for _ in range(20):
            # The empty box reads as its placeholder ("Message everyone"), so look for our text instead
            if text not in remaining():
                return 200, {"posted": True}
            time.sleep(0.1)
        return 500, {"posted": False, "error": "the message stayed in the chat box"}

    def leave(self) -> dict:
        was = zoom_running()
        left = False
        m = self.meeting()
        if m is not None and self.press(self.toolbar(m).get("leave")):
            for _ in range(20):
                time.sleep(0.15)
                b = None
                for f in self.frames():
                    b = self.find(
                        f,
                        lambda n: (
                            self.role(n) == "ButtonControl"
                            and self.name(n) in ("Leave meeting", "Leave Meeting", "Leave")
                            and self.showing(n)
                        ),
                        800,
                    )
                    if b is not None:
                        break
                if b is not None:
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
        view = self.toolbar(m).get("view")
        if view is not None and "gallery view" in self.name(view).lower():
            return True  # "View options, Gallery view": already
        if not self.press(view):
            return False
        item = None
        for _ in range(20):
            time.sleep(0.15)
            for f in [m, *self.frames(), self.auto.GetRootControl()]:
                item = self.find(
                    f,
                    lambda n: (
                        self.role(n) in ("MenuItemControl", "RadioButtonControl", "CheckBoxControl", "ListItemControl")
                        and self.name(n).lower().startswith("gallery")
                    ),
                    1500,
                )
                if item is not None:
                    break
            if item is not None:
                break
        if item is None:
            self.auto.SendKeys("{Esc}", waitTime=0.1)
            return False
        try:
            if item.GetTogglePattern().ToggleState == 1:
                self.auto.SendKeys("{Esc}", waitTime=0.1)
                return True
        except Exception:  # noqa: BLE001
            pass
        return self.press(item)

    def press_named(self, title: str, roles: tuple[str, ...] | None = None) -> bool:
        for f in self.frames():
            n = self.find(f, lambda n: self.name(n) == title and (roles is None or self.role(n) in roles))
            if n is not None:
                return self.press(n)
        return False

    def tree(self, window: str = "", depth: int = 14, budget: int = 4000) -> list[dict]:
        left = [budget]

        def node(n, d: int) -> dict:
            left[0] -= 1
            out = {"role": self.role(n), "title": self.name(n), "class": self.cls(n), "showing": self.showing(n)}
            try:
                if n.AutomationId:
                    out["id"] = n.AutomationId
            except Exception:  # noqa: BLE001
                pass
            if d < depth and left[0] > 0:
                kids = [node(c, d + 1) for c in self.children(n) if left[0] > 0]
                if kids:
                    out["children"] = kids
            return out

        return [node(f, 0) for f in self.frames() if not window or window in self.name(f)]


ZOOM: Zoom | None = None


def zoom_running() -> bool:
    return bool(processes("Zoom.exe"))


def quit_zoom() -> None:
    for attempt in range(2):
        procs = processes("Zoom.exe")
        if not procs:
            return
        for p in procs:
            try:
                p.terminate() if attempt == 0 else p.kill()
            except Exception:  # noqa: BLE001
                pass
        for _ in range(30):
            time.sleep(0.2)
            if not processes("Zoom.exe"):
                return


def meeting_hwnd() -> int:
    pids = {p.pid for p in processes("Zoom.exe")}
    for hwnd, title, cls, pid in top_windows():
        if pid in pids and (cls in MEETING_CLASSES or title in MEETING_TITLES):
            return hwnd
    return 0


def screen_jpeg() -> tuple[int, dict]:
    hwnd = meeting_hwnd()
    if not hwnd:
        return 409, {"error": "no meeting window"}
    img = capture_window(hwnd)
    if img.width > 1600:
        img = img.resize((1600, round(img.height * 1600 / img.width)))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=70)
    return 200, {
        "media_type": "image/jpeg",
        "data": base64.b64encode(buf.getvalue()).decode(),
        "width": img.width,
        "height": img.height,
    }


def park_pointer() -> None:
    """Keep the pointer off the meeting view (what the anima sees), in the bottom-right corner."""
    user32.SetCursorPos(SCREEN_SIZE[0] - 1, SCREEN_SIZE[1] - 1)


def maximize_meeting() -> bool:
    hwnd = meeting_hwnd()
    if not hwnd:
        return False
    user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
    park_pointer()
    return True


# ── Audio (Windows default devices) ──────────────────────────


def audio_endpoints() -> list[dict]:
    """Active audio endpoints: {"id", "name" (e.g. "CABLE Input"), "flow" ("render"|"capture")}, from the
    registry (MMDevices)."""
    import winreg

    found = []
    for flow, sub in (("render", "Render"), ("capture", "Capture")):
        root = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\{sub}"
        try:
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, root)
        except OSError:
            continue
        with key:
            i = 0
            while True:
                try:
                    guid = winreg.EnumKey(key, i)
                except OSError:
                    break
                i += 1
                try:
                    with winreg.OpenKey(key, guid) as dev:
                        state = winreg.QueryValueEx(dev, "DeviceState")[0]
                    with winreg.OpenKey(key, guid + r"\Properties") as props:
                        name = winreg.QueryValueEx(props, "{a45c254e-df1c-4efd-8020-67d146a850e0},2")[0]
                except OSError:
                    continue
                if state == 1:
                    prefix = "{0.0.0.00000000}." if flow == "render" else "{0.0.1.00000000}."
                    found.append({"id": prefix + guid, "name": name, "flow": flow})
    return found


def com_init() -> None:
    """COM for this thread (the HTTP server answers each request on a new thread)."""
    import comtypes

    try:
        comtypes.CoInitialize()
    except OSError:
        pass


def _policy_config():
    import comtypes
    from comtypes import COMMETHOD, GUID, HRESULT

    class IPolicyConfig(comtypes.IUnknown):
        _iid_ = GUID("{f8679f50-850a-41cf-9c72-430f290290c8}")
        _methods_ = [
            *[
                COMMETHOD([], HRESULT, f"Unused{i}", (["in"], ctypes.c_void_p, "a"), (["in"], ctypes.c_void_p, "b"))
                for i in range(10)
            ],
            COMMETHOD(
                [], HRESULT, "SetDefaultEndpoint", (["in"], wintypes.LPCWSTR, "id"), (["in"], ctypes.c_int, "role")
            ),
            COMMETHOD(
                [], HRESULT, "SetEndpointVisibility", (["in"], wintypes.LPCWSTR, "id"), (["in"], ctypes.c_int, "v")
            ),
        ]

    com_init()
    return comtypes.CoCreateInstance(
        GUID("{870af99c-171d-4f9e-af0d-e63df40c2bc9}"), interface=IPolicyConfig, clsctx=comtypes.CLSCTX_ALL
    )


def default_endpoints() -> dict:
    """The current default render and capture endpoint ids (console role)."""
    from pycaw.pycaw import AudioUtilities

    com_init()
    out = {}
    for flow, get in (("render", AudioUtilities.GetSpeakers), ("capture", AudioUtilities.GetMicrophone)):
        try:
            dev = get()
            out[flow] = dev.GetId() if hasattr(dev, "GetId") else dev.id
        except Exception:  # noqa: BLE001
            out[flow] = ""
    return out


def fix_audio() -> list[str]:
    """Zoom uses the default devices: speaker = Hi-Fi Cable Input (to the meeting page), mic = CABLE Output (the
    meeting page's voice). Sets them if Windows has moved them (returns what was changed)."""
    eps = audio_endpoints()
    want = {
        "render": next((e for e in eps if e["flow"] == "render" and e["name"] == EARS_OUT), None),
        "capture": next((e for e in eps if e["flow"] == "capture" and e["name"] == MOUTH_IN), None),
    }
    now = default_endpoints()
    moved = []
    policy = None
    for flow, ep in want.items():
        if ep is None or now.get(flow) == ep["id"]:
            continue
        policy = policy or _policy_config()
        for role in (0, 1, 2):  # console, multimedia, communications
            policy.SetDefaultEndpoint(ep["id"], role)
        moved.append(f"default {'speaker' if flow == 'render' else 'mic'} → {ep['name']}")
    return moved


def audio_summary() -> str:
    eps = {e["id"]: e["name"] for e in audio_endpoints()}
    now = default_endpoints()
    return f"default speaker {eps.get(now.get('render'), '?')}, default mic {eps.get(now.get('capture'), '?')}"


# ── Meeting page (Chrome) and camera, started by the helper ───


def bridge_procs() -> list:
    marker = f"--user-data-dir={BROWSER_DIR}"
    return [p for p in processes("chrome.exe") if marker in cmdline(p)]


def bridge_pid() -> int | None:
    for p in bridge_procs():
        if not any(a.startswith("--type=") for a in cmdline(p)):
            return p.pid
    return None


def bridge_prefs() -> None:
    path = BROWSER_DIR / "Default/Preferences"
    prefs = read_json(path)
    prefs.setdefault("translate", {})["enabled"] = False  # keep the translate bar out of the camera picture
    prefs.setdefault("profile", {})["exit_type"] = "Normal"  # no "didn't shut down correctly" bar
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prefs))


def stop_bridge() -> None:
    for attempt in range(2):
        procs = bridge_procs()
        if not procs:
            return
        for p in procs:
            try:
                p.terminate() if attempt == 0 else p.kill()
            except Exception:  # noqa: BLE001
                pass
        for _ in range(25):
            time.sleep(0.2)
            if not bridge_procs():
                return


def start_bridge(url: str) -> int:
    stop_bridge()
    BROWSER_DIR.mkdir(parents=True, exist_ok=True)
    bridge_prefs()
    w, h = PAGE_SIZE
    subprocess.Popen(
        [
            str(CHROME_EXE),
            f"--user-data-dir={BROWSER_DIR}",
            "--no-first-run",
            "--no-default-browser-check",
            "--autoplay-policy=no-user-gesture-required",
            "--use-fake-ui-for-media-stream",
            "--test-type",
            f"--remote-debugging-port={CDP_PORT}",
            f"--remote-allow-origins=http://127.0.0.1:{CDP_PORT}",
            # Zoom covers this window; without these Chrome treats it as hidden and stops the picture's animation
            "--disable-features=CalculateNativeWinOcclusion,Translate,MediaRouter",
            "--disable-backgrounding-occluded-windows",
            "--disable-renderer-backgrounding",
            "--disable-background-timer-throttling",
            "--window-position=0,0",
            f"--window-size={w + 16},{h + 48}",
            f"--app={url}",
        ],
        creationflags=DETACHED_PROCESS,
        close_fds=True,
    )
    for _ in range(60):
        time.sleep(0.5)
        pid = bridge_pid()
        if pid and _page_ws(quiet=True):
            return pid
    return 0


def _page_ws(quiet: bool = False) -> str:
    try:
        tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{CDP_PORT}/json", timeout=5))
        return next(t for t in tabs if "meeting.html" in t.get("url", ""))["webSocketDebuggerUrl"]
    except Exception:  # noqa: BLE001
        if quiet:
            return ""
        raise


def cdp_call(method: str, params: dict) -> dict:
    import asyncio

    import websockets

    async def go() -> dict:
        async with websockets.connect(_page_ws(), max_size=2**26) as ws:
            await ws.send(json.dumps({"id": 1, "method": method, "params": params}))
            while True:
                m = json.loads(await asyncio.wait_for(ws.recv(), 30))
                if m.get("id") == 1:
                    return m.get("result", {})

    return asyncio.run(go())


def cdp_eval(expression: str) -> object:
    result = cdp_call("Runtime.evaluate", {"expression": expression, "returnByValue": True, "awaitPromise": True})
    return result.get("result", {}).get("value")


def camera_procs() -> list:
    me = str(Path(__file__).resolve()).lower()
    out = []
    for p in processes("pythonw.exe") + processes("python.exe"):
        args = [a.lower() for a in cmdline(p)]
        if "camera" in args and any(a.endswith("body.py") and Path(a).resolve() == Path(me) for a in args):
            out.append(p)
    return out


def start_camera() -> bool:
    if camera_procs():
        return True
    subprocess.Popen(
        [python_exe(windowless=True), str(Path(__file__).resolve()), "camera"],
        creationflags=DETACHED_PROCESS | CREATE_NO_WINDOW,
        close_fds=True,
    )
    for _ in range(20):
        time.sleep(0.25)
        if camera_procs():
            return True
    return False


def stop_camera() -> None:
    for p in camera_procs():
        try:
            p.terminate()
        except Exception:  # noqa: BLE001
            pass


def cmd_camera() -> None:
    """Camera feed: the meeting page's screencast frames → OBS Virtual Camera, at a steady frame rate (the last
    frame repeats while the page does not change). Runs until stopped (leave)."""
    import asyncio

    import numpy as np
    import pyvirtualcam
    import websockets
    from PIL import Image

    log_to(CAMERA_LOG)
    w, h = PAGE_SIZE
    latest = {"frame": np.zeros((h, w, 3), np.uint8), "saved": 0.0}

    def to_frame(jpeg: bytes):
        img = Image.open(io.BytesIO(jpeg)).convert("RGB")
        if img.size != (w, h):
            img = img.resize((w, h))
        return np.asarray(img)

    async def screencast() -> None:
        while True:
            try:
                async with websockets.connect(_page_ws(), max_size=2**26) as ws:
                    # The page is laid out at exactly the camera's size, whatever its window's size (this holds
                    # while this connection stays open, i.e. while the camera runs)
                    await ws.send(
                        json.dumps(
                            {
                                "id": 0,
                                "method": "Emulation.setDeviceMetricsOverride",
                                "params": {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": False},
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "id": 1,
                                "method": "Page.startScreencast",
                                "params": {"format": "jpeg", "quality": 85, "maxWidth": w, "maxHeight": h},
                            }
                        )
                    )
                    async for raw in ws:
                        m = json.loads(raw)
                        if m.get("method") != "Page.screencastFrame":
                            continue
                        p = m["params"]
                        await ws.send(
                            json.dumps(
                                {"id": 2, "method": "Page.screencastFrameAck", "params": {"sessionId": p["sessionId"]}}
                            )
                        )
                        jpeg = base64.b64decode(p["data"])
                        latest["frame"] = to_frame(jpeg)
                        if time.time() - latest["saved"] > 5:
                            latest["saved"] = time.time()
                            CAMERA_FRAME.write_bytes(jpeg)
            except Exception as e:  # noqa: BLE001
                log("Camera: waiting for the meeting page:", type(e).__name__, e)
            await asyncio.sleep(2)

    threading.Thread(target=lambda: asyncio.run(screencast()), daemon=True).start()
    with pyvirtualcam.Camera(width=w, height=h, fps=CAMERA_FPS, backend="obs") as cam:
        log(f"Camera: sending the meeting page to {cam.device} ({w}x{h}, {CAMERA_FPS} fps)")
        while True:
            cam.send(latest["frame"])
            cam.sleep_until_next_frame()


# ── Helper (HTTP) ─────────────────────────────────────────────


def check_launch_url(kind: str, url: str) -> bool:
    if kind == "bridge":
        return url.startswith(f"{SERVER}/meeting.html?")
    return url.startswith("zoommtg://") and "\n" not in url and '"' not in url


def launch(method: str, path: str, q: dict) -> tuple[int, dict] | None:
    """Starting and stopping programs (only for the controller CLI: requests without an Origin)."""
    if (method, path) == ("POST", "/launch-bridge"):
        url = q.get("url", "")
        if not check_launch_url("bridge", url):
            return 400, {"error": "not a meeting page URL"}
        pid = start_bridge(url)
        return (200 if pid else 500), {"pid": pid}
    if (method, path) == ("POST", "/stop-bridge"):
        stop_bridge()
        return 200, {"pid": bridge_pid()}
    if (method, path) == ("POST", "/launch-zoom"):
        url = q.get("url", "")
        if not check_launch_url("zoom", url):
            return 400, {"error": "not a zoommtg: URL"}
        quit_zoom()
        # The same command line Windows uses for zoommtg: links (HKCR\zoommtg\shell\open\command)
        subprocess.Popen(f'"{ZOOM_EXE}" "--url={url}"', creationflags=DETACHED_PROCESS, close_fds=True)
        return 200, {"started": True}
    if (method, path) == ("POST", "/quit-zoom"):
        quit_zoom()
        return 200, {"zoom": zoom_running()}
    if (method, path) == ("POST", "/camera-start"):
        return 200, {"camera": start_camera()}
    if (method, path) == ("POST", "/camera-stop"):
        stop_camera()
        return 200, {"camera": bool(camera_procs())}
    if (method, path) == ("GET", "/procs"):
        return 200, {"bridge": bridge_pid(), "camera": bool(camera_procs()), "zoom": zoom_running()}
    if (method, path) == ("POST", "/maximize"):
        return 200, {"maximized": maximize_meeting()}
    if (method, path) == ("POST", "/shot-zoom"):
        name = q.get("name", "")
        hwnd = meeting_hwnd()
        if not SHOT_NAME.fullmatch(name) or not hwnd:
            return 404, {"error": "no meeting window"}
        SHOTS.mkdir(parents=True, exist_ok=True)
        capture_window(hwnd).save(SHOTS / name)
        return 200, {"file": name}
    if (method, path) == ("POST", "/display"):
        return 200, {"set": set_resolution(*SCREEN_SIZE)}
    return None


def handle(method: str, path: str, q: dict, internal: bool) -> tuple[int, dict]:
    if internal:
        done = launch(method, path, q)
        if done is not None:
            return done
    if path == "/windows":
        return 200, {"windows": [{"title": t, "class": c} for _h, t, c, _p in top_windows() if t]}
    if (method, path) == ("GET", "/screen"):
        return screen_jpeg()
    if (method, path) == ("POST", "/audio"):
        return 200, {"moved": fix_audio()}
    if (method, path) == ("POST", "/close-window"):
        title = q.get("title", "")
        for hwnd, t, _c, _p in top_windows():
            if t == title:
                user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE
                return 200, {"closed": True}
        return 404, {"closed": False}
    z = ZOOM
    if z is None:
        return 503, {"error": "UI Automation is not available"}
    with z.lock, z.auto.UIAutomationInitializerInThread():
        done = zoom_request(z, method, path, q)
    return done or (404, {"error": f"unknown {method} {path}"})


def zoom_request(z: Zoom, method: str, path: str, q: dict) -> tuple[int, dict] | None:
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
        if q.get("reveal") == "1" and z.meeting() is not None:
            z.toolbar(z.meeting())
        return 200, {"windows": z.tree(q.get("window", ""), int(q.get("depth") or 14), int(q.get("max") or 4000))}
    if (method, path) == ("POST", "/press-text"):
        ok = z.press_named(q.get("title", ""))
        return (200 if ok else 404), {"pressed": ok}
    if (method, path) == ("POST", "/press-button"):
        ok = z.press_named(q.get("title", ""), ("ButtonControl",))
        return (200 if ok else 404), {"pressed": ok}
    if (method, path) == ("POST", "/press-menu"):
        return 404, {"pressed": False, "error": "Zoom on Windows has no menu bar"}
    return None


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
        try:
            # Starting programs and the like only for the controller (no Origin), never for the meeting page
            status, body = handle(method, u.path, q, internal=not origin)
        except Exception as e:  # noqa: BLE001
            status, body = 500, {"error": f"{type(e).__name__}: {e}"}
        self._send(status, body)


SERVE_TOKEN = ""


def audio_guard() -> None:
    """During a meeting, check every few seconds that Zoom's devices (the Windows defaults) are still the two
    cables, and set them back if not."""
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
    log_to(LOG_FILE)
    dpi_aware()
    SERVE_TOKEN = token()
    if not SERVE_TOKEN:
        die(f"Token file not found: {TOKEN_FILE}")
    if not set_resolution(*SCREEN_SIZE):
        log(f"The screen is not {SCREEN_SIZE[0]}x{SCREEN_SIZE[1]} and cannot be changed (see the VM's display)")
    try:
        ZOOM = Zoom()
    except Exception as e:  # noqa: BLE001
        log("UI Automation is not available (cannot press Zoom buttons):", e)
    threading.Thread(target=audio_guard, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    server.daemon_threads = True
    log(f"anima-meeting-body helper: 127.0.0.1:{PORT} (UI Automation {'available' if ZOOM else 'unavailable'})")
    server.serve_forever()


# ── Zoom ─────────────────────────────────────────────────────


def face_page_params(face: dict | None) -> dict:
    if not face or not face.get("face_url"):
        return {}
    try:
        key = FACE_TOKEN.read_text().strip()
    except OSError:
        log("Voice-driven face: no token file, using the frames face")
        return {}
    return {"face": "flashhead", **face, "face_token": key}


def bridge_url(anima: str, meeting_id: str, title: str, face: dict | None) -> str:
    q = {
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


def dismiss_notices() -> None:
    for pressed in control("POST", "/dismiss").get("pressed") or []:
        log("Closed a Zoom dialog:", pressed)


# ── Commands ─────────────────────────────────────────────────


def cmd_join(anima: str | None, url: str | None, title: str, face: dict | None) -> None:
    if not anima or not ANIMA_NAME.fullmatch(anima):
        die("Give an anima name")
    if not url:
        die("Give a Zoom URL")
    s = control("GET", "/state")
    if s.get("_status") != 200:
        die("Helper not answering (scheduled task AnimaMeetingControl):", s.get("error") or s.get("_status"))
    procs = control("GET", "/procs")
    if s.get("meeting") or procs.get("bridge"):
        die(f"Already in a meeting ({read_json(CURRENT).get('anima') or 'someone'}). Run leave first")
    profile = read_json(ANIMAS / anima / "meeting.json")
    display = (profile.get("display_name") or anima).strip()
    meeting_id, zoom_url = zoom_join_url(url, f"{display}（AI）")
    log(f"Meeting page ({anima}'s ears, voice and face{', face mode: ' + str(face.get('face')) if face else ''})")
    done = control("POST", "/launch-bridge?" + _query(url=bridge_url(anima, meeting_id, title, face)), timeout=60)
    if not done.get("pid"):
        die("The meeting page browser did not come up:", done.get("error") or done.get("_status"))
    log("Camera (meeting page → OBS Virtual Camera)")
    if not control("POST", "/camera-start").get("camera"):
        log("The camera feed did not start (see status, doctor)")
    STATE.mkdir(parents=True, exist_ok=True)
    CURRENT.write_text(
        json.dumps(
            {
                "anima": anima,
                "meeting_id": meeting_id,
                "title": title,
                "url": url,
                "joined_at": datetime.now().isoformat(timespec="seconds"),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    time.sleep(3)
    log(f"Joining Zoom: meeting {meeting_id} (display name {display}（AI）)")
    done = control("POST", "/launch-zoom?" + _query(url=zoom_url), timeout=60)
    if done.get("_status") != 200:
        die("Could not start Zoom:", done.get("error") or done.get("_status"))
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
    control("POST", "/maximize")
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
        control("POST", "/maximize")


def cmd_leave() -> None:
    who = read_json(CURRENT).get("anima")
    me = os.getpid()
    for p in processes("python.exe") + processes("pythonw.exe"):
        args = cmdline(p)
        if p.pid != me and "join" in args and any(a.lower().endswith("body.py") for a in args):
            try:
                p.terminate()
            except Exception:  # noqa: BLE001
                pass
    control("POST", "/leave", timeout=40)
    control("POST", "/quit-zoom", timeout=40)
    control("POST", "/camera-stop", timeout=30)  # before the page, so the camera does not look for it again
    control("POST", "/stop-bridge", timeout=40)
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
    procs = control("GET", "/procs")
    print(
        "Meeting page:",
        "running" if procs.get("bridge") else "closed",
        "/ camera (meeting page → OBS Virtual Camera):",
        "running" if procs.get("camera") else "stopped",
    )
    try:
        print("Audio routing:", audio_summary())
    except Exception as e:  # noqa: BLE001
        print("Audio routing: cannot read", e)
    if procs.get("bridge"):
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


def shot_rel(name: str) -> str:
    return (SHOTS / name).relative_to(HOME).as_posix()


def cmd_shot(out: str | None) -> None:
    """Writes the pictures to ~/.local/state/anima-meeting/shots and prints their paths relative to the home folder
    (the controller copies them back with scp and then deletes them with rm-shot)."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = Path(out).name if out else f"anima-meeting-{stamp}-page.png"
    if not SHOT_NAME.fullmatch(name):
        name = f"anima-meeting-{stamp}-page.png"
    SHOTS.mkdir(parents=True, exist_ok=True)
    stem = name[: -len(".png")].replace("-page", "")
    try:
        (SHOTS / name).write_bytes(base64.b64decode(cdp_call("Page.captureScreenshot", {"format": "png"})["data"]))
        print(shot_rel(name))
    except Exception as e:  # noqa: BLE001
        log("Could not capture the meeting page:", e)
    if control("GET", "/procs").get("camera") and CAMERA_FRAME.is_file():
        from PIL import Image

        Image.open(CAMERA_FRAME).save(SHOTS / f"{stem}-camera.png")
        print(shot_rel(f"{stem}-camera.png"))
    if control("POST", "/shot-zoom?" + _query(name=f"{stem}-zoom.png")).get("_status") == 200:
        print(shot_rel(f"{stem}-zoom.png"))


def task_state(name: str) -> str:
    done = subprocess.run(
        ["schtasks", "/query", "/tn", name, "/fo", "csv", "/nh"], capture_output=True, text=True, timeout=30
    )
    if done.returncode != 0:
        return "missing"
    fields = [f.strip('"') for f in (done.stdout.strip().splitlines() or [""])[0].split('","')]
    return fields[-1].strip('"') if fields else "?"


def cmd_doctor() -> None:
    def row(ok: bool, what: str, fix: str = "") -> None:
        print(f"  {'OK' if ok else 'NG'}  {what}{'' if ok else '  → ' + fix}")

    row(not screen_locked(), "Desktop session of anima is signed in and unlocked", "check automatic logon (setup.ps1)")
    state = task_state("AnimaMeetingControl")
    row(
        state == "Running",
        f"Zoom button helper (scheduled task AnimaMeetingControl: {state})",
        "schtasks /run /tn AnimaMeetingControl",
    )
    names = {(e["flow"], e["name"]) for e in audio_endpoints()}
    row(
        {("render", EARS_OUT), ("capture", EARS_IN)} <= names,
        f"VB-Audio Hi-Fi Cable ({EARS_OUT} → {EARS_IN})",
        "install HiFiCableAsioBridgeSetup (setup.ps1)",
    )
    row(
        {("render", MOUTH_OUT), ("capture", MOUTH_IN)} <= names,
        f"VB-Audio Virtual Cable ({MOUTH_OUT} → {MOUTH_IN})",
        "install VBCABLE_Setup_x64 (setup.ps1)",
    )
    try:
        summary = audio_summary()
        row(
            summary == f"default speaker {EARS_OUT}, default mic {MOUTH_IN}",
            f"Zoom's devices (Windows defaults): {summary}",
            "anima-meeting-body audio",
        )
    except Exception as e:  # noqa: BLE001
        row(False, f"Zoom's devices (Windows defaults): {e}", "pip install pycaw (setup.ps1)")
    row(obs_camera_registered(), "OBS Virtual Camera", "install OBS Studio (setup.ps1)")
    row(ZOOM_EXE.is_file(), "Zoom", "install ZoomInstallerFull.msi (setup.ps1)")
    row(CHROME_EXE.is_file(), "Google Chrome", "install googlechromestandaloneenterprise64.msi (setup.ps1)")
    s = control("GET", "/state")
    row(
        s.get("_status") == 200 and bool(s.get("ax")),
        "Helper can read Zoom through UI Automation (127.0.0.1:18510)",
        f"see {LOG_FILE}",
    )
    try:
        with urllib.request.urlopen(f"{SERVER}/", timeout=5) as res:
            reach = res.status == 200
    except Exception:  # noqa: BLE001
        reach = False
    row(reach, f"animaworks ({SERVER})", "on the host: systemctl --user restart anima-meeting-windows-tunnel")
    print(
        f"  Zoom devices: speaker = {EARS_OUT}, mic = {MOUTH_IN}, camera = OBS Virtual Camera"
        " (Zoom uses the Windows defaults; the helper sets them back every few seconds)"
    )


def obs_camera_registered() -> bool:
    import winreg

    try:
        winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, OBS_CAMERA_CLSID).Close()
        return True
    except OSError:
        return False


def reaches(anima: str) -> str:
    try:
        with urllib.request.urlopen(f"{SERVER}/api/voice/meeting-profile/{anima}", timeout=5) as res:
            return str(res.status)
    except urllib.error.HTTPError as e:
        return str(e.code)
    except Exception:  # noqa: BLE001
        return "000"


def main(argv: list[str]) -> None:
    cmd, args = (argv[0] if argv else ""), argv[1:]
    if cmd == "b64" and args:
        raw = args[0] + "=" * (-len(args[0]) % 4)
        decoded = json.loads(base64.urlsafe_b64decode(raw).decode("utf-8"))
        if not isinstance(decoded, list) or not decoded or decoded[0] == "b64":
            die("b64: expected a JSON list of arguments")
        return main([str(a) for a in decoded])
    if cmd == "serve":
        cmd_serve()
    elif cmd == "camera":
        cmd_camera()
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
        print("1" if screen_locked() else "0")
    elif cmd == "bridge-pid":
        print(control("GET", "/procs").get("bridge") or "")
    elif cmd == "reaches" and args and ANIMA_NAME.fullmatch(args[0]):
        print(reaches(args[0]))
    elif cmd == "mkdir" and args and ANIMA_NAME.fullmatch(args[0]):
        (ANIMAS / args[0]).mkdir(parents=True, exist_ok=True)
    elif cmd == "rm-shot" and args and SHOT_NAME.fullmatch(Path(args[0]).name):
        (SHOTS / Path(args[0]).name).unlink(missing_ok=True)
    elif cmd == "debug":
        print(json.dumps(control("GET", "/state?debug=1"), ensure_ascii=False, indent=1))
    else:
        print(__doc__.strip())
        sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
