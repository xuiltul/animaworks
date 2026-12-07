// AnimaMeetingControl — the meeting client's buttons, for an Anima attending a Zoom meeting on this Mac.
//
// Runs as a LaunchAgent (<label_prefix>.anima-meeting-control) in the logged-in user's session and needs
// the Accessibility permission (System Settings > Privacy & Security > Accessibility). It listens only on
// 127.0.0.1:18510; every request but OPTIONS needs the header X-Anima-Meeting-Token (the token file).
//
//   GET  /state            {"zoom", "meeting", "muted", "video", "ax"}  (+ ?debug=1: menus, windows, buttons)
//   POST /unmute | /mute   change the microphone only when it is not already so (reads Zoom's menu first)
//   POST /video-on | /video-off
//   POST /dismiss          press the safe button (OK, 了解, 続行, …) of Zoom's notice windows
//   POST /leave            quit Zoom (the meeting ends for this attendee)
//   GET  /windows?pid=N    the on-screen windows of a process (id, bounds), for the camera's window capture
//   POST /press-menu?menu=…&title=…     press one of Zoom's menu items (exact titles; for fixes without a rebuild)
//   POST /press-button?title=…          press a button in one of Zoom's windows (exact title)
//   POST /press-text?title=…            press (or select the row of) any element with that exact text
//   POST /click-text?title=…            a real mouse click on the element with that exact text
//   POST /close-window?title=…          close the Zoom window with that exact title
//   POST /choose?box=…&item=…           choose an item in a choice box (Zoom's settings: マイク → BlackHole 64ch)
//   GET  /screen                        a JPEG of Zoom's meeting window ({media_type, data: base64, width, height});
//                                       needs the Screen Recording permission (503 until granted)
//   GET  /participants                  who is in the meeting, from the gallery's tiles: [{name, muted}]
//   POST /chat?text=…                   write in the meeting chat (opens the chat panel when it is closed)
//   POST /share?title=…                 share the window with that title (the Anima's board) through Zoom's
//                                       share picker; {shared} (already sharing: {shared, already})
//   POST /share-stop                    stop sharing
//   GET  /tree?window=…&depth=…         the accessibility tree of Zoom's windows (for finding controls)
//   GET  /window.mjpeg?window=N&fps=F   one window (CGWindowID) as an MJPEG stream (multipart/x-mixed-replace),
//                                       for OBS's media source in a virtual machine: there OBS's own window
//                                       capture gets the frames but cannot draw them (no GPU import of the
//                                       paravirtualized surfaces). The token may come as ?token=… (ffmpeg).
//
// Zoom's menu bar says what the buttons would do ("オーディオのミュート解除" while muted), so the state is
// read from it, not guessed from key presses. The patterns can be changed in ~/.config/anima-meeting/control.json
// ({"unmute", "mute", "video_on", "video_off", "exclude": regex, "safe_buttons": [titles]}) without a rebuild:
// a rebuilt helper is a new app to macOS and needs the Accessibility permission again.

import AppKit
import ApplicationServices
import Foundation
import Network
import CoreMedia
import CoreVideo
import ImageIO
import ScreenCaptureKit

let zoomBundleId = "us.zoom.xos"
let listenPort: UInt16 = 18510
let tokenPath = (NSHomeDirectory() as NSString).appendingPathComponent(".config/anima-meeting/control.token")
let allowedOrigins: Set<String> = ["http://127.0.0.1:18500", "http://localhost:18500"]
let configPath = (NSHomeDirectory() as NSString).appendingPathComponent(".config/anima-meeting/control.json")

struct Patterns {
    var unmute = "ミュート.*解除|^unmute"
    var mute = "ミュート|^mute"
    var videoOn = "ビデオ.*(開始|オンにする)|^start video"
    var videoOff = "ビデオ.*(停止|オフにする)|^stop video"
    // items about everyone (host controls) are never ours to press
    var exclude = "全員|参加者|all|participant|everyone"
    // buttons that only acknowledge a notice or confirm joining (never 退出 / Leave / 終了 / キャンセル)
    var safeButtons: Set<String> = [
        "OK", "了解", "続行", "Continue", "Got it", "わかりました", "同意する", "I Agree", "Agree",
        "コンピューターオーディオで参加", "Join with Computer Audio", "ビデオ付きで参加", "Join with Video", "参加", "Join",
        // "The installation was successful" after an update: it sat over the settings window in the meeting VM and
        // took the clicks meant for the speaker box (12/3)
        "Done", "完了",
    ]
}

func patterns() -> Patterns {
    var p = Patterns()
    guard let data = FileManager.default.contents(atPath: configPath),
          let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return p }
    if let v = json["unmute"] as? String { p.unmute = v }
    if let v = json["mute"] as? String { p.mute = v }
    if let v = json["video_on"] as? String { p.videoOn = v }
    if let v = json["video_off"] as? String { p.videoOff = v }
    if let v = json["exclude"] as? String { p.exclude = v }
    if let v = json["safe_buttons"] as? [String] { p.safeButtons = Set(v) }
    return p
}

// MARK: - Accessibility

func axTrusted(prompt: Bool) -> Bool {
    let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
    return AXIsProcessTrustedWithOptions([key: prompt] as CFDictionary)
}

func attr(_ element: AXUIElement, _ name: String) -> AnyObject? {
    var value: AnyObject?
    return AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success ? value : nil
}

func element(_ value: AnyObject?) -> AXUIElement? {
    guard let value, CFGetTypeID(value) == AXUIElementGetTypeID() else { return nil }
    return (value as! AXUIElement)
}

func children(_ element: AXUIElement) -> [AXUIElement] {
    guard let list = attr(element, kAXChildrenAttribute as String) as? [AnyObject] else { return [] }
    return list.compactMap { ax in CFGetTypeID(ax) == AXUIElementGetTypeID() ? (ax as! AXUIElement) : nil }
}

func text(_ element: AXUIElement, _ name: String) -> String { (attr(element, name) as? String) ?? "" }

func zoomApp() -> NSRunningApplication? {
    NSRunningApplication.runningApplications(withBundleIdentifier: zoomBundleId).first { !$0.isTerminated }
}

struct MenuItem {
    let menu: String
    let title: String
    let element: AXUIElement
    let enabled: Bool
}

func menuItems(_ app: NSRunningApplication) -> [MenuItem] {
    let root = AXUIElementCreateApplication(app.processIdentifier)
    guard let bar = element(attr(root, kAXMenuBarAttribute as String)) else { return [] }
    var items: [MenuItem] = []
    for top in children(bar) {
        let menuTitle = text(top, kAXTitleAttribute as String)
        for menu in children(top) {
            for item in children(menu) {
                let title = text(item, kAXTitleAttribute as String)
                if title.isEmpty { continue }
                let enabled = (attr(item, kAXEnabledAttribute as String) as? Bool) ?? false
                items.append(MenuItem(menu: menuTitle, title: title, element: item, enabled: enabled))
            }
        }
    }
    return items
}

func matches(_ value: String, _ pattern: String) -> Bool {
    value.range(of: pattern, options: [.regularExpression, .caseInsensitive]) != nil
}

struct ZoomState {
    var zoom = false
    var meeting = false
    var muted: Bool?
    var video: Bool?
    var unmuteItem: MenuItem?
    var muteItem: MenuItem?
    var videoStartItem: MenuItem?
    var videoStopItem: MenuItem?
    var items: [MenuItem] = []
}

func readState() -> ZoomState {
    var state = ZoomState()
    guard let app = zoomApp() else { return state }
    state.zoom = true
    state.items = menuItems(app)
    let p = patterns()
    for item in state.items where !matches(item.title, p.exclude) {
        if matches(item.title, p.unmute) { state.unmuteItem = item }
        else if matches(item.title, p.mute) { state.muteItem = item }
        else if matches(item.title, p.videoOn) { state.videoStartItem = item }
        else if matches(item.title, p.videoOff) { state.videoStopItem = item }
    }
    if state.unmuteItem != nil { state.muted = true } else if state.muteItem != nil { state.muted = false }
    if state.videoStopItem != nil { state.video = true } else if state.videoStartItem != nil { state.video = false }
    state.meeting = state.muted != nil || state.video != nil
    return state
}

func press(_ item: MenuItem?) -> Bool {
    guard let item else { return false }
    return AXUIElementPerformAction(item.element, kAXPressAction as CFString) == .success
}

func buttons(in root: AXUIElement, depth: Int = 0) -> [AXUIElement] {
    if depth > 8 { return [] }
    var found: [AXUIElement] = []
    for child in children(root) {
        if text(child, kAXRoleAttribute as String) == kAXButtonRole as String { found.append(child) }
        found += buttons(in: child, depth: depth + 1)
    }
    return found
}

// The words a window shows (static texts and text values): the debug view reads error notices with it.
func texts(in root: AXUIElement, depth: Int = 0) -> [String] {
    if depth > 10 { return [] }
    var found: [String] = []
    for child in children(root) {
        let role = text(child, kAXRoleAttribute as String)
        if role == kAXStaticTextRole as String || role == kAXTextAreaRole as String || role == kAXHeadingRole {
            let value = text(child, kAXValueAttribute as String)
            let label = value.isEmpty ? text(child, kAXDescriptionAttribute as String) : value
            if !label.isEmpty { found.append(label) }
        } else if role == kAXPopUpButtonRole as String || role == kAXComboBoxRole as String || role == "AXMenuButton" {
            // a choice box (Zoom's settings: microphone, speaker, camera): its label and what is chosen
            let label = text(child, kAXDescriptionAttribute as String)
            let title = text(child, kAXTitleAttribute as String)
            found.append("[選択] \(label.isEmpty ? title : label) = \(text(child, kAXValueAttribute as String))")
        }
        found += texts(in: child, depth: depth + 1)
    }
    return found
}

// An element (any role) whose title, value or description is exactly `label`, for /press-text.
func element(labelled label: String, in root: AXUIElement, depth: Int = 0) -> AXUIElement? {
    if depth > 12 { return nil }
    for child in children(root) {
        let names = [kAXTitleAttribute, kAXValueAttribute, kAXDescriptionAttribute].map { text(child, $0 as String) }
        if names.contains(label) { return child }
        if let found = element(labelled: label, in: child, depth: depth + 1) { return found }
    }
    return nil
}

// Press it; a sidebar entry is a text in a row that cannot be pressed: select the row instead.
func pressOrSelect(_ target: AXUIElement) -> Bool {
    if AXUIElementPerformAction(target, kAXPressAction as CFString) == .success { return true }
    var node: AXUIElement? = target
    for _ in 0..<4 {
        guard let current = node else { break }
        if text(current, kAXRoleAttribute as String) == kAXRowRole as String {
            return AXUIElementSetAttributeValue(current, kAXSelectedAttribute as CFString, kCFBooleanTrue) == .success
        }
        node = attr(current, kAXParentAttribute as String).map { $0 as! AXUIElement }
    }
    return false
}

// The accessibility tree of a window, for finding Zoom's controls (GET /tree): role, names, value, children.
func tree(_ element: AXUIElement, depth: Int, budget: inout Int) -> [String: Any] {
    budget -= 1
    var node: [String: Any] = ["role": text(element, kAXRoleAttribute as String)]
    for (key, name) in [("sub", kAXSubroleAttribute), ("title", kAXTitleAttribute), ("desc", kAXDescriptionAttribute),
                        ("id", kAXIdentifierAttribute), ("help", kAXHelpAttribute)] {
        let value = text(element, name as String)
        if !value.isEmpty { node[key] = value }
    }
    if let value = attr(element, kAXValueAttribute as String) {
        let shown = (value as? String) ?? (value as? NSNumber)?.stringValue ?? ""
        if !shown.isEmpty { node["value"] = String(shown.prefix(120)) }
    }
    if depth > 0, budget > 0 {
        var kids: [[String: Any]] = []
        for child in children(element) where budget > 0 { kids.append(tree(child, depth: depth - 1, budget: &budget)) }
        if !kids.isEmpty { node["children"] = kids }
    }
    return node
}

func elements(role: String, in root: AXUIElement, depth: Int = 0) -> [AXUIElement] {
    if depth > 12 { return [] }
    var found: [AXUIElement] = []
    for child in children(root) {
        if text(child, kAXRoleAttribute as String) == role { found.append(child) }
        found += elements(role: role, in: child, depth: depth + 1)
    }
    return found
}

// A mouse click in the middle of an element: for Zoom's own controls that take no accessibility action.
func click(_ element: AXUIElement) -> Bool {
    var position = CGPoint.zero, size = CGSize.zero
    guard let p = attr(element, kAXPositionAttribute as String), let z = attr(element, kAXSizeAttribute as String),
          AXValueGetValue(p as! AXValue, .cgPoint, &position), AXValueGetValue(z as! AXValue, .cgSize, &size) else { return false }
    let at = CGPoint(x: position.x + size.width / 2, y: position.y + size.height / 2)
    zoomApp()?.activate()
    Thread.sleep(forTimeInterval: 0.2)
    // move there first: Zoom's own controls react to the press only once the pointer has entered them
    // (in the meeting VM a bare down/up at a new spot did not open the speaker box, 12/3)
    let source = CGEventSource(stateID: .hidSystemState)
    CGEvent(mouseEventSource: source, mouseType: .mouseMoved, mouseCursorPosition: at, mouseButton: .left)?.post(tap: .cghidEventTap)
    Thread.sleep(forTimeInterval: 0.15)
    for type in [CGEventType.leftMouseDown, .leftMouseUp] {
        CGEvent(mouseEventSource: source, mouseType: type, mouseCursorPosition: at, mouseButton: .left)?.post(tap: .cghidEventTap)
        Thread.sleep(forTimeInterval: 0.08)
    }
    return true
}

// Choose `item` in the choice box whose label starts with `box` (Zoom's settings: マイク, スピーカー, カメラ):
// open it, press the menu item with that title, and say what the box shows afterwards.
func choose(box: String, item: String) -> (Int, [String: Any]) {
    guard let app = zoomApp() else { return (409, ["error": "Zoom is not running"]) }
    let boxRoles = [kAXPopUpButtonRole as String, kAXComboBoxRole as String, "AXMenuButton"]
    let boxes = zoomWindows().flatMap { window in boxRoles.flatMap { elements(role: $0, in: window) } }
    let name = { (e: AXUIElement) -> String in
        let d = text(e, kAXDescriptionAttribute as String)
        return d.isEmpty ? text(e, kAXTitleAttribute as String) : d
    }
    guard let popup = boxes.first(where: { name($0).hasPrefix(box) }) else {
        return (404, ["error": "no choice box \(box)", "boxes": boxes.map(name)])
    }
    let appElement = AXUIElementCreateApplication(app.processIdentifier)
    // Zoom titles them "BlackHole 64ch, 選択されていません, メニュー アイテム, 3 of 4"
    let isItem = { (t: String) in t == item || t.hasPrefix(item + ",") }
    // Try each way of opening in turn. AXPress can report success without opening anything (the English Zoom 7.2.5
    // in the meeting VM, 12/3: the speaker box stayed shut and no menu items appeared), so only a menu that shows
    // items counts as open; otherwise go on to the next way, ending with a real click on the box.
    let openers: [() -> Bool] = [
        { AXUIElementPerformAction(popup, kAXPressAction as CFString) == .success },
        { AXUIElementPerformAction(popup, kAXShowMenuAction as CFString) == .success },
        { click(popup) },
    ]
    var titles: [String] = []
    var anyOpened = false
    for open in openers {
        guard open() else { continue }
        anyOpened = true
        for _ in 0..<25 {  // up to 2.5 s: the VM draws in software and the menu comes late
            Thread.sleep(forTimeInterval: 0.1)
            let roots = [popup] + children(appElement).filter { text($0, kAXRoleAttribute as String) != kAXMenuBarRole as String }
            let items = roots.flatMap { elements(role: kAXMenuItemRole as String, in: $0) }
            if items.isEmpty { continue }
            titles = items.map { text($0, kAXTitleAttribute as String) }
            if let target = items.first(where: { isItem(text($0, kAXTitleAttribute as String)) }) {
                let pressed = AXUIElementPerformAction(target, kAXPressAction as CFString) == .success
                Thread.sleep(forTimeInterval: 0.5)
                return (200, ["pressed": pressed, "now": name(popup)])
            }
        }
        if !titles.isEmpty { break }  // the menu is open but has no such item
    }
    guard anyOpened else { return (500, ["error": "could not open", "role": text(popup, kAXRoleAttribute as String)]) }
    // not found: close the menu again
    for menu in elements(role: kAXMenuRole as String, in: popup) { AXUIElementPerformAction(menu, kAXCancelAction as CFString) }
    for menu in children(appElement).filter({ text($0, kAXRoleAttribute as String) == kAXMenuRole as String }) {
        AXUIElementPerformAction(menu, kAXCancelAction as CFString)
    }
    return (404, ["error": "no item \(item)", "items": titles])
}

func buttonTitle(_ button: AXUIElement) -> String {
    let title = text(button, kAXTitleAttribute as String)
    return title.isEmpty ? text(button, kAXDescriptionAttribute as String) : title
}

func zoomWindows() -> [AXUIElement] {
    guard let app = zoomApp() else { return [] }
    return children(AXUIElementCreateApplication(app.processIdentifier)).filter {
        text($0, kAXRoleAttribute as String) == kAXWindowRole as String
    }
}

func dismissNotices() -> [String] {
    let safeButtons = patterns().safeButtons
    var pressed: [String] = []
    for window in zoomWindows() {
        for button in buttons(in: window) {
            let title = buttonTitle(button).trimmingCharacters(in: .whitespaces)
            if safeButtons.contains(title),
               AXUIElementPerformAction(button, kAXPressAction as CFString) == .success {
                pressed.append("\(text(window, kAXTitleAttribute as String)): \(title)")
                break
            }
        }
    }
    return pressed
}

func windowsOf(pid: pid_t) -> [[String: Any]] {
    let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []
    return list.compactMap { info in
        guard (info[kCGWindowOwnerPID as String] as? Int).map(pid_t.init) == pid,
              (info[kCGWindowLayer as String] as? Int) == 0,
              let id = info[kCGWindowNumber as String] as? Int,
              let bounds = info[kCGWindowBounds as String] as? [String: Any] else { return nil }
        return ["id": id, "bounds": bounds]
    }
}

// MARK: - Participants and chat

func meetingWindow() -> AXUIElement? {
    zoomWindows().first { text($0, kAXIdentifierAttribute as String) == "zm.meeting.window.main" }
        ?? zoomWindows().first { matches(text($0, kAXTitleAttribute as String), "ミーティング|meeting") }
}

// Each video tile says "山田 太郎, ミュート解除されたコンピュータ オーディオ, Video on" (name, audio state, video state).
func participants() -> [[String: Any]] {
    guard let window = meetingWindow() else { return [] }
    return elements(role: kAXTabGroupRole as String, in: window).compactMap { tile in
        let parts = text(tile, kAXDescriptionAttribute as String).components(separatedBy: ", ")
        guard parts.count >= 2, !parts[0].trimmingCharacters(in: .whitespaces).isEmpty else { return nil }
        let audio = parts[1]
        var muted: Any = NSNull()
        if matches(audio, "ミュート解除|unmuted") { muted = false }
        else if matches(audio, "ミュート|muted|オーディオなし|no audio") { muted = true }
        return ["name": parts[0].trimmingCharacters(in: .whitespaces), "muted": muted, "audio": audio]
    }
}

// The chat box is labelled "全員 にメッセージを送信" in Japanese, "Message Everyone" (Zoom 7: "Message %@",
// "Message %@ or type '/' to see commands") in English.
func chatInput() -> AXUIElement? {
    for window in zoomWindows() {
        if let box = elements(role: kAXTextAreaRole as String, in: window).first(where: {
            matches(text($0, kAXDescriptionAttribute as String), "メッセージを送信|^message |send a message|message to")
        }) { return box }
    }
    return nil
}

func value(of element: AXUIElement) -> String { text(element, kAXValueAttribute as String) }

// Type the message into the chat box and press 送信 (the panel is opened from the 表示 menu when closed).
func postChat(_ message: String) -> (Int, [String: Any]) {
    let message = message.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !message.isEmpty else { return (400, ["posted": false, "error": "empty text"]) }
    guard zoomApp() != nil else { return (409, ["posted": false, "error": "Zoom is not running"]) }
    var box = chatInput()
    if box == nil {
        let item = readState().items.first { matches($0.title, "^チャットを表示|^show chat") }
        guard press(item) else { return (409, ["posted": false, "error": "no chat in this meeting"]) }
        for _ in 0..<30 where box == nil {
            Thread.sleep(forTimeInterval: 0.1)
            box = chatInput()
        }
    }
    guard let box else { return (500, ["posted": false, "error": "the chat box did not appear"]) }
    guard AXUIElementSetAttributeValue(box, kAXValueAttribute as CFString, message as CFString) == .success else {
        return (500, ["posted": false, "error": "could not type into the chat box"])
    }
    Thread.sleep(forTimeInterval: 0.2)
    // the send button sits next to the box; Return in the box when it takes no press
    var sent = false
    if let parent = element(attr(box, kAXParentAttribute as String)).flatMap({ element(attr($0, kAXParentAttribute as String)) }),
       let send = buttons(in: parent).first(where: { matches(buttonTitle($0), "^送信$|^send$") }) {
        sent = AXUIElementPerformAction(send, kAXPressAction as CFString) == .success
    }
    for _ in 0..<15 where !value(of: box).isEmpty {
        Thread.sleep(forTimeInterval: 0.1)
    }
    if !value(of: box).isEmpty {
        AXUIElementSetAttributeValue(box, kAXFocusedAttribute as CFString, kCFBooleanTrue)
        zoomApp()?.activate()
        Thread.sleep(forTimeInterval: 0.2)
        for down in [true, false] {
            CGEvent(keyboardEventSource: nil, virtualKey: 36, keyDown: down)?.post(tap: .cghidEventTap)
            Thread.sleep(forTimeInterval: 0.05)
        }
        for _ in 0..<15 where !value(of: box).isEmpty { Thread.sleep(forTimeInterval: 0.1) }
        sent = value(of: box).isEmpty
    }
    return sent && value(of: box).isEmpty
        ? (200, ["posted": true])
        : (500, ["posted": false, "error": "the message stayed in the chat box"])
}

// MARK: - Screen sharing (the Anima's board window)

// Zoom's words, Japanese and English (the meeting VM's Zoom is English).
let shareStartPattern = "^画面共有$|^画面を共有|^share screen"
let shareStopPattern = "^共有の停止$|^共有を停止$|^stop share$|^stop sharing$"
let sharingPattern = "画面共有中|あなたが.*共有しています|you are screen sharing|you're sharing|you are sharing your screen"
let pickerPattern = "共有するウィンドウ|^\\[画面共有\\] ウィンドウ|select a window or an application|share screen window"
// the English Zoom 7.2.5 names the button after the chosen window: "Share - さくらのボード" (12/07 in the meeting VM)
let shareButtonPattern = "^(共有|share)( - |$)"
let shareRefusedPattern = "参加者の画面共有を無効|許可されていません|他の参加者が共有している間|他のユーザーが共有しているとき|"
    + "画面共有の開始に失敗|host disabled participant screen sharing|restricted from screen sharing|"
    + "while the other participant is sharing|when others are sharing|screen sharing has failed"

// An element (any role) whose title, value or description contains `needle`.
func element(containing needle: String, in root: AXUIElement, depth: Int = 0) -> AXUIElement? {
    if depth > 14 { return nil }
    for child in children(root) {
        let names = [kAXTitleAttribute, kAXValueAttribute, kAXDescriptionAttribute].map { text(child, $0 as String) }
        if names.contains(where: { $0.contains(needle) }) { return child }
        if let found = element(containing: needle, in: child, depth: depth + 1) { return found }
    }
    return nil
}

func zoomTexts() -> [String] {
    zoomWindows().flatMap { [text($0, kAXTitleAttribute as String)] + texts(in: $0) + buttons(in: $0).map(buttonTitle) }
        .filter { !$0.isEmpty }
}

func isSharing() -> Bool {
    if readState().items.contains(where: { matches($0.title, shareStopPattern) }) { return true }
    return zoomTexts().contains { matches($0, sharingPattern) || matches($0, shareStopPattern) }
}

func sharePicker() -> AXUIElement? {
    zoomWindows().first { window in
        matches(text(window, kAXTitleAttribute as String), pickerPattern) || texts(in: window).contains { matches($0, pickerPattern) }
    }
}

func refusal() -> String? { zoomTexts().first { matches($0, shareRefusedPattern) } }

// Share the window titled `title` (another app's window, such as the Anima's board in Chrome) in the meeting:
// open Zoom's share picker (its menu item, else ⌘⇧S), choose the window, press 共有 / Share.
func shareWindow(titled title: String) -> (Int, [String: Any]) {
    guard !title.isEmpty else { return (400, ["shared": false, "error": "title=<window title>"]) }
    guard readState().meeting else { return (409, ["shared": false, "error": "not in a meeting"]) }
    if isSharing() { return (200, ["shared": true, "already": true]) }
    var picker = sharePicker()
    if picker == nil {
        if let item = readState().items.first(where: { matches($0.title, shareStartPattern) && $0.enabled }) {
            _ = press(item)
        } else {
            zoomApp()?.activate()
            Thread.sleep(forTimeInterval: 0.3)
            for down in [true, false] {  // ⌘⇧S
                let key = CGEvent(keyboardEventSource: nil, virtualKey: 1, keyDown: down)
                key?.flags = [.maskCommand, .maskShift]
                key?.post(tap: .cghidEventTap)
                Thread.sleep(forTimeInterval: 0.05)
            }
        }
        for _ in 0..<50 where picker == nil {  // the picker draws its window thumbnails slowly in the VM
            Thread.sleep(forTimeInterval: 0.1)
            if let refused = refusal() { return (409, ["shared": false, "error": refused]) }
            picker = sharePicker()
        }
    }
    guard let picker else {
        return (500, ["shared": false, "error": "the share picker did not open", "seen": Array(zoomTexts().prefix(40))])
    }
    var target: AXUIElement?
    for _ in 0..<30 where target == nil {  // thumbnails of other apps' windows come in after the picker opens
        target = element(containing: title, in: picker)
        if target == nil { Thread.sleep(forTimeInterval: 0.1) }
    }
    guard let target else {
        return (404, ["shared": false, "error": "no window \(title) in the share picker",
                      "seen": Array(texts(in: picker).prefix(40))])
    }
    if !pressOrSelect(target) { _ = click(target) }
    Thread.sleep(forTimeInterval: 0.3)
    guard let share = buttons(in: picker).first(where: { matches(buttonTitle($0), shareButtonPattern) }) else {
        return (500, ["shared": false, "error": "no Share button in the picker", "buttons": buttons(in: picker).map(buttonTitle)])
    }
    if AXUIElementPerformAction(share, kAXPressAction as CFString) != .success { _ = click(share) }
    for _ in 0..<60 {
        Thread.sleep(forTimeInterval: 0.1)
        if isSharing() { return (200, ["shared": true]) }
        if let refused = refusal() { return (409, ["shared": false, "error": refused]) }
    }
    return (500, ["shared": false, "error": "the share did not start", "seen": Array(zoomTexts().prefix(40))])
}

func stopSharing() -> (Int, [String: Any]) {
    guard zoomApp() != nil else { return (200, ["stopped": true, "zoom": false]) }
    if !isSharing() { return (200, ["stopped": true, "already": true]) }
    if let item = readState().items.first(where: { matches($0.title, shareStopPattern) }) {
        _ = press(item)
    } else if let button = zoomWindows().lazy.flatMap({ buttons(in: $0) }).first(where: { matches(buttonTitle($0), shareStopPattern) }) {
        if AXUIElementPerformAction(button, kAXPressAction as CFString) != .success { _ = click(button) }
    }
    for _ in 0..<30 {
        Thread.sleep(forTimeInterval: 0.1)
        if !isSharing() { return (200, ["stopped": true]) }
    }
    return (500, ["stopped": false, "error": "the share did not stop"])
}

// MARK: - Requests

func stateJSON(_ state: ZoomState, debug: Bool) -> [String: Any] {
    var out: [String: Any] = [
        "ax": axTrusted(prompt: false), "zoom": state.zoom, "meeting": state.meeting,
        "muted": state.muted as Any? ?? NSNull(), "video": state.video as Any? ?? NSNull(),
    ]
    if debug {
        out["menus"] = state.items.map { "\($0.menu) > \($0.title)\($0.enabled ? "" : " (disabled)")" }
        out["windows"] = zoomWindows().map { window in
            ["title": text(window, kAXTitleAttribute as String), "buttons": buttons(in: window).map(buttonTitle).filter { !$0.isEmpty },
             "texts": texts(in: window)]
        }
    }
    return out
}

// Zoom redraws its menu a moment after a press: wait (up to 3 s) until the state shows the change.
func settle(_ changed: (ZoomState) -> Bool) -> ZoomState {
    var state = readState()
    for _ in 0..<30 where !changed(state) {
        Thread.sleep(forTimeInterval: 0.1)
        state = readState()
    }
    return state
}

func handle(method: String, path: String, query: [String: String]) -> (Int, [String: Any]) {
    if path == "/windows" {
        guard let pid = query["pid"].flatMap(Int32.init) else { return (400, ["error": "pid"]) }
        return (200, ["windows": windowsOf(pid: pid)])
    }
    guard axTrusted(prompt: false) else {
        return (503, ["error": "Accessibility is not granted to AnimaMeetingControl"])
    }
    switch (method, path) {
    case ("GET", "/state"):
        return (200, stateJSON(readState(), debug: query["debug"] == "1"))
    case ("GET", "/participants"):
        guard readState().meeting else { return (409, ["error": "not in a meeting", "participants": []]) }
        return (200, ["participants": participants()])
    case ("POST", "/chat"):
        return postChat(query["text"] ?? "")
    case ("POST", "/share"):
        return shareWindow(titled: query["title"] ?? "")
    case ("POST", "/share-stop"):
        return stopSharing()
    case ("GET", "/tree"):
        let depth = Int(query["depth"] ?? "") ?? 14
        var budget = Int(query["max"] ?? "") ?? 4000
        let wanted = query["window"] ?? ""
        // ?app=<bundle id>: another app's windows (a system dialog in front of the meeting, for example)
        var windows = zoomWindows()
        if let bundle = query["app"], let other = NSRunningApplication.runningApplications(withBundleIdentifier: bundle).first {
            windows = children(AXUIElementCreateApplication(other.processIdentifier)).filter {
                text($0, kAXRoleAttribute as String) == kAXWindowRole as String
            }
        }
        windows = windows.filter { wanted.isEmpty || text($0, kAXTitleAttribute as String).contains(wanted) }
        return (200, ["windows": windows.map { tree($0, depth: depth, budget: &budget) }])
    case ("POST", "/unmute"), ("POST", "/mute"):
        let want = path == "/unmute"
        var state = readState()
        guard state.meeting else { return (409, stateJSON(state, debug: false).merging(["error": "not in a meeting"]) { $1 }) }
        var changed = false
        if want, state.muted == true { changed = press(state.unmuteItem) }
        if !want, state.muted == false { changed = press(state.muteItem) }
        if changed { state = settle { $0.muted == !want } }
        return (200, stateJSON(state, debug: false).merging(["changed": changed]) { $1 })
    case ("POST", "/video-on"), ("POST", "/video-off"):
        let want = path == "/video-on"
        var state = readState()
        guard state.meeting else { return (409, ["error": "not in a meeting"]) }
        var changed = false
        if want, state.video == false { changed = press(state.videoStartItem) }
        if !want, state.video == true { changed = press(state.videoStopItem) }
        if changed { state = settle { $0.video == want } }
        return (200, stateJSON(state, debug: false).merging(["changed": changed]) { $1 })
    case ("POST", "/press-menu"):
        let state = readState()
        let item = state.items.first { $0.menu == (query["menu"] ?? "") && $0.title == (query["title"] ?? "") }
        return (item == nil ? 404 : 200, ["pressed": press(item)])
    case ("POST", "/choose"):
        return choose(box: query["box"] ?? "", item: query["item"] ?? "")
    case ("POST", "/press-text"):
        for window in zoomWindows() {
            if let target = element(labelled: query["title"] ?? "", in: window) {
                return (200, ["pressed": pressOrSelect(target)])
            }
        }
        return (404, ["pressed": false])
    case ("POST", "/close-window"):
        // close the Zoom window with that exact title (the settings window, after choosing the audio devices)
        for window in zoomWindows() where text(window, kAXTitleAttribute as String) == (query["title"] ?? "") {
            if let close = attr(window, kAXCloseButtonAttribute as String) {
                return (200, ["closed": AXUIElementPerformAction(close as! AXUIElement, kAXPressAction as CFString) == .success])
            }
        }
        return (404, ["closed": false])
    case ("POST", "/click-text"):
        // a real mouse click on the element with that exact text (for Zoom's controls that ignore AXPress)
        for window in zoomWindows() {
            if let target = element(labelled: query["title"] ?? "", in: window) {
                return (200, ["clicked": click(target)])
            }
        }
        return (404, ["clicked": false])
    case ("POST", "/press-button"):
        // ?app=<bundle id>: a button of another app's window (a system dialog in front of the meeting)
        var windows = zoomWindows()
        if let bundle = query["app"], let other = NSRunningApplication.runningApplications(withBundleIdentifier: bundle).first {
            windows = children(AXUIElementCreateApplication(other.processIdentifier))
        }
        for window in windows {
            if let button = buttons(in: window).first(where: { buttonTitle($0) == (query["title"] ?? "") }) {
                return (200, ["pressed": AXUIElementPerformAction(button, kAXPressAction as CFString) == .success])
            }
        }
        return (404, ["pressed": false])
    case ("POST", "/dismiss"):
        return (200, ["pressed": dismissNotices()])
    case ("POST", "/leave"):
        guard let app = zoomApp() else { return (200, ["left": false, "zoom": false]) }
        app.terminate()
        for _ in 0..<30 where !app.isTerminated { Thread.sleep(forTimeInterval: 0.1) }
        if !app.isTerminated { app.forceTerminate() }
        return (200, ["left": true])
    default:
        return (404, ["error": "unknown \(method) \(path)"])
    }
}

// MARK: - HTTP (loopback only)

func loadToken() -> String {
    if let saved = try? String(contentsOfFile: tokenPath, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines),
       !saved.isEmpty { return saved }
    let token = (0..<32).map { _ in String(format: "%02x", UInt8.random(in: 0...255)) }.joined()
    try? FileManager.default.createDirectory(atPath: (tokenPath as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
    FileManager.default.createFile(atPath: tokenPath, contents: Data(token.utf8), attributes: [.posixPermissions: 0o600])
    return token
}

let token = loadToken()

func respond(_ connection: NWConnection, status: Int, body: [String: Any], origin: String?) {
    let data = (try? JSONSerialization.data(withJSONObject: body, options: [.sortedKeys])) ?? Data("{}".utf8)
    var head = "HTTP/1.1 \(status) \(status == 200 ? "OK" : "Error")\r\nContent-Type: application/json\r\n"
    head += "Content-Length: \(data.count)\r\nConnection: close\r\nCache-Control: no-store\r\n"
    if let origin, allowedOrigins.contains(origin) {
        head += "Access-Control-Allow-Origin: \(origin)\r\nVary: Origin\r\n"
        head += "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: X-Anima-Meeting-Token\r\n"
        head += "Access-Control-Allow-Private-Network: true\r\n"
    }
    connection.send(content: Data((head + "\r\n").utf8) + data, completion: .contentProcessed { _ in connection.cancel() })
}

// MARK: - The meeting window as a picture

let screenMaxWidth: CGFloat = 1600

func captureMeetingWindow(_ done: @escaping (Int, [String: Any]) -> Void) {
    guard CGPreflightScreenCaptureAccess() else {
        _ = CGRequestScreenCaptureAccess()  // macOS shows its prompt / adds the app to the list
        done(503, ["error": "Screen Recording is not granted to AnimaMeetingControl"]); return
    }
    guard let zoom = zoomApp() else { done(409, ["error": "Zoom is not running"]); return }
    SCShareableContent.getExcludingDesktopWindows(true, onScreenWindowsOnly: true) { content, error in
        guard let content else { done(500, ["error": "windows: \(error?.localizedDescription ?? "none")"]); return }
        let windows = content.windows.filter {
            $0.owningApplication?.processID == zoom.processIdentifier && $0.windowLayer == 0 && $0.frame.width > 300
        }
        // the meeting window ("Zoom ミーティング"), else Zoom's largest window
        let meeting = windows.first { matches($0.title ?? "", "ミーティング|meeting") }
            ?? windows.max { $0.frame.width * $0.frame.height < $1.frame.width * $1.frame.height }
        guard let window = meeting else { done(404, ["error": "no Zoom window on screen"]); return }
        let filter = SCContentFilter(desktopIndependentWindow: window)
        let config = SCStreamConfiguration()
        // in pixels (Retina: 2 per point), at most screenMaxWidth wide
        let pixels = CGFloat(filter.pointPixelScale)
        var width = window.frame.width * pixels, height = window.frame.height * pixels
        if width > screenMaxWidth { height = height * screenMaxWidth / width; width = screenMaxWidth }
        config.width = Int(width)
        config.height = Int(height)
        config.showsCursor = false
        SCScreenshotManager.captureImage(contentFilter: filter, configuration: config) { image, error in
            guard let image else { done(500, ["error": "capture: \(error?.localizedDescription ?? "none")"]); return }
            guard let jpeg = NSBitmapImageRep(cgImage: image).representation(using: .jpeg, properties: [.compressionFactor: 0.7]) else {
                done(500, ["error": "jpeg"]); return
            }
            done(200, ["media_type": "image/jpeg", "data": jpeg.base64EncodedString(),
                       "width": image.width, "height": image.height, "title": window.title ?? ""])
        }
    }
}

// MARK: - A window as an MJPEG stream

final class WindowStream: NSObject, SCStreamOutput, SCStreamDelegate {
    static var active: [ObjectIdentifier: WindowStream] = [:]  // main queue only
    let connection: NWConnection
    let queue = DispatchQueue(label: "window-stream")
    var stream: SCStream?
    var timer: DispatchSourceTimer?
    var latest: Data?      // the newest frame as JPEG (queue only)
    var sending = false    // a frame is on the wire: skip ticks until it is out (a slow reader drops frames)
    var stopped = false

    init(connection: NWConnection) { self.connection = connection }

    func start(windowID: CGWindowID, fps: Int, origin: String?) {
        WindowStream.active[ObjectIdentifier(self)] = self
        SCShareableContent.getExcludingDesktopWindows(false, onScreenWindowsOnly: false) { content, error in
            guard let window = content?.windows.first(where: { $0.windowID == windowID }) else {
                DispatchQueue.main.async {
                    respond(self.connection, status: 404, body: ["error": "no window \(windowID)"], origin: origin)
                    WindowStream.active[ObjectIdentifier(self)] = nil
                }
                return
            }
            let filter = SCContentFilter(desktopIndependentWindow: window)
            let config = SCStreamConfiguration()
            let pixels = CGFloat(filter.pointPixelScale)
            var width = window.frame.width * pixels, height = window.frame.height * pixels
            if width > screenMaxWidth { height = height * screenMaxWidth / width; width = screenMaxWidth }
            config.width = Int(width)
            config.height = Int(height)
            config.showsCursor = false
            config.pixelFormat = kCVPixelFormatType_32BGRA
            config.minimumFrameInterval = CMTime(value: 1, timescale: CMTimeScale(max(1, min(fps, 30))))
            config.queueDepth = 3
            let stream = SCStream(filter: filter, configuration: config, delegate: self)
            do {
                try stream.addStreamOutput(self, type: .screen, sampleHandlerQueue: self.queue)
            } catch {
                DispatchQueue.main.async {
                    respond(self.connection, status: 500, body: ["error": "stream: \(error.localizedDescription)"], origin: origin)
                    WindowStream.active[ObjectIdentifier(self)] = nil
                }
                return
            }
            self.stream = stream
            stream.startCapture { error in
                if let error {
                    DispatchQueue.main.async {
                        respond(self.connection, status: 500, body: ["error": "capture: \(error.localizedDescription)"], origin: origin)
                        WindowStream.active[ObjectIdentifier(self)] = nil
                    }
                    return
                }
                let head = "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\n"
                    + "Cache-Control: no-store\r\nConnection: close\r\n\r\n"
                self.connection.send(content: Data(head.utf8), completion: .contentProcessed { error in
                    if error != nil { self.stop() }
                })
                // the reader closing its side ends the stream
                self.connection.receive(minimumIncompleteLength: 1, maximumLength: 1024) { _, _, _, _ in self.stop() }
                let timer = DispatchSource.makeTimerSource(queue: self.queue)
                // also when the window does not change (no new frames): the reader keeps getting the last one
                timer.schedule(deadline: .now(), repeating: .milliseconds(1000 / max(1, min(fps, 30))))
                timer.setEventHandler { self.tick() }
                self.timer = timer
                timer.resume()
            }
        }
    }

    func tick() {
        guard !stopped, !sending, let jpeg = latest else { return }
        sending = true
        let part = "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: \(jpeg.count)\r\n\r\n"
        connection.send(content: Data(part.utf8) + jpeg + Data("\r\n".utf8), completion: .contentProcessed { error in
            self.queue.async {
                self.sending = false
                if error != nil { self.stop() }
            }
        })
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen, sampleBuffer.isValid,
              let attachments = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, createIfNecessary: false) as? [[SCStreamFrameInfo: Any]],
              let raw = attachments.first?[.status] as? Int, SCFrameStatus(rawValue: raw) == .complete,
              let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        // on the CPU: in a virtual machine the GPU cannot take these surfaces (that is why this stream exists)
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return }
        let width = CVPixelBufferGetWidth(buffer), height = CVPixelBufferGetHeight(buffer)
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        guard let provider = CGDataProvider(data: Data(bytes: base, count: rowBytes * height) as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: rowBytes,
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else { return }
        let out = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(out, "public.jpeg" as CFString, 1, nil) else { return }
        CGImageDestinationAddImage(dest, image, [kCGImageDestinationLossyCompressionQuality: 0.85] as CFDictionary)
        if CGImageDestinationFinalize(dest) { latest = out as Data }
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) { stop() }

    func stop() {
        queue.async {
            guard !self.stopped else { return }
            self.stopped = true
            self.timer?.cancel()
            self.stream?.stopCapture { _ in }
            self.connection.cancel()
            DispatchQueue.main.async { WindowStream.active[ObjectIdentifier(self)] = nil }
        }
    }
}

func serve(_ connection: NWConnection) {
    connection.start(queue: .main)
    connection.receive(minimumIncompleteLength: 1, maximumLength: 65536) { data, _, _, _ in
        guard let data, let request = String(data: data, encoding: .utf8) else { connection.cancel(); return }
        let lines = request.components(separatedBy: "\r\n")
        let parts = (lines.first ?? "").split(separator: " ").map(String.init)
        guard parts.count >= 2 else { connection.cancel(); return }
        var headers: [String: String] = [:]
        for line in lines.dropFirst() {
            if line.isEmpty { break }
            if let colon = line.firstIndex(of: ":") {
                headers[line[..<colon].lowercased()] = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
            }
        }
        let origin = headers["origin"]
        let url = URLComponents(string: "http://127.0.0.1" + parts[1])
        let path = url?.path ?? parts[1]
        var query: [String: String] = [:]
        // form encoding sends a space as "+" (curl --data-urlencode, Python's urlencode)
        for item in url?.percentEncodedQueryItems ?? [] {
            let decode = { (v: String) in v.replacingOccurrences(of: "+", with: " ").removingPercentEncoding ?? v }
            query[decode(item.name)] = decode(item.value ?? "")
        }
        if parts[0] == "OPTIONS" { respond(connection, status: 200, body: [:], origin: origin); return }
        // A page in an ordinary browser tab must not drive Zoom: other origins are refused outright.
        if let origin, !allowedOrigins.contains(origin) { respond(connection, status: 403, body: ["error": "origin"], origin: nil); return }
        let given = headers["x-anima-meeting-token"] ?? (path == "/window.mjpeg" ? query["token"] : nil)
        guard given == token else {
            respond(connection, status: 401, body: ["error": "token"], origin: origin); return
        }
        if parts[0] == "GET" && path == "/screen" {
            // ScreenCaptureKit answers on its own queue; reply from there
            captureMeetingWindow { status, body in
                DispatchQueue.main.async { respond(connection, status: status, body: body, origin: origin) }
            }
            return
        }
        if parts[0] == "GET" && path == "/window.mjpeg" {
            guard CGPreflightScreenCaptureAccess() else {
                respond(connection, status: 503, body: ["error": "Screen Recording is not granted to AnimaMeetingControl"], origin: origin)
                return
            }
            guard let id = UInt32(query["window"] ?? "") else {
                respond(connection, status: 400, body: ["error": "window=<id>"], origin: origin); return
            }
            WindowStream(connection: connection).start(windowID: id, fps: Int(query["fps"] ?? "") ?? 15, origin: origin)
            return
        }
        let (status, body) = handle(method: parts[0], path: path, query: query)
        respond(connection, status: status, body: body, origin: origin)
    }
}

let parameters = NWParameters.tcp
parameters.requiredLocalEndpoint = NWEndpoint.hostPort(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: listenPort)!)
parameters.allowLocalEndpointReuse = true
let listener = try! NWListener(using: parameters)
listener.newConnectionHandler = serve
listener.stateUpdateHandler = { state in
    if case .failed(let error) = state { FileHandle.standardError.write(Data("listener failed: \(error)\n".utf8)); exit(1) }
}
listener.start(queue: .main)
// Connect to the window server as a background app: screen capture (and its permission check) asserts without it.
NSApplication.shared.setActivationPolicy(.accessory)
// Ask once for the Accessibility permission (macOS shows its prompt on the screen).
FileHandle.standardError.write(Data("AnimaMeetingControl on 127.0.0.1:\(listenPort), accessibility=\(axTrusted(prompt: true))\n".utf8))
dispatchMain()
