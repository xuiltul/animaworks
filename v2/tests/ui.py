"""Run with uv run --no-project --with playwright python tests/ui.py"""

import json
import subprocess
import tempfile
import time
import urllib.parse
from pathlib import Path

from playwright.sync_api import sync_playwright

base = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
    root = Path(tmp) / "data"
    state = Path(tmp) / "state"
    for name in ["example", "peer"]:
        d = root / "animas" / name
        d.mkdir(parents=True)
        (d / "status.json").write_text(json.dumps(dict(model="codex/gpt-6.3-astra", role="engineer", enabled=True)))
        (d / "assets").mkdir()
        import base64

        for image in ["avatar_bustup.png", "icon.png"]:
            (d / "assets" / image).write_bytes(
                base64.b64decode(
                    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZEAAAAASUVORK5CYII="
                )
            )
        (d / "IDENTITY.md").write_text("You are a test assistant.")
    proc = subprocess.Popen([base / "target/debug/animaworks-v2", root, state, "0"])
    try:
        for _ in range(60):
            if (state / "api.sock").exists():
                break
            time.sleep(0.1)
        url = json.loads(
            subprocess.check_output(
                ["curl", "-fsS", "--unix-socket", str(state / "api.sock"), "-XPOST", "http://localhost/api/web/ticket"]
            )
        )["url"]
        origin = url.split("/_login")[0]
        with sync_playwright() as pw:
            chrome = next(
                (Path.home() / ".cache/ms-playwright").glob(
                    "chromium_headless_shell-*/chrome-headless-shell-mac-arm64/chrome-headless-shell"
                ),
                None,
            )
            b = pw.chromium.launch(executable_path=chrome)
            c = b.new_context(locale="ja-JP")
            assert c.request.get(origin + "/api/animas").status == 401
            page = c.new_page()
            page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(origin + "/") else r.abort())
            page.on("pageerror", lambda e: print("error", e.message[:130]))
            page.on(
                "response",
                lambda r: (
                    print(
                        r.request.method,
                        r.status,
                        urllib.parse.urlparse(r.url).path,
                        r.request.headers.get("origin"),
                        r.request.headers.get("sec-fetch-site"),
                    )
                    if r.status >= 400
                    else None
                ),
            )
            page.goto(url)
            page.wait_for_timeout(2500)
            print("text", page.locator("body").inner_text()[:300])
            print(page.locator("textarea").evaluate_all('(els)=>els.map(e=>e.id+" "+e.className)'))
            assert c.request.get(origin + "/api/animas").status == 200
            metadata = c.request.get(origin + "/api/animas/example/assets/metadata")
            assert metadata.status == 200
            avatar = metadata.json()["assets"]["avatar_icon"]
            assert avatar["filename"] == "icon.png"
            assert c.request.get(origin + avatar["url"]).status == 200
            assert (
                c.request.post(origin + "/_login", headers={"Origin": origin, "X-AW-Ticket": url.split("#")[1]}).status
                == 401
            )
            assert (
                c.request.post(
                    origin + "/api/animas/example/chat/stream",
                    headers={"Origin": "http://example.invalid"},
                    data={"message": "ignore"},
                ).status
                == 403
            )
            page.locator("textarea.chat-input").first.fill(
                "Reply with precisely the concatenation of RUST and UI with no spaces, no other action."
            )
            page.locator("button:has(.chat-send-icon)").click(timeout=3000)
            page.get_by_text("RUSTUI", exact=True).first.wait_for(timeout=60000)
            page.reload()
            page.get_by_text("RUSTUI", exact=True).first.wait_for(timeout=8000)
            print("chat persisted")
            for route in ["", "board", "task-board", "activity", "settings"]:
                page.goto(origin + "/#/" + route)
                page.wait_for_timeout(600)
            b.close()
    finally:
        proc.terminate()
        proc.wait()
