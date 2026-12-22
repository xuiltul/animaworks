"""Loopback integration. No production users, microphones or remote models."""

import asyncio
import base64
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import httpx
import uvicorn
from fastapi import FastAPI
from websockets.sync.client import connect

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base.parent))


def synthesize(text):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "audio.wav"
        subprocess.run(["say", "-v", "Kyoko", "-o", str(path), "--data-format=LEI16@16000", text], check=True)
        with wave.open(str(path), "rb") as w:
            assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, 16000, 2)
            return w.readframes(w.getnframes())


class Audio:
    def __init__(self, transport, **kwargs):
        self.transport = transport
        self.buffer = bytearray()
        self._tts_config = SimpleNamespace(provider="test", voice_id="sample", speed=1.0)

    async def greet_and_speak(self):
        pass

    async def handle_audio_chunk(self, data):
        self.buffer.extend(data)
        await self.transport.send_audio(data)

    async def handle_speech_end(self):
        from core.voice.stt import VoiceSTT

        data = await asyncio.to_thread(VoiceSTT(language="ja").transcribe_buffer, bytes(self.buffer))
        await self.transport.send_event({"type": "transcript", "text": data["raw_text"]})
        await self.transport.send_audio(await asyncio.to_thread(synthesize, "音声の確認ができました。"))

    async def handle_interrupt(self):
        await self.transport.send_event({"type": "interrupted"})

    async def close(self):
        pass


def check(root, state, port):
    obj = root / "animas/example"
    api = "/api/animas/example"
    with httpx.Client(
        transport=httpx.HTTPTransport(uds=str(state / "api.sock")), base_url="http://localhost"
    ) as private:
        url = private.post("/api/web/ticket").json()["url"]
        origin, ticket = url.split("/_login#")
        with httpx.Client(base_url=origin, headers={"Origin": origin}, trust_env=False) as c:
            assert c.get(api + "/permissions").status_code == 401
            assert c.post("/_login", headers={"X-AW-Ticket": ticket}).status_code == 204
            assert c.get("/api/voice/meeting-profile/example").json()["anima"] == "example"

            def allowed(kind, value, **fields):
                r = private.post("/api/policy/example", json=dict(kind=kind, value=value, **fields))
                return r.raise_for_status().json()["allowed"]

            perm = {"commands": {"allow_all": True}, "external_tools": {"allow_all": True, "deny": ["github"]}}
            assert (
                c.put(api + "/permissions", json=perm, headers={"Origin": "https://example.invalid"}).status_code == 403
            )
            assert c.put(api + "/permissions", json=perm).raise_for_status().json()["status"] == "ok"
            assert c.get(api + "/permissions").json()["external_tools"]["deny"] == ["github"]
            assert not allowed("external", "github", action="issues")
            assert allowed("read", str(obj / "IDENTITY.md"))
            assert allowed("write", str(obj / "notes.md"))
            assert allowed("command", "printf test")
            perm["external_tools"]["deny"] = []
            c.put(api + "/permissions", json=perm).raise_for_status()
            assert allowed("external", "github", action="issues")
            assert c.post("/api/internal/reload").status_code >= 400
            for field, filename in [("identity", "IDENTITY.md"), ("injection", "AGENTS.md")]:
                c.put(api + "/" + field, json={"content": "test update"}).raise_for_status()
                assert (obj / filename).read_text().strip() == "test update"
            c.put(api + "/aliases", json={"aliases": ["foo"]}).raise_for_status()
            assert c.get(api + "/aliases").json()["aliases"] == ["foo"]
            for field, key in [("model", "model"), ("background-model", "background_model")]:
                assert c.put(api + "/" + field, json={"model": 1}).status_code == 400
                c.put(api + "/" + field, json={"model": "codex/gpt-6.3-astra"}).raise_for_status()
                assert json.loads((obj / "status.json").read_text())[key] == "codex/gpt-6.3-astra"
            print("admin permission changes, identity, injection, aliases, model, worker policy, isolation OK")
            raw = b"A" * 2200000
            file = {"name": "report.txt", "media_type": "text/plain", "data": base64.b64encode(raw).decode()}
            image = {
                "media_type": "image/png",
                "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZEAAAAASUVORK5CYII=",
            }
            post = api + "/chat/stream"
            result = c.post(post, json={"message": "test", "files": [file], "images": [image]}).raise_for_status()
            assert "bootstrap" in result.text
            saved = list((obj / "attachments").glob("*"))
            assert len(saved) == 2
            for f in saved:
                assert c.get(api + "/attachments/" + f.name).raise_for_status().content == f.read_bytes()
            assert next(f for f in saved if f.suffix == ".txt").read_bytes() == raw
            assert c.post(post, json={"message": "test", "files": [dict(file, data="???")]}).status_code == 400
            assert c.post(post, json={"message": "test", "files": [dict(file, data="YQ==")] * 11}).status_code == 413
            print("text + image upload, SSE, download, limits OK")
            with connect(
                origin.replace("http:", "ws:") + "/ws/voice/example",
                origin=origin,
                proxy=None,
                additional_headers={"Cookie": "aw_v2=" + c.cookies["aw_v2"]},
            ) as ws:
                for state_name in ["loading", "ready"]:
                    assert json.loads(ws.recv(5))["state"] == state_name
                pcm = b"\x00\x01" * 1600
                if os.environ.get("TEST_LOCAL_AUDIO"):
                    pcm = synthesize("こんにちは。今日は音声のテストをしています。")
                ws.send(pcm)
                assert ws.recv(5) == pcm
                if os.environ.get("TEST_LOCAL_AUDIO"):
                    ws.send('{"type":"speech_end"}')
                    text = json.loads(ws.recv(50))["text"]
                    assert "テスト" in text, text
                    assert len(ws.recv(5)) > 16000
                    print("offline Japanese speech roundtrip OK", text)
                ws.send('{"type":"interrupt"}')
                assert json.loads(ws.recv(5))["type"] == "interrupted"
            print("voice binary and control frames OK")
            assert c.post("/api/auth/logout").is_success
            assert c.get(api + "/permissions").status_code == 401


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp).resolve() / "data"
    state = root.parent / "state"
    obj = root / "animas/example"
    obj.mkdir(parents=True)
    (obj / "IDENTITY.md").write_text("test")
    (obj / "status.json").write_text('{"model":"test","enabled":true}')
    (root / "server.pid").write_text(str(os.getpid()))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["ANIMAWORKS_DATA_DIR"] = str(root)
    os.environ["ANIMAWORKS_PROCESS_ROLE"] = "root"
    os.environ.pop("AW_V2_REPORT", None)
    from server.routes import animas, assets, chat, voice

    app = FastAPI()
    app.state.animas_dir = root / "animas"
    app.state.supervisor = SimpleNamespace(processes={"example": True}, is_bootstrapping=lambda name: True)
    voice.load_auth = lambda: SimpleNamespace(auth_mode="local_trust")
    voice._get_stt = lambda cfg: None
    voice.build_voice_session = Audio
    app.include_router(voice.create_voice_router())
    for router in [animas.create_animas_router(), assets.create_assets_router(), chat.create_chat_router()]:
        app.include_router(router, prefix="/api")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        proc = subprocess.Popen(
            [base / "target/debug/animaworks-v2", root, state, "0"],
            env=dict(os.environ, AW_V2_COMPAT="1", AW_V2_TEST_PORT=str(port), AW_V2_AUTO=""),
        )
        try:
            for _ in range(100):
                if server.started and (state / "api.sock").exists():
                    break
                time.sleep(0.05)
            check(root, state, port)
        finally:
            proc.terminate()
            proc.wait()
            server.should_exit = True
            thread.join(5)
