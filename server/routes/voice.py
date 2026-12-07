# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Voice chat WebSocket endpoint; per-Anima status.json settings use shared helpers."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect

from core.auth.manager import load_auth, run_auth_call, validate_session
from core.config import load_config
from core.config.models import VoiceConfig
from core.voice.meeting import MeetingProfile, MeetingSettings, VoiceMeeting, keyterms_for, load_meeting_profile
from core.voice.session import VoiceSession  # noqa: F401 -- compatibility seam used by route tests
from core.voice.session_factory import build_voice_session
from core.voice.stt import VoiceSTT
from core.voice.stt_elevenlabs import ElevenLabsSTT
from core.voice.transport import VoiceTransport
from core.voice.tts_base import TTSConfig
from core.voice.tts_factory import create_tts_provider
from core.voice.voice_config import load_per_anima_voice as _load_per_anima_voice
from core.voice.voice_config import load_per_anima_voice_front as _load_per_anima_voice_front

try:
    from server.localhost import _is_safe_localhost_request
except ImportError:

    def _is_safe_localhost_request(_ws: object) -> bool:  # type: ignore[misc]
        return False


logger = logging.getLogger(__name__)


class FastAPIWebSocketVoiceTransport:
    """Adapt a FastAPI WebSocket to the voice transport protocol."""

    def __init__(self, websocket: WebSocket) -> None:
        self._websocket = websocket

    async def send_event(self, event: dict[str, Any]) -> None:
        await self._websocket.send_json(event)

    async def send_audio(self, data: bytes) -> None:
        await self._websocket.send_bytes(data)


# ── Active session tracking ─────────────────────────────────────

_active_sessions: dict[str, WebSocket] = {}

# ── STT singleton ───────────────────────────────────────────────

_stt_instance: VoiceSTT | None = None
_stt_instance_config: tuple[str, str, str, str | None] | None = None
_stt_lock = threading.Lock()


def _get_stt(voice_config: VoiceConfig) -> VoiceSTT:
    """Return the thread-safe STT singleton for the current voice settings."""
    global _stt_instance, _stt_instance_config
    config = (
        voice_config.stt_model,
        voice_config.stt_device,
        voice_config.stt_compute_type,
        voice_config.stt_language,
    )
    with _stt_lock:
        if _stt_instance is None or _stt_instance_config != config:
            _stt_instance = VoiceSTT(
                model_name=voice_config.stt_model,
                device=voice_config.stt_device,
                compute_type=voice_config.stt_compute_type,
                language=voice_config.stt_language,
            )
            _stt_instance_config = config
        return _stt_instance


# ── Helpers ──────────────────────────────────────────────────────


def _speech_end_done(task: asyncio.Task[None]) -> None:
    """Log unhandled exceptions from fire-and-forget speech_end tasks."""
    if task.cancelled():
        return
    exc = task.exception()
    if exc:
        logger.exception("handle_speech_end failed: %s", exc, exc_info=exc)


def _meeting_state_dir() -> Path:
    """Where attended meetings keep their log while they run (removed when they end)."""
    from core.paths import get_data_dir

    return get_data_dir() / "run" / "voice-meetings"


# ── Router ──────────────────────────────────────────────────────


def _meeting_tts_loader(provider: str, voice_id: str) -> Any:
    """TTS settings for a meeting bridge that names its own engine and voice.

    The bridge may run where the Anima's usual (local) TTS engine is not
    available; speed and pitch still come from the Anima's settings.
    """

    def _load(animas_dir: Path, name: str, voice_config: VoiceConfig) -> TTSConfig:
        base = _load_per_anima_voice(animas_dir, name, voice_config)
        return TTSConfig(provider=provider.strip(), voice_id=voice_id.strip(), speed=base.speed, pitch=base.pitch)

    return _load


def create_voice_router() -> APIRouter:
    """Create the voice WebSocket router."""
    router = APIRouter()

    @router.get("/api/voice/meeting-profile/{name}")
    async def meeting_profile(request: Request, name: str) -> dict[str, Any]:
        """What the meeting page needs from the Anima's ``meeting.json``: name, wake words, picture.

        Under ``/api/`` so the HTTP auth guard applies, like every other API route.
        """
        if "/" in name or ".." in name or not name or name.startswith("."):
            raise HTTPException(status_code=400, detail="Invalid anima name")
        animas_dir: Path = request.app.state.animas_dir
        if not (animas_dir / name).is_dir():
            raise HTTPException(status_code=404, detail="Unknown anima")
        profile = load_meeting_profile(animas_dir, name)
        settings = MeetingSettings.from_query(name, {}, profile)
        return {
            "anima": name,
            "display_name": settings.display_name,
            "wake_words": list(settings.wake_words),
            "wake_exclude": list(settings.wake_exclude),
            "look": profile.look,
        }

    @router.websocket("/ws/voice/{name}")
    async def voice_websocket(ws: WebSocket, name: str) -> None:
        """Voice conversation WebSocket for a specific Anima."""
        await ws.accept()

        # Guard: reject path-traversal attempts
        if "/" in name or ".." in name or not name or name.startswith("."):
            await ws.close(code=4000, reason="Invalid anima name")
            return

        # Auth check (same pattern as websocket_route.py)
        try:
            auth_config = await run_auth_call(load_auth)
            if auth_config.auth_mode != "local_trust":
                if not (auth_config.trust_localhost and _is_safe_localhost_request(ws)):
                    token = ws.cookies.get("session_token")
                    session = await run_auth_call(validate_session, token) if token else None
                    if not session:
                        await ws.close(code=4001, reason="Unauthorized")
                        return
        except TimeoutError:
            await ws.close(code=1013, reason="Try again later")
            return

        supervisor = ws.app.state.supervisor
        animas_dir: Path = ws.app.state.animas_dir

        # 1 Anima = 1 active voice session: close existing if any
        if name in _active_sessions:
            old_ws = _active_sessions.pop(name, None)
            if old_ws and old_ws != ws:
                try:
                    await old_ws.close(code=4000, reason="Replaced by new session")
                except Exception:
                    logger.debug("Best-effort operation failed", exc_info=True)
        _active_sessions[name] = ws

        session = None
        meeting: VoiceMeeting | None = None
        running_tasks: list[asyncio.Task] = []
        try:
            config = load_config()
            voice_config = config.voice

            # Meeting mode (?mode=meeting): the Anima attends a video meeting
            # through a bridge page. ElevenLabs transcribes each utterance;
            # replies only on its wake word; the log goes to its inbox.
            meeting_resumed = False
            meeting_profile = MeetingProfile()
            if ws.query_params.get("mode") == "meeting":
                # the Anima's own meeting.json; the bridge's parameters override it
                meeting_profile = load_meeting_profile(animas_dir, name)
                meeting_settings = MeetingSettings.from_query(name, ws.query_params, meeting_profile)
                # kept on disk too: a server restart in the middle of a meeting continues it
                meeting, meeting_resumed = VoiceMeeting.attach(meeting_settings, state_dir=_meeting_state_dir())

            # Send loading status while STT loads
            await ws.send_json({"type": "status", "state": "loading"})

            if meeting is not None:
                extra_terms = [term.strip() for term in (ws.query_params.get("keyterms") or "").split(",")]
                stt = ElevenLabsSTT(keyterms=keyterms_for(meeting.settings, [*meeting_profile.keyterms, *extra_terms]))
                # who said what: speakers told apart by ElevenLabs diarization
                meeting.use_speakers(stt.diarize_async)
            else:
                stt = _get_stt(voice_config)
            logger.debug("Resolving per-Anima front voice settings from %s", animas_dir / name / "status.json")
            transport: VoiceTransport = FastAPIWebSocketVoiceTransport(ws)
            tts_config_loader = _load_per_anima_voice
            if meeting is not None:
                # meeting voice: the bridge's tts/voice, else the Anima's meeting.json, else its usual voice
                tts_provider = ws.query_params.get("tts") or meeting_profile.tts_provider
                tts_voice = ws.query_params.get("voice") or (
                    meeting_profile.tts_voice_id if not ws.query_params.get("tts") else ""
                )
                if tts_provider:
                    tts_config_loader = _meeting_tts_loader(tts_provider, tts_voice)
            session = build_voice_session(
                anima_name=name,
                transport=transport,
                stt=stt,
                supervisor=supervisor,
                animas_dir=animas_dir,
                voice_config=voice_config,
                channel="web",
                human_notification_config=config.human_notification,
                tts_factory=create_tts_provider,
                tts_config_loader=tts_config_loader,
                front_settings_loader=_load_per_anima_voice_front,
                proactive_enabled=False if meeting is not None else None,
                meeting=meeting,
            )
            if meeting is not None and ws.query_params.get("screen") == "1":
                # the bridge page can send a picture of the meeting client when the Anima is called
                session.enable_meeting_screen(board=ws.query_params.get("board") == "1")
            tts_config = session._tts_config
            logger.info(
                "Voice session created: anima=%s provider=%s voice_id=%s speed=%.1f",
                name,
                tts_config.provider,
                tts_config.voice_id,
                tts_config.speed,
            )

            await ws.send_json({"type": "status", "state": "ready"})

            # Greet on connect: instant feedback + warms the chat runner path.
            # In a meeting, announce the AI attendee with a fixed sentence.
            if meeting is not None:
                meeting.start()
                logger.info(
                    "Voice meeting bridge %s: anima=%s meeting=%s (%s)",
                    "resumed" if meeting_resumed else "opened",
                    name,
                    meeting.settings.meeting_id,
                    meeting.meeting_uuid,
                )
                # A reconnect continues the same meeting: no second greeting (nor any, when meeting.json says "").
                greeting = "" if meeting_resumed else meeting.greeting()
                greet_task = asyncio.create_task(session.speak_text(greeting)) if greeting else None
            else:
                greet_task = asyncio.create_task(session.greet_and_speak())
            if greet_task is not None:
                greet_task.add_done_callback(_speech_end_done)
                running_tasks.append(greet_task)
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg["type"] == "websocket.receive":
                    if "bytes" in msg and msg["bytes"]:
                        await session.handle_audio_chunk(msg["bytes"])
                    elif "text" in msg and msg["text"]:
                        try:
                            data = json.loads(msg["text"])
                            msg_type = data.get("type")
                            if msg_type == "speech_end":
                                task = asyncio.create_task(session.handle_speech_end())
                                task.add_done_callback(_speech_end_done)
                                running_tasks.append(task)
                            elif msg_type == "interrupt":
                                await session.handle_interrupt()
                            elif msg_type == "barge_probe":
                                await session.handle_barge_probe()
                            elif msg_type == "discard_audio":
                                await session.handle_discard_audio()
                            elif msg_type in (
                                "meeting_screen",
                                "meeting_chat_result",
                                "meeting_board_result",
                                "meeting_leave_result",
                            ):
                                await session.handle_page_answer(data)
                            elif msg_type == "meeting_left":
                                await session.handle_meeting_left()
                            elif msg_type == "meeting_participants":
                                await session.handle_meeting_participants(data)
                        except json.JSONDecodeError:
                            logger.warning("Invalid JSON in voice WebSocket: %s", msg["text"][:100])

        except WebSocketDisconnect:
            logger.info("Voice WebSocket disconnected: anima=%s", name)
        except Exception as e:
            logger.exception("Voice WebSocket error anima=%s: %s", name, e)
            try:
                await ws.send_json({"type": "error", "message": str(e)})
            except Exception:
                logger.debug("Best-effort operation failed", exc_info=True)
        finally:
            for t in running_tasks:
                if not t.done():
                    t.cancel()
            # Cancel the proactive idle watcher / TTS worker so a closed popup
            # stops polling the front LLM every couple of seconds (C1).
            if session is not None:
                try:
                    await session.close()
                except Exception:
                    logger.debug("Best-effort operation failed", exc_info=True)
            elif meeting is not None:
                # Attached but the session never started: hand the meeting back.
                await meeting.release()
            if _active_sessions.get(name) == ws:
                _active_sessions.pop(name, None)

    return router
