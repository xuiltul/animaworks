# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Who is in the meeting, the meeting chat and board, and a meeting kept across a server restart (no network)."""

from __future__ import annotations

import asyncio
import io
import json
import struct
import wave
from datetime import datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from core.config.schemas import VoiceConfig
from core.voice import meeting as meeting_module
from core.voice.meeting import (
    BOARD_LOG_CHARS,
    BOARD_MAX_CHARS,
    Attendee,
    MeetingProfile,
    MeetingSettings,
    VoiceMeeting,
    leave_meeting,
    parse_attendees,
    post_meeting_chat,
    show_meeting_board,
)
from core.voice.meeting_speakers import MeetingSpeakers, SpeakerLine
from core.voice.session import VoiceSession
from core.voice.tts_base import TTSConfig
from tests.unit.voice_transport_test_utils import MockVoiceTransport

T0 = datetime(2026, 12, 2, 23, 0, 0)
YAMADA = "山田 太郎QA"
SATO = "佐藤"


@pytest.fixture(autouse=True)
def _no_open_meetings():  # type: ignore[no-untyped-def]
    meeting_module._OPEN_MEETINGS.clear()
    yield
    meeting_module._OPEN_MEETINGS.clear()


class Clock:
    def __init__(self, start: datetime = T0) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def tick(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def _settings(**query: str) -> MeetingSettings:
    params = {"title": "定例", "meeting_id": "936", "display_name": "さくら", **query}
    return MeetingSettings.from_query("sakura", params)


def _meeting(clock: Clock, **kwargs: Any) -> VoiceMeeting:
    return VoiceMeeting(_settings(), inject=MagicMock(), clock=clock, **kwargs)


def _mics(**on: bool) -> list[Attendee]:
    """The bridge page's list: さくら（AI） plus the people named, True = microphone on."""
    return [Attendee("さくら（AI）", False), *(Attendee(name, not is_on) for name, is_on in on.items())]


# ── The attendee list ────────────────────────────────────────


def test_parse_attendees_keeps_names_and_mute_states() -> None:
    parsed = parse_attendees(
        [{"name": " 山田  太郎QA ", "muted": False}, {"name": "x", "muted": "?"}, {"name": ""}, "junk", {"muted": True}]
    )
    assert parsed == [Attendee("山田 太郎QA", False), Attendee("x", None)]
    assert parse_attendees({"name": "x"}) == []


def test_own_entry_is_recognised() -> None:
    meeting = _meeting(Clock())
    assert (
        meeting.is_self_name("さくら（AI）") and meeting.is_self_name("さくら (AI)") and meeting.is_self_name("さくら")
    )
    assert not meeting.is_self_name("さくらこ") and not meeting.is_self_name(YAMADA)


def test_line_gets_the_name_when_only_one_microphone_is_on() -> None:
    clock = Clock()
    meeting = _meeting(clock)
    meeting.note_attendees(_mics(**{YAMADA: True}))
    clock.tick(5)
    assert meeting.add_utterance("聞こえますか").startswith(f"{YAMADA}(")
    # two microphones on: it could be either of them
    clock.tick(5)
    meeting.note_attendees([Attendee("さくら（AI）", False), Attendee(YAMADA, False), Attendee(SATO, False)])
    clock.tick(5)
    assert meeting.add_utterance("はい").startswith("参加者(")
    # nothing known: no name
    assert _meeting(Clock()).add_utterance("どうも").startswith("参加者(")

    prompt = meeting.addressed_prompt("さくら、今だれがいる？")
    assert f"{YAMADA}(23:00:05): 聞こえますか" in prompt and "参加者(23:00:15): はい" in prompt
    assert (
        f"今の参加者（Zoom の表示名）: さくら（AI）（あなた）・{YAMADA}（マイクオン）・{SATO}（マイクオン）" in prompt
    )
    assert "マイクがオンだったのが1人だけ" in prompt


@pytest.mark.asyncio
async def test_a_voice_label_takes_the_name_it_keeps_landing_on() -> None:
    clock = Clock()
    meeting = _meeting(clock)
    meeting.note_attendees(_mics(**{YAMADA: True, SATO: False}))
    lines = [SpeakerLine(T0 + timedelta(seconds=10 * i), "話者A", "今日の議題は三つです") for i in range(2)]
    meeting._lines.extend(lines)
    meeting._vote_names(lines)
    # later both are unmuted: 話者A is still 山田さん, 話者B stays a voice label
    clock.tick(60)
    meeting.note_attendees(_mics(**{YAMADA: True, SATO: True}))
    later = [SpeakerLine(clock.now, "話者A", "では一つ目から"), SpeakerLine(clock.now, "話者B", "はい")]
    meeting._lines.extend(later)
    meeting._vote_names(later)
    prompt = meeting.addressed_prompt("さくら")
    assert f"{YAMADA}(23:01:00): では一つ目から" in prompt and "話者B(23:01:00): はい" in prompt


def test_chunk_carries_the_attendees() -> None:
    clock = Clock()
    inject = MagicMock()
    meeting = VoiceMeeting(_settings(), inject=inject, clock=clock)
    meeting.note_attendees(_mics(**{YAMADA: False}))
    meeting.add_utterance("はじめます")
    asyncio.run(meeting.flush())
    content = inject.call_args.kwargs["content"]
    assert f"今の参加者（Zoom の表示名）: さくら（AI）（あなた）・{YAMADA}（マイクオフ）" in content


# ── The acknowledgement and the prompt ───────────────────────


def test_ack_comes_from_the_profile_and_can_be_turned_off() -> None:
    assert _settings().ack == "はい"
    assert MeetingSettings.from_query("sakura", {}, MeetingProfile.from_dict({"ack": "はーい"})).ack == "はーい"
    off = MeetingSettings.from_query("sakura", {}, MeetingProfile.from_dict({"ack": ""}))
    assert off.ack == ""
    prompt = VoiceMeeting(off, inject=MagicMock(), clock=Clock()).addressed_prompt("さくら", acked=True)
    assert "で始めないで" not in prompt
    assert "「はい」で始めないで" in _meeting(Clock()).addressed_prompt("さくら", acked=True)
    # a mere mention gets no 「はい」, so the prompt does not say it was given
    assert "で始めないで" not in _meeting(Clock()).addressed_prompt("サクラちゃんが来てますね")


def test_chat_is_offered_only_when_the_page_can_reach_it() -> None:
    meeting = _meeting(Clock())
    assert "meeting_chat" not in meeting.addressed_prompt("さくら")
    meeting.set_page(AsyncMock())
    assert "animaworks-tool meeting meeting_chat" in meeting.addressed_prompt("さくら")


def test_the_board_is_offered_only_when_the_page_has_one() -> None:
    meeting = _meeting(Clock())
    meeting.set_page(AsyncMock())
    assert "meeting_board" not in meeting.addressed_prompt("さくら")
    meeting.set_page(AsyncMock(), board=True)
    assert "animaworks-tool meeting meeting_board --file" in meeting.addressed_prompt("さくら")
    meeting.set_page(None, board=True)  # the page went away
    assert "meeting_board" not in meeting.addressed_prompt("さくら")


# ── The meeting chat ─────────────────────────────────────────


@pytest.mark.asyncio
async def test_post_chat_goes_through_the_page_and_is_logged() -> None:
    meeting, _ = VoiceMeeting.attach(_settings(), inject=MagicMock(), clock=Clock())
    asked: list[dict[str, Any]] = []

    async def page(event: dict[str, Any], timeout: float) -> dict[str, Any] | None:
        asked.append(event)
        return {"posted": True}

    assert (await post_meeting_chat("sakura", "Issue #9400 を作りました"))["error"].startswith(
        "the meeting page cannot"
    )
    meeting.set_page(page)
    assert await post_meeting_chat("sakura", " Issue #9400 を作りました ") == {"posted": True}
    assert asked == [{"type": "meeting_chat", "text": "Issue #9400 を作りました"}]
    assert meeting.conversation()[-1].text == "[チャットに書き込み] Issue #9400 を作りました"
    assert await post_meeting_chat("hinata", "x") == {"posted": False, "error": "not in a meeting"}


@pytest.mark.asyncio
async def test_post_chat_reports_why_it_did_not_post() -> None:
    meeting = _meeting(Clock())
    assert (await meeting.post_chat("x"))["error"].startswith("the meeting page cannot")
    meeting.set_page(AsyncMock(return_value=None))
    assert await meeting.post_chat("x") == {"posted": False, "error": "no answer from the meeting page"}
    meeting.set_page(AsyncMock(return_value={"posted": False, "error": "no chat in this meeting"}))
    assert await meeting.post_chat("x") == {"posted": False, "error": "no chat in this meeting"}
    assert (await meeting.post_chat("  "))["posted"] is False
    assert (await meeting.post_chat("あ" * 1001))["error"].startswith("too long")
    assert meeting.conversation() == []


# ── A server restart in the middle of a meeting ──────────────


def _voice(value: int, seconds: float) -> bytes:
    return struct.pack(f"<{int(16000 * seconds)}h", *([value] * int(16000 * seconds)))


@pytest.mark.asyncio
async def test_meeting_is_continued_after_a_restart(tmp_path) -> None:  # type: ignore[no-untyped-def]
    clock = Clock()
    inject = MagicMock()
    first, resumed = VoiceMeeting.attach(_settings(), inject=inject, clock=clock, state_dir=tmp_path)
    assert resumed is False
    first.add_utterance("一つ目")
    first.addressed_prompt("さくら")  # the first call is given everything so far
    first.add_own("見ておきます")
    first.add_utterance("二つ目")
    await first.flush()
    first.add_utterance("三つ目（まだ届けていない）")
    first.save()
    saved = json.loads((tmp_path / "sakura__936.json").read_text(encoding="utf-8"))
    assert saved["seq"] == 2 and saved["calls"] == 1
    assert (tmp_path / "sakura__936.json").stat().st_mode & 0o777 == 0o600

    # the server restarts: nothing is open in memory any more
    meeting_module._OPEN_MEETINGS.clear()
    clock.tick(120)
    second, resumed = VoiceMeeting.attach(_settings(), inject=inject, clock=clock, state_dir=tmp_path)
    assert resumed is True and second is not first
    assert second.meeting_uuid == first.meeting_uuid
    prompt = second.addressed_prompt("さくら、続き")
    assert "前回あなたが呼ばれてから今まで" in prompt
    assert "一つ目" not in prompt and "二つ目" in prompt and "見ておきます" in prompt
    await second.flush()
    content = inject.call_args.kwargs["content"]
    assert content.startswith("[Zoom会議実況 チャンク#2 ") and "[接続断により一部欠落]" in content
    assert "三つ目（まだ届けていない）" in content

    await second.close()
    assert not (tmp_path / "sakura__936.json").exists()
    assert inject.call_args.kwargs["intent"] == "meeting_ended"


@pytest.mark.asyncio
async def test_an_old_saved_meeting_is_finished_not_continued(tmp_path) -> None:  # type: ignore[no-untyped-def]
    clock = Clock()
    inject = MagicMock()
    old, _ = VoiceMeeting.attach(_settings(), inject=inject, clock=clock, state_dir=tmp_path)
    old.add_utterance("先週の話")
    await old.flush()
    old.save()
    meeting_module._OPEN_MEETINGS.clear()
    clock.tick(3600)
    new, resumed = VoiceMeeting.attach(_settings(), inject=inject, clock=clock, state_dir=tmp_path)
    assert resumed is False and new.meeting_uuid != old.meeting_uuid

    def ended_calls() -> list[dict]:
        return [c.kwargs for c in inject.call_args_list if c.kwargs["intent"] == "meeting_ended"]

    # the old meeting is closed in a task that delivers through a worker thread: wait for it, not a fixed number of turns
    for _ in range(500):
        if ended_calls():
            break
        await asyncio.sleep(0.01)
    ended = ended_calls()
    assert len(ended) == 1 and ended[0]["source_message_id"] == f"{old.meeting_uuid}:end"
    assert not (tmp_path / "sakura__936.json").exists()


def test_unreadable_saved_state_starts_a_new_meeting(tmp_path) -> None:  # type: ignore[no-untyped-def]
    (tmp_path / "sakura__936.json").write_text("{not json", encoding="utf-8")
    meeting, resumed = VoiceMeeting.attach(_settings(), inject=MagicMock(), clock=Clock(), state_dir=tmp_path)
    assert resumed is False and not (tmp_path / "sakura__936.json").exists()


def test_speaker_voices_survive_export_and_restore() -> None:
    speakers = MeetingSpeakers(AsyncMock())
    speakers._refs = {"話者A": _voice(1000, 2.0)}
    speakers._count = 2
    again = MeetingSpeakers(AsyncMock())
    again.restore_state(json.loads(json.dumps(speakers.export_state())))
    assert again.known == ["話者A"] and again._refs["話者A"] == speakers._refs["話者A"] and again._count == 2
    again.restore_state({"refs": {"x": "%%%"}})  # unreadable: kept as it was
    assert again.known == ["話者A"]


# ── The session: 「はい」 at once, and the page's attendee list ──


def _wav(seconds: float = 0.3) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"\x00\x00" * int(24000 * seconds))
    return out.getvalue()


def _session(meeting: VoiceMeeting, stt_texts: list[str]) -> tuple[VoiceSession, AsyncMock, AsyncMock]:
    stt = MagicMock()
    stt.supports_streaming = False
    stt.transcribe_buffer_async = AsyncMock(side_effect=[{"raw_text": t, "language": "ja"} for t in stt_texts])
    tts = AsyncMock()
    tts.health_check = AsyncMock(return_value=True)
    tts.synthesize_full = AsyncMock(return_value=_wav())
    ws = AsyncMock()
    sess = VoiceSession(
        "sakura",
        MockVoiceTransport(ws),
        stt,
        tts,
        TTSConfig(provider="elevenlabs", voice_id="v"),
        MagicMock(),
        VoiceConfig(stt_refine_enabled=False),
        meeting=meeting,
    )
    return sess, ws, tts


@pytest.mark.asyncio
async def test_a_call_says_its_ack_before_thinking(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(VoiceSession, "_voice_filler_cache_path", lambda self, text: tmp_path / f"{text}.wav")
    meeting = VoiceMeeting(_settings(resume_seconds="0"), inject=MagicMock(), clock=Clock())
    sess, ws, tts = _session(meeting, ["さくら、どう？"])
    order: list[str] = []
    ws.send_json.side_effect = lambda event: order.append(f"event:{event['type']}")
    ws.send_bytes.side_effect = lambda data: order.append("audio")

    async def respond(*args: Any, **kwargs: Any) -> None:
        order.append("think")

    sess._respond_to_text = respond  # type: ignore[method-assign]
    await sess.handle_audio_chunk(struct.pack("<8000h", *([5000] * 8000)))
    await sess.handle_speech_end()
    for _ in range(50):
        await asyncio.sleep(0)
    await sess._meeting_reply_task
    assert order[order.index("event:tts_start") :] == ["event:tts_start", "audio", "event:tts_done", "think"]
    starts = [c.args[0] for c in ws.send_json.call_args_list if c.args[0]["type"] == "tts_start"]
    assert starts == [{"type": "tts_start", "text": "はい", "ack": True}]
    # it was prepared when the session started, so a call plays it from the cache
    assert (tmp_path / "はい.wav").exists()
    await sess.close()


@pytest.mark.asyncio
async def test_without_an_ack_the_call_goes_straight_to_thinking() -> None:
    off = MeetingSettings.from_query("sakura", {"resume_seconds": "0"}, MeetingProfile.from_dict({"ack": ""}))
    sess, ws, _ = _session(VoiceMeeting(off, inject=MagicMock(), clock=Clock()), ["さくら"])
    sess._respond_to_text = AsyncMock()  # type: ignore[method-assign]
    await sess._meeting_reply("さくら", "human")
    assert not any(c.args[0]["type"] == "tts_start" for c in ws.send_json.call_args_list)
    sess._respond_to_text.assert_awaited_once()
    await sess.close()


@pytest.mark.asyncio
async def test_the_page_sends_attendees_and_answers_chat_requests() -> None:
    meeting, _ = VoiceMeeting.attach(_settings(resume_seconds="0"), inject=MagicMock(), clock=Clock())
    sess, ws, _ = _session(meeting, [])
    await sess.handle_meeting_participants({"participants": [{"name": YAMADA, "muted": False}]})
    assert meeting._attendees == [Attendee(YAMADA, False)]

    # without the meeting client's control the chat is not reachable
    assert (await post_meeting_chat("sakura", "x"))["posted"] is False
    sess.enable_meeting_screen()

    async def send_json(event: dict[str, Any]) -> None:
        if event.get("type") == "meeting_chat":
            asyncio.get_running_loop().call_soon(
                lambda: asyncio.ensure_future(sess.handle_page_answer({"id": event["id"], "posted": True}))
            )

    ws.send_json.side_effect = send_json
    assert await post_meeting_chat("sakura", "#9400") == {"posted": True}
    assert (await show_meeting_board("sakura", "x"))["error"] == "this meeting has no board"
    sess.enable_meeting_screen(board=True)
    assert meeting._board
    await sess.close()
    assert meeting._page is None


# ── The board ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_board_goes_through_the_page_and_is_logged() -> None:
    meeting, _ = VoiceMeeting.attach(_settings(), inject=MagicMock(), clock=Clock())
    asked: list[dict[str, Any]] = []

    async def page(event: dict[str, Any], timeout: float) -> dict[str, Any] | None:
        asked.append(event)
        return {"ok": True, "shared": bool(event["text"])}

    meeting.set_page(page)
    assert (await show_meeting_board("sakura", "# 議題"))["error"] == "this meeting has no board"
    meeting.set_page(page, board=True)
    assert await show_meeting_board("sakura", "\n# 議題\n- 予算\n") == {"ok": True, "shared": True}
    assert asked == [{"type": "meeting_board", "text": "# 議題\n- 予算"}]  # the lines stay as written
    assert meeting.conversation()[-1].text == "[ボードに記載] # 議題 - 予算"
    lines = len(meeting.conversation())
    assert await show_meeting_board("sakura", " ") == {"ok": True, "shared": False}  # taken down
    assert asked[-1] == {"type": "meeting_board", "text": ""}
    assert len(meeting.conversation()) == lines
    assert await show_meeting_board("hinata", "x") == {"ok": False, "shared": False, "error": "not in a meeting"}


@pytest.mark.asyncio
async def test_the_board_says_why_it_is_not_shown() -> None:
    meeting = _meeting(Clock())
    meeting.set_page(AsyncMock(return_value=None), board=True)
    assert await meeting.show_board("x") == {"ok": False, "shared": False, "error": "no answer from the meeting page"}
    refused = {"ok": False, "shared": False, "error": "Host disabled participant screen sharing."}
    meeting.set_page(AsyncMock(return_value=refused), board=True)
    assert await meeting.show_board("x") == refused
    assert (await meeting.show_board("x" * (BOARD_MAX_CHARS + 1)))["error"].startswith("too long")
    assert meeting.conversation() == []


@pytest.mark.asyncio
async def test_a_long_board_is_shortened_in_the_record() -> None:
    meeting = _meeting(Clock())
    meeting.set_page(AsyncMock(return_value={"ok": True, "shared": True}), board=True)
    await meeting.show_board("あ" * (BOARD_LOG_CHARS + 50))
    assert meeting.conversation()[-1].text == "[ボードに記載] " + "あ" * BOARD_LOG_CHARS + "…"


# ── The internal API an Anima calls to write in the chat ─────


def test_meeting_chat_route_posts_for_the_calling_anima() -> None:
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from server.internal_auth import InternalCaller
    from server.routes.internal import create_internal_router

    callers = {"anima-token": InternalCaller("anima", "sakura"), "operator-token": InternalCaller("operator", "op")}
    app = FastAPI()
    app.include_router(create_internal_router(), prefix="/api")
    app.state.internal_auth = SimpleNamespace(verify=lambda header: callers.get(header or ""))
    meeting, _ = VoiceMeeting.attach(_settings(), inject=MagicMock(), clock=Clock())
    page = AsyncMock(return_value={"posted": True})
    meeting.set_page(page)
    client = TestClient(app)
    url = "/api/internal/voice/meeting-chat"

    ok = client.post(
        url, json={"text": "#9400", "anima": "hinata"}, headers={"X-AnimaWorks-Internal-Auth": "anima-token"}
    )
    assert ok.status_code == 200 and ok.json() == {"posted": True}  # an Anima always writes as itself
    assert page.await_args.args[0] == {"type": "meeting_chat", "text": "#9400"}
    assert client.post(url, json={"text": "x"}).status_code == 401
    operator = {"X-AnimaWorks-Internal-Auth": "operator-token"}
    assert client.post(url, json={"text": "x"}, headers=operator).status_code == 400
    missing = client.post(url, json={"text": "x", "anima": "hinata"}, headers=operator)
    assert missing.status_code == 409 and missing.json()["error"] == "not in a meeting"


def test_meeting_board_route_shows_for_the_calling_anima() -> None:
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from server.internal_auth import InternalCaller
    from server.routes.internal import create_internal_router

    callers = {"anima-token": InternalCaller("anima", "sakura"), "operator-token": InternalCaller("operator", "op")}
    app = FastAPI()
    app.include_router(create_internal_router(), prefix="/api")
    app.state.internal_auth = SimpleNamespace(verify=lambda header: callers.get(header or ""))
    meeting, _ = VoiceMeeting.attach(_settings(), inject=MagicMock(), clock=Clock())
    page = AsyncMock(return_value={"ok": True, "shared": True})
    meeting.set_page(page, board=True)
    client = TestClient(app)
    url = "/api/internal/voice/meeting-board"

    ok = client.post(
        url, json={"text": "| 案 | 費用 |", "anima": "hinata"}, headers={"X-AnimaWorks-Internal-Auth": "anima-token"}
    )
    assert ok.status_code == 200 and ok.json() == {"ok": True, "shared": True}  # an Anima always writes its own
    assert page.await_args.args[0] == {"type": "meeting_board", "text": "| 案 | 費用 |"}
    # the Markdown itself as the body: an Anima sends a file with one command line (curl --data-binary @board.md)
    board = "# 予定\n\n| 月 | 内容 |\n|---|---|\n| 1月 | 説明会 |\n"
    raw = client.post(
        url,
        content=board.encode(),
        headers={"X-AnimaWorks-Internal-Auth": "anima-token", "Content-Type": "text/markdown"},
    )
    assert raw.status_code == 200
    assert page.await_args.args[0] == {"type": "meeting_board", "text": board.strip()}
    named = client.post(
        url + "?anima=sakura",
        content=b"",
        headers={"X-AnimaWorks-Internal-Auth": "operator-token", "Content-Type": "text/markdown"},
    )
    assert named.status_code == 200 and page.await_args.args[0] == {"type": "meeting_board", "text": ""}
    bad = client.post(
        url, content=b"{", headers={"X-AnimaWorks-Internal-Auth": "anima-token", "Content-Type": "application/json"}
    )
    assert bad.status_code == 422
    assert client.post(url, json={"text": "x"}).status_code == 401
    operator = {"X-AnimaWorks-Internal-Auth": "operator-token"}
    assert client.post(url, json={"text": "x"}, headers=operator).status_code == 400
    missing = client.post(url, json={"text": "x", "anima": "hinata"}, headers=operator)
    assert missing.status_code == 409 and missing.json()["error"] == "not in a meeting"


@pytest.mark.asyncio
async def test_server_shutdown_keeps_the_meeting_for_the_restart(tmp_path) -> None:  # type: ignore[no-untyped-def]
    clock = Clock()
    inject = MagicMock()
    meeting, _ = VoiceMeeting.attach(_settings(resume_seconds="90"), inject=inject, clock=clock, state_dir=tmp_path)
    meeting.start()
    meeting.add_utterance("途中の話")
    await meeting.release()  # the bridge's connection went with the server
    await meeting_module.suspend_open_meetings()
    assert meeting._release_task is None and meeting_module._OPEN_MEETINGS == {}
    inject.assert_not_called()  # no chunk, no end notice
    assert (tmp_path / "sakura__936.json").exists()

    clock.tick(60)
    again, resumed = VoiceMeeting.attach(_settings(), inject=inject, clock=clock, state_dir=tmp_path)
    assert resumed and again.meeting_uuid == meeting.meeting_uuid
    await again.close()
    assert "途中の話" in inject.call_args_list[0].kwargs["content"]


@pytest.mark.asyncio
async def test_shutdown_without_a_state_dir_ends_the_meeting() -> None:
    inject = MagicMock()
    meeting, _ = VoiceMeeting.attach(_settings(), inject=inject, clock=Clock())
    meeting.add_utterance("話")
    await meeting_module.suspend_open_meetings()
    assert [c.kwargs["intent"] for c in inject.call_args_list] == ["meeting_transcript", "meeting_ended"]


# ── Leaving the meeting when asked ───────────────────────────


def test_leaving_is_offered_only_when_the_page_can_reach_the_meeting_client() -> None:
    meeting = _meeting(Clock())
    assert "meeting_leave" not in meeting.addressed_prompt("さくら")
    meeting.set_page(AsyncMock())
    assert "animaworks-tool meeting meeting_leave" in meeting.addressed_prompt("さくら")


@pytest.mark.asyncio
async def test_leave_asks_the_page_and_reports_why_it_could_not() -> None:
    meeting, _ = VoiceMeeting.attach(_settings(), inject=MagicMock(), clock=Clock())
    assert (await leave_meeting("sakura"))["error"].startswith("the meeting page cannot")
    page = AsyncMock(return_value={"leaving": True})
    meeting.set_page(page)
    assert await leave_meeting("sakura") == {"leaving": True}
    assert page.await_args.args[0] == {"type": "meeting_leave"}
    meeting.set_page(AsyncMock(return_value=None))
    assert await meeting.request_leave() == {"leaving": False, "error": "no answer from the meeting page"}
    meeting.set_page(AsyncMock(return_value={"leaving": False, "error": "no meeting control"}))
    assert await meeting.request_leave() == {"leaving": False, "error": "no meeting control"}
    assert await leave_meeting("hinata") == {"leaving": False, "error": "not in a meeting"}


@pytest.mark.asyncio
async def test_the_page_leaving_ends_the_meeting_at_once() -> None:
    inject = MagicMock()
    meeting, _ = VoiceMeeting.attach(_settings(resume_seconds="90"), inject=inject, clock=Clock())
    sess, ws, _ = _session(meeting, [])
    sess.enable_meeting_screen()
    meeting.add_utterance("それでは終わりにしましょう")

    async def send_json(event: dict[str, Any]) -> None:
        if event.get("type") == "meeting_leave":
            asyncio.get_running_loop().call_soon(
                lambda: asyncio.ensure_future(sess.handle_page_answer({"id": event["id"], "leaving": True}))
            )

    ws.send_json.side_effect = send_json
    assert await leave_meeting("sakura") == {"leaving": True}
    inject.assert_not_called()  # the page leaves only after the voice: nothing ends yet

    await sess.handle_meeting_left()
    assert meeting._closed and meeting._release_task is None  # no reconnect grace period
    assert [c.kwargs["intent"] for c in inject.call_args_list] == ["meeting_transcript", "meeting_ended"]
    await sess.close()  # the page hangs up afterwards
    assert len(inject.call_args_list) == 2


def test_meeting_leave_route_leaves_for_the_calling_anima() -> None:
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from server.internal_auth import InternalCaller
    from server.routes.internal import create_internal_router

    callers = {"anima-token": InternalCaller("anima", "sakura"), "operator-token": InternalCaller("operator", "op")}
    app = FastAPI()
    app.include_router(create_internal_router(), prefix="/api")
    app.state.internal_auth = SimpleNamespace(verify=lambda header: callers.get(header or ""))
    meeting, _ = VoiceMeeting.attach(_settings(), inject=MagicMock(), clock=Clock())
    page = AsyncMock(return_value={"leaving": True})
    meeting.set_page(page)
    client = TestClient(app)
    url = "/api/internal/voice/meeting-leave"

    ok = client.post(url, headers={"X-AnimaWorks-Internal-Auth": "anima-token"})  # no body
    assert ok.status_code == 200 and ok.json() == {"leaving": True}
    assert page.await_args.args[0] == {"type": "meeting_leave"}
    assert client.post(url).status_code == 401
    operator = {"X-AnimaWorks-Internal-Auth": "operator-token"}
    assert client.post(url, headers=operator).status_code == 400
    missing = client.post(url, json={"anima": "hinata"}, headers=operator)
    assert missing.status_code == 409 and missing.json()["error"] == "not in a meeting"
    assert client.post(url, json={"anima": "sakura"}, headers=operator).status_code == 200
