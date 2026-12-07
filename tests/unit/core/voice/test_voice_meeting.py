# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for voice meeting mode (an Anima attending a video meeting)."""

from __future__ import annotations

import asyncio
import io
import json
import struct
import wave
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from core.config.schemas import VoiceConfig
from core.voice.meeting import MeetingSettings, VoiceMeeting, keyterms_for
from core.voice.session import VoiceSession
from core.voice.stt_elevenlabs import ElevenLabsSTT, ElevenLabsSTTError, pcm16_to_wav
from core.voice.tts_base import TTSConfig
from tests.unit.voice_transport_test_utils import MockVoiceTransport

FIXED_NOW = datetime(2026, 12, 2, 10, 5, 7)


def _settings(**overrides: object) -> MeetingSettings:
    params = {"wake": "さくら,桜", "title": "定例", "meeting_id": "936", "display_name": "さくら"}
    params.update({k: str(v) for k, v in overrides.items()})
    return MeetingSettings.from_query("sakura", params)


def _audio_frames() -> bytes:
    """PCM16 buffer with enough energy to pass the voice gate."""
    return struct.pack(f"<{8000}h", *([5000] * 8000))


# ── Settings ─────────────────────────────────────────────────


def test_settings_from_query_adds_anima_name_and_clamps_interval() -> None:
    s = MeetingSettings.from_query("sakura", {"wake": " さくら , 桜 ", "chunk_seconds": "1"})
    assert s.wake_words == ("さくら", "桜", "sakura")
    assert s.display_name == "さくら"
    assert s.chunk_interval_seconds == 10.0
    assert s.title == "会議"


def test_settings_defaults_without_params() -> None:
    s = MeetingSettings.from_query("sakura", {})
    assert s.wake_words == ("sakura",)
    assert s.display_name == "sakura"
    assert s.meeting_id == "voice-bridge"


def test_keyterms_are_unique_and_include_extra() -> None:
    assert keyterms_for(_settings(), ["Dr.Example", "さくら", ""]) == ("さくら", "桜", "sakura", "Dr.Example")


# ── Wake word ────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("さくら、今のを Issue にして", True),
        ("桜さんどう思う？", True),
        ("ＳＡＫＵＲＡ ok?", True),
        ("さ く ら", True),
        ("次の議題に行きましょう", False),
    ],
)
def test_is_addressed(text: str, expected: bool) -> None:
    meeting = VoiceMeeting(_settings(), inject=MagicMock(), clock=lambda: FIXED_NOW)
    assert meeting.is_addressed(text) is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("桜井さん、どう思いますか", False),
        ("さくらいさんの資料です", False),
        ("サクライさんお願いします", False),
        ("櫻井さんの件", False),
        ("Sakurai-san, please", False),
        ("さくら、桜井さんの件を Issue にして", True),
        ("櫻井さんとさくらで確認して", True),
        ("さくら、いいですか", True),
    ],
)
def test_wake_exclude_keeps_another_persons_name_from_waking(text: str, expected: bool) -> None:
    from core.voice.meeting import MeetingProfile

    profile = MeetingProfile.from_dict(
        {
            "wake_words": ["さくら", "サクラ", "桜", "sakura"],
            "wake_exclude": ["桜井", "櫻井", "さくらい", "サクライ", "sakurai"],
        }
    )
    meeting = VoiceMeeting(
        MeetingSettings.from_query("sakura", {}, profile), inject=MagicMock(), clock=lambda: FIXED_NOW
    )
    assert meeting.is_addressed(text) is expected


@pytest.mark.parametrize(
    ("text", "called"),
    [
        ("さくら、自己紹介して", True),
        ("さくらさん？", True),
        ("ねえ、さくら", True),
        ("さくらー", True),
        ("Sakura, are you there?", True),
        ("サクラちゃんが参加してますね", False),
        ("じゃあ、サクラに指示してください", False),
        ("さくらちゃん眠たそうですね", False),
        ("sakura is here", False),
        ("桜井さん、どうですか", False),
    ],
)
def test_a_call_is_told_from_a_mention(text: str, called: bool) -> None:
    from core.voice.meeting import MeetingProfile

    profile = MeetingProfile.from_dict(
        {"wake_words": ["さくら", "サクラ", "桜", "sakura"], "wake_exclude": ["桜井", "櫻井"]}
    )
    meeting = VoiceMeeting(
        MeetingSettings.from_query("sakura", {}, profile), inject=MagicMock(), clock=lambda: FIXED_NOW
    )
    assert meeting.is_called(text) is called


def test_addressed_prompt_contains_recent_lines_and_call() -> None:
    meeting = VoiceMeeting(_settings(), inject=MagicMock(), clock=lambda: FIXED_NOW)
    meeting.add_utterance("ログイン画面が遅い")
    meeting.add_own("確認します")
    prompt = meeting.addressed_prompt("さくら、Issue にして")
    assert "参加者(10:05:07): ログイン画面が遅い" in prompt
    assert "さくら(10:05:07): 確認します" in prompt
    assert prompt.rstrip().endswith("あなたの名前が出た発言: さくら、Issue にして")
    # the Anima may stay silent when its name only came up
    assert "[silent] とだけ書いてください" in prompt
    # nothing Anima-specific unless its meeting.json says so
    assert "zoom-meeting-live" not in prompt and "Slack" not in meeting.greeting()


# ── Per-Anima meeting profile (animas/<name>/meeting.json) ───


def test_profile_sets_name_wake_words_greeting_and_instructions(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import json

    from core.voice.meeting import MeetingProfile, load_meeting_profile

    (tmp_path / "sora").mkdir()
    (tmp_path / "sora" / "meeting.json").write_text(
        json.dumps(
            {
                "display_name": "そら",
                "wake_words": ["そら", "ソラ"],
                "tts": {"provider": "elevenlabs", "voice_id": "v-sora"},
                "look": "anime",
                "keyterms": "Dr.Example, Issue",
                "greeting": "{name}です。議事録を取ります。",
                "instructions": "頼まれたことは Issue にしてください。",
            }
        ),
        encoding="utf-8",
    )
    profile = load_meeting_profile(tmp_path, "sora")
    assert (profile.tts_provider, profile.tts_voice_id, profile.look) == ("elevenlabs", "v-sora", "anime")
    assert profile.keyterms == ("Dr.Example", "Issue")

    s = MeetingSettings.from_query("sora", {"meeting_id": "1"}, profile)
    assert s.display_name == "そら"
    assert s.wake_words == ("そら", "ソラ", "sora")
    meeting = VoiceMeeting(s, inject=MagicMock(), clock=lambda: FIXED_NOW)
    assert meeting.greeting() == "そらです。議事録を取ります。"
    assert "頼まれたことは Issue にしてください。" in meeting.addressed_prompt("そら、どう？")

    # the bridge's parameters still win
    s2 = MeetingSettings.from_query("sora", {"display_name": "空", "wake": "空"}, profile)
    assert s2.display_name == "空" and s2.wake_words == ("空", "sora")
    # no file, or a broken one: plain defaults
    assert load_meeting_profile(tmp_path, "nobody") == MeetingProfile()
    (tmp_path / "sora" / "meeting.json").write_text("{broken", encoding="utf-8")
    assert load_meeting_profile(tmp_path, "sora") == MeetingProfile()


def test_empty_greeting_means_no_greeting() -> None:
    from core.voice.meeting import MeetingProfile

    assert MeetingProfile.from_dict({}).greeting is None
    quiet = VoiceMeeting(
        MeetingSettings.from_query("sora", {}, MeetingProfile.from_dict({"greeting": ""})),
        inject=MagicMock(),
        clock=lambda: FIXED_NOW,
    )
    assert quiet.greeting() == ""


def test_without_profile_the_name_is_the_anima_name() -> None:
    s = MeetingSettings.from_query("nagi", {})
    assert s.display_name == "nagi" and s.wake_words == ("nagi",)
    meeting = VoiceMeeting(s, inject=MagicMock(), clock=lambda: FIXED_NOW)
    assert meeting.greeting() == "nagiです。AI として会議に参加しています。用があるときは「nagi」と呼んでください。"


# ── Delivery ─────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _no_open_meetings():  # type: ignore[no-untyped-def]
    from core.voice import meeting as meeting_module

    meeting_module._OPEN_MEETINGS.clear()
    yield
    meeting_module._OPEN_MEETINGS.clear()


@pytest.mark.asyncio
async def test_flush_delivers_zoom_compatible_chunk_and_end_notice() -> None:
    inject = MagicMock()
    meeting = VoiceMeeting(_settings(), inject=inject, clock=lambda: FIXED_NOW)
    meeting.add_utterance("一つ目")
    meeting.add_utterance("二つ目")
    assert await meeting.flush() is True
    await meeting.close()

    assert inject.call_count == 2
    chunk = inject.call_args_list[0].kwargs
    assert chunk["source"] == "zoom"
    assert chunk["intent"] == "meeting_transcript"
    assert chunk["external_thread_ts"] == f"zoom-{meeting.meeting_uuid}"
    assert chunk["content"].splitlines() == [
        "[Zoom会議実況 チャンク#1 | 会議: 定例 (936) | 10:05〜]",
        "参加者(10:05:07): 一つ目",
        "参加者(10:05:07): 二つ目",
    ]
    end = inject.call_args_list[1].kwargs
    assert end["intent"] == "meeting_ended"
    assert end["content"].startswith("[Zoom会議終了 | 会議: 定例 (936) | 全1チャンク配信済み]")


@pytest.mark.asyncio
async def test_close_without_lines_sends_nothing() -> None:
    inject = MagicMock()
    meeting = VoiceMeeting(_settings(), inject=inject, clock=lambda: FIXED_NOW)
    await meeting.close()
    inject.assert_not_called()


@pytest.mark.asyncio
async def test_own_lines_alone_are_not_delivered() -> None:
    inject = MagicMock()
    meeting = VoiceMeeting(_settings(), inject=inject, clock=lambda: FIXED_NOW)
    meeting.add_own("さくらです。会議に参加しています。")
    assert await meeting.flush() is True
    await meeting.close()
    inject.assert_not_called()


@pytest.mark.asyncio
async def test_greeting_is_delivered_once_someone_speaks() -> None:
    inject = MagicMock()
    meeting = VoiceMeeting(_settings(), inject=inject, clock=lambda: FIXED_NOW)
    meeting.add_own("あいさつ")
    meeting.add_utterance("よろしく")
    await meeting.flush()
    assert inject.call_args_list[0].kwargs["content"].splitlines()[1:] == [
        "さくら(10:05:07): あいさつ",
        "参加者(10:05:07): よろしく",
    ]


@pytest.mark.asyncio
async def test_reconnect_within_grace_continues_the_same_meeting() -> None:
    inject = MagicMock()
    first, resumed = VoiceMeeting.attach(_settings(resume_seconds=30), inject=inject, clock=lambda: FIXED_NOW)
    assert resumed is False
    first.add_utterance("切れる前")
    await first.release()  # connection dropped: close is pending

    second, resumed = VoiceMeeting.attach(_settings(resume_seconds=30), inject=inject, clock=lambda: FIXED_NOW)
    assert second is first and resumed is True
    second.add_utterance("つながった後")
    await second.flush()
    assert inject.call_args_list[0].kwargs["content"].splitlines()[1:] == [
        "[接続断により一部欠落]",
        "参加者(10:05:07): 切れる前",
        "参加者(10:05:07): つながった後",
    ]
    await second.release()
    await second.close()
    assert [c.kwargs["intent"] for c in inject.call_args_list] == ["meeting_transcript", "meeting_ended"]


@pytest.mark.asyncio
async def test_meeting_closes_when_grace_runs_out() -> None:
    inject = MagicMock()
    meeting, _ = VoiceMeeting.attach(_settings(resume_seconds=0.01), inject=inject, clock=lambda: FIXED_NOW)
    meeting.add_utterance("一言")
    await meeting.release()
    await asyncio.sleep(0.05)
    assert [c.kwargs["intent"] for c in inject.call_args_list] == ["meeting_transcript", "meeting_ended"]
    again, resumed = VoiceMeeting.attach(_settings(), inject=inject, clock=lambda: FIXED_NOW)
    assert resumed is False and again is not meeting


@pytest.mark.asyncio
async def test_second_bridge_shares_the_meeting_until_both_leave() -> None:
    inject = MagicMock()
    a, _ = VoiceMeeting.attach(_settings(resume_seconds=0), inject=inject, clock=lambda: FIXED_NOW)
    b, resumed = VoiceMeeting.attach(_settings(resume_seconds=0), inject=inject, clock=lambda: FIXED_NOW)
    assert b is a and resumed is True
    a.add_utterance("一言")
    await a.release()
    inject.assert_not_called()
    await b.release()
    assert [c.kwargs["intent"] for c in inject.call_args_list] == ["meeting_transcript", "meeting_ended"]


@pytest.mark.asyncio
async def test_failed_delivery_keeps_lines_for_next_flush() -> None:
    inject = MagicMock(side_effect=[RuntimeError("disk"), None])
    meeting = VoiceMeeting(_settings(), inject=inject, clock=lambda: FIXED_NOW)
    meeting.add_utterance("残る行")
    assert await meeting.flush() is False
    assert await meeting.flush() is True
    assert "残る行" in inject.call_args_list[1].kwargs["content"]
    assert "チャンク#2" in inject.call_args_list[1].kwargs["content"]


# ── Session ──────────────────────────────────────────────────


def _make_session(stt_texts: list[str]) -> tuple[VoiceSession, AsyncMock, MagicMock]:
    stt = MagicMock()
    stt.supports_streaming = False
    stt.transcribe_buffer_async = AsyncMock(side_effect=[{"raw_text": t, "language": "ja"} for t in stt_texts])
    tts = AsyncMock()
    tts.health_check = AsyncMock(return_value=True)
    ws = AsyncMock()
    inject = MagicMock()
    meeting = VoiceMeeting(_settings(resume_seconds=0), inject=inject, clock=lambda: FIXED_NOW)
    sess = VoiceSession(
        "sakura",
        MockVoiceTransport(ws),
        stt,
        tts,
        TTSConfig(provider="voicevox"),
        MagicMock(),
        VoiceConfig(stt_refine_enabled=False, proactive_enabled=True),
        meeting=meeting,
    )
    return sess, ws, inject


async def _drain(sess: VoiceSession) -> None:
    for _ in range(50):
        await asyncio.sleep(0)
    if sess._meeting_reply_task is not None:
        await sess._meeting_reply_task


async def _speak(sess: VoiceSession) -> None:
    await sess.handle_audio_chunk(_audio_frames())
    await sess.handle_speech_end()


@pytest.mark.asyncio
async def test_meeting_mode_logs_without_replying_unless_called() -> None:
    sess, ws, _ = _make_session(["次の議題です", "さくら、今のを Issue にして"])
    sess._respond_to_text = AsyncMock()  # type: ignore[method-assign]
    assert sess._proactive_enabled is False

    await _speak(sess)
    await _drain(sess)
    sess._respond_to_text.assert_not_called()

    await _speak(sess)
    await _drain(sess)
    sess._respond_to_text.assert_awaited_once()
    prompt = sess._respond_to_text.call_args.args[0]
    assert "参加者(10:05:07): 次の議題です" in prompt
    assert sess._respond_to_text.call_args.kwargs == {"send_transcript": False, "images": [], "may_stay_silent": True}

    sent = [c.args[0] for c in ws.send_json.call_args_list]
    assert {"type": "transcript", "text": "次の議題です"} in sent
    assert sess._meeting is not None and len(sess._meeting.recent_lines()) == 2
    await sess.close()


@pytest.mark.asyncio
async def test_meeting_mode_keeps_logging_while_processing() -> None:
    sess, _, _ = _make_session(["さくら、まとめて", "続けて話す人"])
    gate = asyncio.Event()

    async def _slow_reply(*_: object, **__: object) -> None:
        await gate.wait()

    sess._respond_to_text = AsyncMock(side_effect=_slow_reply)  # type: ignore[method-assign]
    await _speak(sess)
    for _ in range(20):
        await asyncio.sleep(0)
    assert sess._processing is True

    await _speak(sess)
    for _ in range(20):
        await asyncio.sleep(0)
    assert sess._meeting is not None
    assert sess._meeting.recent_lines()[-1].endswith("続けて話す人")

    gate.set()
    await _drain(sess)
    assert sess._processing is False
    await sess.close()


@pytest.mark.asyncio
async def test_a_call_gets_the_ack_and_a_mention_does_not() -> None:
    sess, _, _ = _make_session(["さくらちゃんが来てますね", "さくら、まとめて"])
    sess._respond_to_text = AsyncMock()  # type: ignore[method-assign]
    sess._send_meeting_ack = AsyncMock()  # type: ignore[method-assign]

    await _speak(sess)
    await _drain(sess)
    sess._send_meeting_ack.assert_not_awaited()
    assert sess._respond_to_text.call_args.kwargs["may_stay_silent"] is True
    assert "で始めないで" not in sess._respond_to_text.call_args.args[0]

    await _speak(sess)
    await _drain(sess)
    sess._send_meeting_ack.assert_awaited_once()
    assert "「はい」で始めないで" in sess._respond_to_text.call_args.args[0]
    await sess.close()


@pytest.mark.asyncio
async def test_a_call_while_busy_is_answered_after_the_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    import core.voice.session as session_mod

    monkeypatch.setattr(session_mod, "MEETING_BUSY_POLL_SEC", 0.001)
    sess, _, _ = _make_session(["さくら、まとめて", "さくら、自己紹介して"])
    gate = asyncio.Event()

    async def _slow_reply(*_: object, **__: object) -> None:
        await gate.wait()

    sess._respond_to_text = AsyncMock(side_effect=_slow_reply)  # type: ignore[method-assign]
    sess._send_meeting_ack = AsyncMock()  # type: ignore[method-assign]
    await _speak(sess)
    for _ in range(20):
        await asyncio.sleep(0)
    assert sess._respond_to_text.await_count == 1

    await _speak(sess)  # heard while the first reply is being thought
    for _ in range(20):
        await asyncio.sleep(0)
    assert sess._respond_to_text.await_count == 1

    gate.set()
    await _drain(sess)
    assert sess._meeting_pending_task is not None
    await sess._meeting_pending_task
    await _drain(sess)
    assert sess._respond_to_text.await_count == 2
    assert sess._respond_to_text.call_args.args[0].rstrip().endswith("あなたの名前が出た発言: さくら、自己紹介して")
    await sess.close()


@pytest.mark.asyncio
async def test_a_call_heard_before_the_reply_is_asked_joins_it() -> None:
    sess, _, _ = _make_session(["さくら、まとめて", "さくら、あと日程も"])
    sess._respond_to_text = AsyncMock()  # type: ignore[method-assign]
    sess._send_meeting_ack = AsyncMock()  # type: ignore[method-assign]
    assert sess._meeting is not None
    labels = asyncio.Event()

    async def _slow_labels() -> None:
        await labels.wait()

    sess._meeting.label_pending = _slow_labels  # type: ignore[method-assign]
    await _speak(sess)
    for _ in range(20):
        await asyncio.sleep(0)
    await _speak(sess)  # heard while the first call still waits for its speakers
    for _ in range(20):
        await asyncio.sleep(0)
    labels.set()
    await _drain(sess)
    if sess._meeting_pending_task is not None:
        await sess._meeting_pending_task
    sess._respond_to_text.assert_awaited_once()
    assert sess._respond_to_text.call_args.args[0].rstrip().endswith("さくら、まとめて\nさくら、あと日程も")
    await sess.close()


def _agent_stream(*deltas: str):
    async def stream_full_agent(text, *, from_person, extra_params=None, ipc_timeout=None):
        for delta in deltas:
            yield SimpleNamespace(done=False, chunk=json.dumps({"type": "text_delta", "text": delta}), result=None)
        yield SimpleNamespace(done=True, chunk=None, result={"cycle_result": {"emotion": "neutral"}})

    return stream_full_agent


@pytest.mark.asyncio
async def test_a_silent_reply_is_neither_shown_spoken_nor_logged() -> None:
    sess, ws, _ = _make_session([])
    sess._front_conversation.stream_full_agent = _agent_stream("[sil", "ent]", "\n<!-- emotion: {}-->")  # type: ignore[method-assign]
    sess._enqueue_tts = AsyncMock()  # type: ignore[method-assign]
    await sess._respond_to_text("サクラちゃんが", "human", send_transcript=False, may_stay_silent=True)
    sent = [c.args[0] for c in ws.send_json.call_args_list]
    assert not [e for e in sent if e.get("type") == "response_text"]
    assert {"type": "response_done", "emotion": "neutral"} in sent
    sess._enqueue_tts.assert_not_awaited()
    assert sess._meeting is not None and sess._meeting.recent_lines() == []
    await sess.close()


@pytest.mark.asyncio
async def test_a_spoken_reply_passes_the_silence_check_whole() -> None:
    sess, ws, _ = _make_session([])
    sess._front_conversation.stream_full_agent = _agent_stream("[", "資料は", "Slack に出しました。")  # type: ignore[method-assign]
    await sess._respond_to_text("さくら、資料は？", "human", send_transcript=False, may_stay_silent=True)
    text = "".join(c.args[0]["text"] for c in ws.send_json.call_args_list if c.args[0].get("type") == "response_text")
    assert text == "[資料はSlack に出しました。"
    assert sess._meeting is not None and sess._meeting.recent_lines() == [
        "さくら(10:05:07): [資料はSlack に出しました。"
    ]
    await sess.close()


@pytest.mark.asyncio
async def test_meeting_mode_does_not_feed_streaming_decoder() -> None:
    sess, _, _ = _make_session([])
    await sess.handle_audio_chunk(_audio_frames())
    assert not sess._streamer.has_content()
    assert sess._stream_task is None
    await sess.close()


@pytest.mark.asyncio
async def test_meeting_keeps_listening_while_speaking() -> None:
    sess, _, _ = _make_session([])
    sess._tts_playing = True
    await sess.handle_audio_chunk(_audio_frames())
    assert len(sess._audio_buffer) > 0
    await sess.close()


@pytest.mark.asyncio
async def test_spoken_reply_is_logged_as_own_line() -> None:
    sess, _, _ = _make_session([])
    transport = sess._transport
    await transport.send_event({"type": "response_start"})
    await transport.send_event({"type": "response_text", "text": "Slack に"})
    await transport.send_event({"type": "response_text", "text": "出しました"})
    await transport.send_event({"type": "response_done", "emotion": "smile"})
    assert sess._meeting is not None
    assert sess._meeting.recent_lines() == ["さくら(10:05:07): Slack に出しました"]
    await sess.close()


@pytest.mark.asyncio
async def test_close_delivers_meeting_log() -> None:
    sess, _, inject = _make_session(["議事メモ"])
    sess._respond_to_text = AsyncMock()  # type: ignore[method-assign]
    await _speak(sess)
    await _drain(sess)
    await sess.close()
    intents = [c.kwargs["intent"] for c in inject.call_args_list]
    assert intents == ["meeting_transcript", "meeting_ended"]


# ── ElevenLabs STT ───────────────────────────────────────────


def test_pcm16_to_wav_header() -> None:
    data = pcm16_to_wav(b"\x00\x01" * 160)
    with wave.open(io.BytesIO(data)) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) == (1, 2, 16000, 160)


def test_v3_fields_include_keyterms() -> None:
    stt = ElevenLabsSTT(keyterms=["さくら", " ", "Dr.Example"], api_key_resolver=lambda: "k")
    fields = stt._fields()
    assert ("model_id", "scribe_v3") in fields
    assert ("language_code", "ja") in fields
    assert ("numbers_format", "digits") in fields
    assert [v for k, v in fields if k == "keyterms"] == ["さくら", "Dr.Example"]


def test_v2_fields_skip_v3_only_options() -> None:
    fields = ElevenLabsSTT(model_id="scribe_v2", keyterms=["x"], api_key_resolver=lambda: "k")._fields()
    assert all(k not in {"keyterms", "numbers_format"} for k, _ in fields)


def test_missing_api_key_raises() -> None:
    def _missing() -> str:
        raise RuntimeError("no key")

    with pytest.raises(ElevenLabsSTTError):
        ElevenLabsSTT(api_key_resolver=_missing).transcribe_buffer(b"\x00\x00" * 10)


def test_result_parsing_and_http_error() -> None:
    stt = ElevenLabsSTT(api_key_resolver=lambda: "k")
    ok = httpx.Response(200, json={"text": " こんにちは ", "language_code": "jpn"})
    assert stt._result(ok) == {"raw_text": "こんにちは", "language": "ja"}
    with pytest.raises(ElevenLabsSTTError):
        stt._result(httpx.Response(401, text="unauthorized"))


def test_meeting_tts_loader_keeps_speed_and_pitch(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import json

    from server.routes.voice import _meeting_tts_loader

    anima = tmp_path / "sakura"
    anima.mkdir()
    (anima / "status.json").write_text(
        json.dumps({"voice": {"tts_provider": "voicevox", "voice_id": "1", "speed": 1.2, "pitch": 0.1}}),
        encoding="utf-8",
    )
    cfg = _meeting_tts_loader("gemini", "Leda")(tmp_path, "sakura", VoiceConfig())
    assert (cfg.provider, cfg.voice_id, cfg.speed, cfg.pitch) == ("gemini", "Leda", 1.2, 0.1)


@pytest.mark.asyncio
async def test_meeting_call_labels_the_newest_lines_before_answering() -> None:
    """Who said the latest lines (the call included) is known before the Anima answers."""
    sess, _, _ = _make_session(["ログイン画面が遅いです", "さくら、どう思う？"])
    sess._respond_to_text = AsyncMock()  # type: ignore[method-assign]
    diarized: list[int] = []

    async def diarize(audio: bytes) -> dict:
        diarized.append(len(audio))
        # both utterances in one request: 0.5 s each, separated by the 0.8 s gap
        return {
            "words": [
                {"type": "word", "text": "ログイン画面が遅いです", "start": 0.0, "end": 0.4, "speaker_id": "speaker_0"},
                {"type": "word", "text": "さくら、どう思う？", "start": 1.3, "end": 1.7, "speaker_id": "speaker_1"},
            ]
        }

    assert sess._meeting is not None
    sess._meeting.use_speakers(diarize)
    await _speak(sess)
    await _speak(sess)
    await _drain(sess)

    assert len(diarized) == 1
    prompt = sess._respond_to_text.call_args.args[0]
    assert "話者A(" in prompt and "ログイン画面が遅いです" in prompt
    assert "話者B(" in prompt and "話者未確定" not in prompt.split("---")[1]
    await sess.close()


def test_meeting_profile_endpoint_gives_the_page_name_wake_words_and_look(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import json

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from server.routes.voice import create_voice_router

    (tmp_path / "sora").mkdir()
    (tmp_path / "sora" / "meeting.json").write_text(
        json.dumps({"display_name": "そら", "wake_words": ["ソラ"], "wake_exclude": ["ソラマメ"], "look": "realistic"}),
        encoding="utf-8",
    )
    (tmp_path / "nagi").mkdir()
    app = FastAPI()
    app.state.animas_dir = tmp_path
    app.include_router(create_voice_router())
    client = TestClient(app)

    assert client.get("/api/voice/meeting-profile/sora").json() == {
        "anima": "sora",
        "display_name": "そら",
        "wake_words": ["そら", "ソラ", "sora"],
        "wake_exclude": ["ソラマメ"],
        "look": "realistic",
    }
    assert client.get("/api/voice/meeting-profile/nagi").json()["wake_words"] == ["nagi"]
    assert client.get("/api/voice/meeting-profile/nobody").status_code == 404
    assert client.get("/api/voice/meeting-profile/.hidden").status_code == 400


# ── The meeting screen on a call ────────────────────────────


def test_addressed_prompt_mentions_the_screen_only_when_attached() -> None:
    meeting = VoiceMeeting(_settings(), inject=MagicMock(), clock=lambda: FIXED_NOW)
    assert "画面" not in meeting.addressed_prompt("さくら")
    assert "呼ばれた時点の会議の画面" in meeting.addressed_prompt("さくら", screen=True)


def _answer_screen(sess: VoiceSession, ws: AsyncMock, answer: dict | None) -> None:
    """The bridge page: answers each meeting_screen_request (None: never answers)."""

    async def send_json(event: dict) -> None:
        if event.get("type") == "meeting_screen_request" and answer is not None:
            asyncio.get_running_loop().call_soon(
                lambda: asyncio.ensure_future(sess.handle_meeting_screen({"id": event["id"], **answer}))
            )

    ws.send_json.side_effect = send_json


@pytest.mark.asyncio
async def test_call_attaches_the_meeting_screen_from_the_page() -> None:
    sess, ws, _ = _make_session(["さくら、この人だれ？"])
    sess._respond_to_text = AsyncMock()  # type: ignore[method-assign]
    sess.enable_meeting_screen()
    _answer_screen(sess, ws, {"media_type": "image/jpeg", "data": "QUJD"})

    await _speak(sess)
    await _drain(sess)
    kwargs = sess._respond_to_text.call_args.kwargs
    assert kwargs["images"] == [{"data": "QUJD", "media_type": "image/jpeg"}]
    assert "呼ばれた時点の会議の画面" in sess._respond_to_text.call_args.args[0]
    await sess.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [None, {"error": "Screen Recording is not granted"}, {"media_type": "text/html", "data": "x"}],
)
async def test_call_goes_on_without_a_screen_when_none_comes(answer: dict | None, monkeypatch) -> None:
    import core.voice.session as session_module

    monkeypatch.setattr(session_module, "MEETING_SCREEN_WAIT_SEC", 0.05)
    sess, ws, _ = _make_session(["さくら、どう？"])
    sess._respond_to_text = AsyncMock()  # type: ignore[method-assign]
    sess.enable_meeting_screen()
    _answer_screen(sess, ws, answer)

    await _speak(sess)
    await _drain(sess)
    assert sess._respond_to_text.call_args.kwargs["images"] == []
    assert "画面" not in sess._respond_to_text.call_args.args[0]
    assert sess._page_waiters == {}
    await sess.close()


@pytest.mark.asyncio
async def test_without_the_page_capability_no_screen_is_asked() -> None:
    sess, ws, _ = _make_session(["さくら、どう？"])
    sess._respond_to_text = AsyncMock()  # type: ignore[method-assign]
    await _speak(sess)
    await _drain(sess)
    sent = [c.args[0] for c in ws.send_json.call_args_list]
    assert not any(e.get("type") == "meeting_screen_request" for e in sent)
    await sess.handle_meeting_screen({"id": "nonsense"})  # stray answers are ignored
    await sess.close()


@pytest.mark.asyncio
async def test_images_go_to_the_full_agent_with_the_turn() -> None:
    sess, _, _ = _make_session([])
    seen: dict = {}

    async def stream_full_agent(text, *, from_person, extra_params=None, ipc_timeout=None):
        seen["extra_params"] = extra_params
        if False:
            yield None

    sess._front_conversation.stream_full_agent = stream_full_agent  # type: ignore[method-assign]
    images = [{"data": "QUJD", "media_type": "image/jpeg"}]
    await sess._respond_to_text("さくら", "human", send_transcript=False, images=images)
    assert seen["extra_params"] == {"images": images}
    await sess._respond_to_text("さくら", "human", send_transcript=False)
    assert seen["extra_params"] is None
    await sess.close()
