# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Stable speaker labels across diarization requests (no network)."""

from __future__ import annotations

import struct
from datetime import datetime, timedelta
from typing import Any
from unittest.mock import MagicMock

import pytest

from core.voice.meeting import MeetingSettings, VoiceMeeting
from core.voice.meeting_speakers import UNLABELED, HeardUtterance, MeetingSpeakers
from core.voice.stt_elevenlabs import ElevenLabsSTT

T0 = datetime(2026, 12, 2, 18, 0, 0)
FRAME = 1600  # 0.1 s at 16 kHz


def _voice(who: int, seconds: float) -> bytes:
    """A 'voice' is a constant sample value: the fake diarizer tells people apart by it."""
    return struct.pack(f"<{int(16000 * seconds)}h", *([who * 1000] * int(16000 * seconds)))


class FakeDiarizer:
    """Labels each run of one value; local ids differ in every request (like the real API)."""

    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, audio: bytes) -> dict[str, Any]:
        self.calls.append(len(audio) / 32000)
        samples = struct.unpack(f"<{len(audio) // 2}h", audio)
        local: dict[int, str] = {}
        words: list[dict[str, Any]] = []
        run_value, run_start = 0, 0
        for i in range(0, len(samples), FRAME):
            value = samples[i]
            if value != run_value:
                if run_value:
                    words += self._words(run_value, run_start, i, local)
                run_value, run_start = value, i
        if run_value:
            words += self._words(run_value, run_start, len(samples), local)
        return {"words": words}

    def _words(self, value: int, start: int, end: int, local: dict[int, str]) -> list[dict[str, Any]]:
        if value not in local:
            # numbering starts from a different place each request
            local[value] = f"speaker_{len(local) + len(self.calls) * 7}"
        s, e = start / 16000, end / 16000
        mid = (s + e) / 2
        sid = local[value]
        return [
            {"type": "word", "text": f"v{value // 1000}", "start": s, "end": mid, "speaker_id": sid},
            {"type": "spacing", "text": " ", "start": mid, "end": mid, "speaker_id": sid},
            {"type": "word", "text": "です", "start": mid, "end": e, "speaker_id": sid},
        ]


def _utterances(*whos: int, seconds: float = 3.0) -> list[HeardUtterance]:
    return [HeardUtterance(T0 + timedelta(seconds=10 * i), _voice(w, seconds), f"text{w}") for i, w in enumerate(whos)]


@pytest.mark.asyncio
async def test_labels_stay_the_same_across_requests() -> None:
    fake = FakeDiarizer()
    speakers = MeetingSpeakers(fake)
    first = await speakers.label(_utterances(1, 2, 1))
    assert [(line.speaker, line.text) for line in first] == [
        ("話者A", "v1 です"),
        ("話者B", "v2 です"),
        ("話者A", "v1 です"),
    ]
    assert speakers.known == ["話者A", "話者B"]

    second = await speakers.label(_utterances(2, 3, 1))
    assert [line.speaker for line in second] == ["話者B", "話者C", "話者A"]
    # the second request started with both known voices
    assert fake.calls[1] > 3 * 3.0 + 2 * 1.2


@pytest.mark.asyncio
async def test_two_speakers_in_one_utterance_and_times() -> None:
    speakers = MeetingSpeakers(FakeDiarizer())
    merged = HeardUtterance(T0, _voice(1, 2.0) + _voice(2, 2.0), "まとめて")
    lines = await speakers.label([merged])
    assert [line.speaker for line in lines] == ["話者A", "話者B"]
    assert lines[0].at == T0 and lines[1].at == T0 + timedelta(seconds=2)


@pytest.mark.asyncio
async def test_short_voice_gets_no_reference_and_silence_keeps_its_transcript() -> None:
    speakers = MeetingSpeakers(FakeDiarizer())
    lines = await speakers.label(
        [HeardUtterance(T0, _voice(1, 0.5), "はい"), HeardUtterance(T0 + timedelta(seconds=5), b"\0\0" * 16000, "えー")]
    )
    assert [(line.speaker, line.text) for line in lines] == [("話者A", "v1 です"), (UNLABELED, "えー")]
    assert speakers.known == []  # 0.5 s is too short to recognise the voice later


# ── The meeting log and what the Anima gets on a call ───────


def _meeting(clock_values: list[datetime]) -> VoiceMeeting:
    settings = MeetingSettings.from_query("sakura", {"wake": "さくら", "title": "定例", "meeting_id": "936"})
    it = iter(clock_values)
    last = [clock_values[0]]

    def clock() -> datetime:
        last[0] = next(it, last[0])
        return last[0]

    return VoiceMeeting(settings, inject=MagicMock(), clock=clock)


@pytest.mark.asyncio
async def test_calls_get_the_conversation_once_with_speakers() -> None:
    times = [T0 + timedelta(seconds=s) for s in range(0, 600, 5)]
    meeting = _meeting(times)
    meeting.use_speakers(FakeDiarizer())  # no flush loop yet: labelled by hand below
    meeting.add_utterance("一つ目", audio=_voice(1, 3.0), started_at=T0)
    meeting.add_utterance("二つ目", audio=_voice(2, 3.0), started_at=T0 + timedelta(seconds=4))

    first = meeting.addressed_prompt("さくら、どう？")
    assert "会議の最初から今まで" in first
    assert f"{UNLABELED}(18:00:00): 一つ目" in first and f"{UNLABELED}(18:00:04): 二つ目" in first
    meeting.add_own("見ておきます")

    await meeting.label_pending()
    meeting.add_utterance("三つ目", audio=_voice(1, 3.0), started_at=T0 + timedelta(seconds=60))
    second = meeting.addressed_prompt("さくら、もう一回")
    assert "前回あなたが呼ばれてから今まで" in second
    # what had no speaker is given again with one; the reply and the new utterance follow
    assert "話者A(18:00:00): v1 です" in second and "話者B(18:00:04): v2 です" in second
    assert "さくら(" in second and "見ておきます" in second
    assert f"{UNLABELED}(18:01:00): 三つ目" in second

    third = meeting.addressed_prompt("さくら")
    assert "話者A(18:00:00)" not in third and "見ておきます" not in third
    assert f"{UNLABELED}(18:01:00): 三つ目" in third


@pytest.mark.asyncio
async def test_without_speakers_lines_are_participants_and_long_logs_keep_the_newest() -> None:
    meeting = _meeting([T0])
    object.__setattr__(meeting, "settings", MeetingSettings(**{**meeting.settings.__dict__, "context_max_chars": 60}))
    for i in range(10):
        meeting.add_utterance(f"発言{i}")
    prompt = meeting.addressed_prompt("さくら")
    assert "話者は区別できません" in prompt
    assert "参加者(18:00:00): 発言9" in prompt and "発言0" not in prompt
    assert "ここより前は省略" in prompt


@pytest.mark.asyncio
async def test_diarization_failures_leave_lines_without_speaker_after_three_tries() -> None:
    async def broken(_audio: bytes) -> dict[str, Any]:
        raise RuntimeError("503")

    meeting = _meeting([T0])
    meeting.use_speakers(broken)
    meeting.add_utterance("聞こえた", audio=_voice(1, 2.0), started_at=T0)
    for _ in range(2):
        await meeting.label_pending()
        assert len(meeting._pending) == 1
    await meeting.label_pending()
    assert meeting._pending == []
    assert [(line.speaker, line.text) for line in meeting.conversation()] == [(UNLABELED, "聞こえた")]


def test_diarize_request_fields() -> None:
    stt = ElevenLabsSTT(keyterms=["さくら"], api_key_resolver=lambda: "k")
    assert ("diarize", "false") in stt._fields()
    fields = stt._fields(diarize=True)
    assert ("diarize", "true") in fields and ("timestamps_granularity", "word") in fields
    assert ("keyterms", "さくら") in fields
