from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Meeting mode for a voice session (an Anima attending a video meeting).

The browser bridge page sends the meeting's mixed audio over the normal voice
WebSocket. In meeting mode the session:

- transcribes every utterance and keeps a running meeting log,
- answers out loud only when its wake word (the Anima's name) is heard,
- delivers the log to the Anima inbox in chunks, in the same format as the
  Zoom RTMS gateway (``[Zoom会議実況 チャンク#N …]`` / ``[Zoom会議終了 …]``),
  so the meeting skills that handle RTMS transcripts handle these too.

The bridge hears one mixed stream. With an engine that can diarize
(ElevenLabs), the utterances are labelled with speakers in the background
(``core.voice.meeting_speakers``: 話者A, 話者B, … kept stable across the
meeting); otherwise every line has a generic participant label. The Anima's own
replies are logged under its display name.

When the Anima is called by name it gets the conversation so far: the first
call carries the whole meeting, each later call what was said since the one
before (the earlier part is already in its conversation).

The inbox chunks keep the per-utterance lines (participant label).

What the Anima is called, how it is woken, its meeting voice, greeting and
instructions come from its own ``meeting.json`` (``animas/<name>/meeting.json``,
see :class:`MeetingProfile`); the bridge's query parameters override them.

A dropped connection (a network blip, a page reload) does not end the
meeting: the bridge reconnects with the same meeting id within
``resume_grace_seconds`` and continues the same log, without a new greeting.
"""

import asyncio
import contextlib
import json
import logging
import unicodedata
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from core.i18n import t
from core.time_utils import now_local
from core.voice.meeting_speakers import BYTES_PER_SECOND, UNLABELED, HeardUtterance, MeetingSpeakers, SpeakerLine

logger = logging.getLogger(__name__)

PARTICIPANT_LABEL = "参加者"
_GAP_NOTICE = "[接続断により一部欠落]"


def _normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in folded if not ch.isspace())


MEETING_PROFILE_FILE = "meeting.json"


def _strings(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        value = value.split(",")
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(s for s in (str(v).strip() for v in value) if s)


@dataclass(frozen=True)
class MeetingProfile:
    """How one Anima attends meetings: ``animas/<name>/meeting.json`` (every key optional).

    ``display_name``: the name shown in the meeting and used in prompts.
    ``wake_words``: what it answers to (its name always counts too).
    ``tts``: ``{"provider": …, "voice_id": …}`` for the meeting (the bridge may
    not reach the Anima's usual local TTS engine).
    ``look``: the meeting picture (``realistic`` / ``anime``), for the bridge page.
    ``keyterms``: vocabulary hints for speech recognition.
    ``greeting``: said once on joining (``{name}`` is the display name).
    ``instructions``: added to every call (how to handle requests in meetings).
    """

    display_name: str = ""
    wake_words: tuple[str, ...] = ()
    tts_provider: str = ""
    tts_voice_id: str = ""
    look: str = ""
    keyterms: tuple[str, ...] = ()
    greeting: str = ""
    instructions: str = ""

    @classmethod
    def from_dict(cls, data: Any) -> MeetingProfile:
        if not isinstance(data, dict):
            return cls()
        tts = data.get("tts") if isinstance(data.get("tts"), dict) else {}
        return cls(
            display_name=str(data.get("display_name") or "").strip(),
            wake_words=_strings(data.get("wake_words")),
            tts_provider=str(tts.get("provider") or "").strip(),
            tts_voice_id=str(tts.get("voice_id") or "").strip(),
            look=str(data.get("look") or "").strip(),
            keyterms=_strings(data.get("keyterms")),
            greeting=str(data.get("greeting") or "").strip(),
            instructions=str(data.get("instructions") or "").strip(),
        )


def load_meeting_profile(animas_dir: Path, anima_name: str) -> MeetingProfile:
    """The Anima's meeting profile; empty (all defaults) when missing or unreadable."""
    path = Path(animas_dir) / anima_name / MEETING_PROFILE_FILE
    if not path.is_file():
        return MeetingProfile()
    try:
        return MeetingProfile.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as e:
        logger.warning("Meeting profile unreadable (%s): %s", path, e)
        return MeetingProfile()


@dataclass(frozen=True)
class MeetingSettings:
    """Per-connection meeting parameters (from the bridge page's query string)."""

    anima_name: str
    display_name: str
    title: str
    meeting_id: str
    wake_words: tuple[str, ...]
    chunk_interval_seconds: float = 60.0
    chunk_max_chars: int = 4000
    context_lines: int = 15
    resume_grace_seconds: float = 90.0
    # speaker labelling: how often, and how much audio per diarization request
    speaker_interval_seconds: float = 30.0
    speaker_batch_seconds: float = 90.0
    # the conversation given to the Anima on a call (the newest part, when longer)
    context_max_chars: int = 24000
    greeting: str = ""
    instructions: str = ""

    @classmethod
    def from_query(cls, anima_name: str, params: Any, profile: MeetingProfile | None = None) -> MeetingSettings:
        """Build settings from the query parameters (strings) over the Anima's profile."""
        profile = profile or MeetingProfile()

        def get(key: str, default: str = "") -> str:
            value = params.get(key) if params is not None else None
            return str(value).strip() if value else default

        words = [w.strip() for w in get("wake").split(",") if w.strip()] or list(profile.wake_words)
        display = get("display_name") or profile.display_name or (words[0] if words else anima_name)
        if display not in words:
            words.insert(0, display)
        if anima_name not in words:
            words.append(anima_name)
        try:
            interval = float(get("chunk_seconds", "60"))
        except ValueError:
            interval = 60.0
        try:
            grace = float(get("resume_seconds", "90"))
        except ValueError:
            grace = 90.0
        return cls(
            anima_name=anima_name,
            display_name=display,
            title=get("title", "会議"),
            meeting_id=get("meeting_id", "voice-bridge"),
            wake_words=tuple(words),
            chunk_interval_seconds=min(max(interval, 10.0), 600.0),
            resume_grace_seconds=min(max(grace, 0.0), 600.0),
            greeting=profile.greeting,
            instructions=profile.instructions,
        )


# Meetings that are attended or waiting for their bridge to reconnect.
_OPEN_MEETINGS: dict[tuple[str, str], VoiceMeeting] = {}


def _default_inject(anima_name: str) -> Callable[..., Any]:
    from core.messaging.messenger import Messenger
    from core.paths import get_shared_dir

    messenger = Messenger(get_shared_dir(), anima_name)
    return messenger.receive_external


class VoiceMeeting:
    """Running log, wake-word gate and inbox delivery for one attended meeting."""

    def __init__(
        self,
        settings: MeetingSettings,
        *,
        inject: Callable[..., Any] | None = None,
        clock: Callable[[], Any] = now_local,
    ) -> None:
        self.settings = settings
        self._inject_fn = inject
        self._clock = clock
        self.meeting_uuid = f"bridge-{uuid.uuid4().hex[:12]}"
        self._started = clock()
        self._wake = tuple(w for w in (_normalize(x) for x in settings.wake_words) if w)
        self._buffer: list[str] = []
        self._buffer_chars = 0
        self._recent: deque[str] = deque(maxlen=max(1, settings.context_lines))
        self._seq = 1
        self._delivered = 0
        self._gap_pending = False
        self._heard = False
        self._lock = asyncio.Lock()
        self._flush_task: asyncio.Task[None] | None = None
        self._closed = False
        self._attached = 0
        self._release_task: asyncio.Task[None] | None = None
        # the whole conversation: labelled lines, and utterances still waiting for a speaker
        self._lines: list[SpeakerLine] = []
        self._pending: list[HeardUtterance] = []
        self._speakers: MeetingSpeakers | None = None
        self._speaker_task: asyncio.Task[None] | None = None
        self._speaker_lock = asyncio.Lock()
        self._speaker_failures = 0
        self._given: set[SpeakerLine] = set()
        self._calls = 0

    @classmethod
    def attach(
        cls,
        settings: MeetingSettings,
        *,
        inject: Callable[..., Any] | None = None,
        clock: Callable[[], Any] = now_local,
    ) -> tuple[VoiceMeeting, bool]:
        """Join the open meeting with this id, or open a new one.

        Returns ``(meeting, resumed)``. Each attach is paired with one
        :meth:`release`.
        """
        key = (settings.anima_name, settings.meeting_id)
        meeting = _OPEN_MEETINGS.get(key)
        resumed = meeting is not None and not meeting._closed
        if not resumed:
            meeting = cls(settings, inject=inject, clock=clock)
            _OPEN_MEETINGS[key] = meeting
        assert meeting is not None
        if meeting._release_task is not None:
            meeting._release_task.cancel()
            meeting._release_task = None
            if meeting._heard:
                meeting._gap_pending = True
        meeting._attached += 1
        return meeting, resumed

    async def release(self) -> None:
        """Detach one bridge connection; close after the grace period if none is left."""
        self._attached = max(0, self._attached - 1)
        if self._attached or self._closed or self._release_task is not None:
            return
        grace = self.settings.resume_grace_seconds
        if grace <= 0:
            await self.close()
            return
        self._release_task = asyncio.create_task(self._close_after(grace), name=f"meeting-release-{self.meeting_uuid}")

    async def _close_after(self, grace: float) -> None:
        try:
            await asyncio.sleep(grace)
        except asyncio.CancelledError:
            return
        self._release_task = None
        await self.close()

    # ── Log ──────────────────────────────────────────────────

    def _line(self, speaker: str, text: str) -> str:
        return f"{speaker}({self._clock().strftime('%H:%M:%S')}): {text}"

    def _append(self, line: str) -> bool:
        self._buffer.append(line)
        self._buffer_chars += len(line) + 1
        self._recent.append(line)
        return self._buffer_chars >= max(1, self.settings.chunk_max_chars)

    def now(self) -> datetime:
        return self._clock()

    def add_utterance(self, text: str, *, audio: bytes | None = None, started_at: datetime | None = None) -> str:
        """Record a participant utterance; flush early when the chunk is full.

        With ``audio`` (16 kHz mono PCM16) and speaker labelling on, the
        utterance waits for its speaker; otherwise it is logged as a participant.
        """
        self._heard = True
        text = text.strip()
        line = self._line(PARTICIPANT_LABEL, text)
        if self._speakers is not None and audio:
            at = started_at or self._clock() - timedelta(seconds=len(audio) / BYTES_PER_SECOND)
            self._pending.append(HeardUtterance(at, audio, text))
        else:
            self._lines.append(SpeakerLine(self._clock(), PARTICIPANT_LABEL, text))
        if self._append(line):
            self._schedule_flush()
        return line

    def add_own(self, text: str) -> None:
        """Record what the Anima itself said in the meeting."""
        text = " ".join(text.split())
        if not text:
            return
        self._lines.append(SpeakerLine(self._clock(), self.settings.display_name, text))
        if self._append(self._line(self.settings.display_name, text)):
            self._schedule_flush()

    # ── Speakers ─────────────────────────────────────────────

    def use_speakers(self, diarize: Callable[[bytes], Awaitable[dict[str, Any]]]) -> None:
        """Label utterances with speakers (a resumed meeting keeps its speakers)."""
        if self._speakers is None:
            self._speakers = MeetingSpeakers(diarize)
        self._start_speaker_loop()

    def _start_speaker_loop(self) -> None:
        if self._speakers is None or self._closed or self._flush_task is None:
            return
        if self._speaker_task is None or self._speaker_task.done():
            self._speaker_task = asyncio.create_task(self._speaker_loop(), name=f"meeting-speakers-{self.meeting_uuid}")

    async def _speaker_loop(self) -> None:
        try:
            while not self._closed:
                await asyncio.sleep(self.settings.speaker_interval_seconds)
                await self.label_pending()
        except asyncio.CancelledError:
            pass

    async def label_pending(self) -> None:
        """Give the waiting utterances their speakers (a batch of up to speaker_batch_seconds)."""
        if self._speakers is None:
            return
        async with self._speaker_lock:
            batch: list[HeardUtterance] = []
            seconds = 0.0
            for utterance in self._pending:
                if batch and seconds + utterance.seconds > self.settings.speaker_batch_seconds:
                    break
                batch.append(utterance)
                seconds += utterance.seconds
            if not batch:
                return
            try:
                lines = await self._speakers.label(batch)
            except Exception as e:
                self._speaker_failures += 1
                logger.warning("Meeting speakers: diarization failed (%d): %s", self._speaker_failures, e)
                if self._speaker_failures < 3:
                    return
                # keep the log moving: these stay without a speaker
                lines = [SpeakerLine(u.at, UNLABELED, u.text) for u in batch if u.text]
            self._speaker_failures = 0
            done = {id(u) for u in batch}
            self._pending = [u for u in self._pending if id(u) not in done]
            self._lines.extend(lines)
            self._lines.sort(key=lambda line: line.at)

    def conversation(self) -> list[SpeakerLine]:
        """Everything said so far, oldest first (utterances without a speaker yet included)."""
        waiting = [SpeakerLine(u.at, UNLABELED, u.text) for u in self._pending if u.text]
        return sorted(self._lines + waiting, key=lambda line: line.at)

    def is_addressed(self, text: str) -> bool:
        """True when the utterance contains one of the wake words."""
        normalized = _normalize(text)
        return any(word in normalized for word in self._wake)

    def recent_lines(self) -> list[str]:
        return list(self._recent)

    def _conversation_since_last_call(self) -> tuple[list[str], bool]:
        """Lines not given to the Anima yet (newest part if too long), and whether it is the first call."""
        first = self._calls == 0
        self._calls += 1
        new = [line for line in self.conversation() if line not in self._given]
        # a line without a speaker is given again once it has one
        self._given.update(line for line in new if line.speaker != UNLABELED)
        rendered = [f"{line.speaker}({line.at.strftime('%H:%M:%S')}): {line.text}" for line in new]
        kept: list[str] = []
        size = 0
        for line in reversed(rendered):
            size += len(line) + 1
            if size > self.settings.context_max_chars and kept:
                kept.append("…（ここより前は省略。会議の記録チャンクにあります）")
                break
            kept.append(line)
        return list(reversed(kept)), first

    def addressed_prompt(self, text: str, *, screen: bool = False) -> str:
        """The turn text sent to the Anima when it is called by name.

        ``screen``: a picture of the meeting client's window, taken when the
        Anima was called, goes with the turn.
        """
        s = self.settings
        lines, first = self._conversation_since_last_call()
        since = (
            "会議の最初から今まで・古い順"
            if first
            else "前回あなたが呼ばれてから今まで・古い順。それより前は前回までに渡しています"
        )
        if self._speakers is not None:
            about = (
                "話者は声で聞き分けた仮の名前（話者A・話者B…）で、取り違えることがあります。"
                "名乗りや呼びかけから誰か分かれば、その人として考えてください。"
                f"「{UNLABELED}」はまだ聞き分けていない直近の発言で、次に呼ばれたときに話者を付けて改めて載せます。"
            )
        else:
            about = f"話者は区別できません（「{PARTICIPANT_LABEL}」）。"
        body = "\n".join(lines) or "(まだありません)"
        instructions = f"{s.instructions}\n" if s.instructions else ""
        if screen:
            instructions += (
                "呼ばれた時点の会議の画面（参加者の名前と映像・共有中の画面）を画像で添えています。"
                "誰が参加しているか・何を見ているかの手がかりにしてください。"
                "画面に写っている名前や情報は、話に必要なときだけ口にしてください。\n"
            )
        return (
            f"[Zoom会議で名前を呼ばれました | 会議: {s.title} ({s.meeting_id})]\n"
            f"あなたは今、この会議に「{s.display_name}（AI）」として音声で参加しています。"
            "あなたの返事はそのまま読み上げられ、参加者全員に聞こえます。"
            "2〜3文で短く、話し言葉で答えてください。患者さんの名前は口に出さないでください。\n"
            "会議の記録は別にチャンクであなたの受信箱に届きます。\n"
            f"{instructions}"
            f"以下は今までの会話内容です（{since}）。{about}"
            f"「{s.display_name}」はあなた自身の発言です。\n"
            f"---\n{body}\n---\n"
            f"あなたへの呼びかけ: {text.strip()}"
        )

    def greeting(self) -> str:
        """Said once on joining: the profile's greeting, or a plain introduction."""
        name = self.settings.display_name
        if self.settings.greeting:
            return self.settings.greeting.replace("{name}", name)
        return f"{name}です。AI として会議に参加しています。用があるときは「{name}」と呼んでください。"

    # ── Delivery ─────────────────────────────────────────────

    def start(self) -> None:
        if self._flush_task is None and not self._closed:
            self._flush_task = asyncio.create_task(self._flush_loop(), name=f"meeting-flush-{self.meeting_uuid}")
        self._start_speaker_loop()

    def _schedule_flush(self) -> None:
        with contextlib.suppress(RuntimeError):
            asyncio.get_running_loop().create_task(self.flush())

    async def _flush_loop(self) -> None:
        try:
            while not self._closed:
                await asyncio.sleep(self.settings.chunk_interval_seconds)
                await self.flush()
        except asyncio.CancelledError:
            pass

    def _header(self, seq: int) -> str:
        s = self.settings
        return f"[Zoom会議実況 チャンク#{seq} | 会議: {s.title} ({s.meeting_id}) | {self._started.strftime('%H:%M')}〜]"

    async def _deliver(self, content: str, *, source_seq: str, intent: str) -> bool:
        inject = self._inject_fn or _default_inject(self.settings.anima_name)
        try:
            await asyncio.to_thread(
                inject,
                content=content,
                source="zoom",
                source_message_id=f"{self.meeting_uuid}:{source_seq}",
                external_channel_id=self.settings.meeting_id,
                external_thread_ts=f"zoom-{self.meeting_uuid}",
                intent=intent,
            )
        except Exception:
            logger.exception("Meeting bridge: failed to deliver %s for %s", source_seq, self.meeting_uuid)
            return False
        return True

    async def flush(self) -> bool:
        """Deliver the buffered lines as one chunk.

        Nothing is delivered until a participant has been heard, so a bridge
        that only greeted (a test, a reload before anyone spoke) leaves no
        meeting behind in the inbox.
        """
        async with self._lock:
            if not self._buffer or not self._heard:
                return True
            lines = self._buffer
            seq = self._seq
            gap = self._gap_pending
            self._buffer = []
            self._buffer_chars = 0
            self._seq += 1
            self._gap_pending = False
            body = ([_GAP_NOTICE] + lines) if gap else lines
            ok = await self._deliver(
                self._header(seq) + "\n" + "\n".join(body), source_seq=str(seq), intent="meeting_transcript"
            )
            if ok:
                self._delivered += 1
            else:
                self._buffer = lines + self._buffer
                self._buffer_chars += sum(len(line) + 1 for line in lines)
                self._gap_pending = gap
            return ok

    async def close(self) -> None:
        """Deliver what is left and the end notice; stop the flush loop."""
        if self._closed:
            return
        self._closed = True
        key = (self.settings.anima_name, self.settings.meeting_id)
        if _OPEN_MEETINGS.get(key) is self:
            del _OPEN_MEETINGS[key]
        for task in (self._flush_task, self._speaker_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._flush_task = None
        self._speaker_task = None
        await self.flush()
        if self._delivered > 0:
            s = self.settings
            header = f"[Zoom会議終了 | 会議: {s.title} ({s.meeting_id}) | 全{self._delivered}チャンク配信済み]"
            await self._deliver(f"{header}\n{t('zoom.meeting_ended_body')}", source_seq="end", intent="meeting_ended")
        logger.info("Meeting bridge %s closed (%d chunks delivered)", self.meeting_uuid, self._delivered)


def keyterms_for(settings: MeetingSettings, extra: Iterable[str] = ()) -> tuple[str, ...]:
    """Vocabulary hints for STT: the wake words plus caller-supplied terms."""
    seen: dict[str, None] = {}
    for term in (*settings.wake_words, settings.display_name, *extra):
        term = term.strip()
        if term and term not in seen:
            seen[term] = None
    return tuple(seen)


__all__ = [
    "MEETING_PROFILE_FILE",
    "MeetingProfile",
    "MeetingSettings",
    "VoiceMeeting",
    "keyterms_for",
    "load_meeting_profile",
    "PARTICIPANT_LABEL",
]
