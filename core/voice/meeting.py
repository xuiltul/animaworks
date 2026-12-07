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
With a ``state_dir`` the log is also kept on disk, so a server restart in the
middle of a meeting continues it too (within ``RESTORE_MAX_AGE``).

The bridge page can tell who is in the meeting (the meeting client's names and
microphone states, :meth:`VoiceMeeting.note_attendees`): a line is given the
name of the only person whose microphone was on, and a voice label (話者A) that
keeps landing on one person takes that person's name. It can also post to the
meeting chat for the Anima (:func:`post_meeting_chat`).
"""

import asyncio
import contextlib
import json
import logging
import os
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
from core.voice.meeting_speakers import (
    BYTES_PER_SECOND,
    LABEL_PREFIX,
    UNLABELED,
    HeardUtterance,
    MeetingSpeakers,
    SpeakerLine,
)

logger = logging.getLogger(__name__)

PARTICIPANT_LABEL = "参加者"
_GAP_NOTICE = "[接続断により一部欠落]"
# said at once when the Anima is called, before it thinks (meeting.json "ack"; "" turns it off)
DEFAULT_ACK = "はい"
# The Anima's whole reply when its name only came up in others' talk: nothing is said.
SILENT_REPLY = "[silent]"
# A wake word followed (after one of these) by a pause or the end is a call: 「さくら、」「さくらさん？」.
_HONORIFICS = ("さん", "ちゃん", "くん", "君", "様", "さま", "san", "chan")
_CALL_MARKS = frozenset("ー~")
CHAT_MAX_CHARS = 1000
CHAT_WAIT_SEC = 15.0
# The board: Markdown the meeting sees through screen sharing (opening the share takes some seconds).
BOARD_MAX_CHARS = 8000
BOARD_WAIT_SEC = 40.0
BOARD_LOG_CHARS = 1000  # how much of a board goes into the meeting's record (and the prompts that quote it)
# The page only says whether it will leave: it leaves once the Anima's voice has finished,
# which is after the turn that asked (and is waiting for this answer) has ended.
LEAVE_WAIT_SEC = 5.0
# a meeting saved on disk is continued only if the bridge comes back within this
RESTORE_MAX_AGE = timedelta(minutes=30)
_SAVE_DELAY_SEC = 2.0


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
    ``wake_exclude``: words that contain a wake word but are not a call, such as
    another person's name (桜井 for さくら / 桜); they are taken out before matching.
    ``tts``: ``{"provider": …, "voice_id": …}`` for the meeting (the bridge may
    not reach the Anima's usual local TTS engine).
    ``look``: the meeting picture (``realistic`` / ``anime``), for the bridge page.
    ``keyterms``: vocabulary hints for speech recognition.
    ``greeting``: said once on joining (``{name}`` is the display name; "" for none).
    ``instructions``: added to every call (how to handle requests in meetings).
    ``ack``: said at once when called, before the Anima thinks (default はい; "" for none).
    """

    display_name: str = ""
    wake_words: tuple[str, ...] = ()
    wake_exclude: tuple[str, ...] = ()
    tts_provider: str = ""
    tts_voice_id: str = ""
    look: str = ""
    keyterms: tuple[str, ...] = ()
    greeting: str | None = None
    instructions: str = ""
    ack: str | None = None

    @classmethod
    def from_dict(cls, data: Any) -> MeetingProfile:
        if not isinstance(data, dict):
            return cls()
        tts = data.get("tts") if isinstance(data.get("tts"), dict) else {}
        return cls(
            display_name=str(data.get("display_name") or "").strip(),
            wake_words=_strings(data.get("wake_words")),
            wake_exclude=_strings(data.get("wake_exclude")),
            tts_provider=str(tts.get("provider") or "").strip(),
            tts_voice_id=str(tts.get("voice_id") or "").strip(),
            look=str(data.get("look") or "").strip(),
            keyterms=_strings(data.get("keyterms")),
            greeting=data["greeting"].strip() if isinstance(data.get("greeting"), str) else None,
            instructions=str(data.get("instructions") or "").strip(),
            ack=data["ack"].strip() if isinstance(data.get("ack"), str) else None,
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
    # None: the plain introduction; "": no greeting
    greeting: str | None = None
    wake_exclude: tuple[str, ...] = ()
    instructions: str = ""
    ack: str = DEFAULT_ACK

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
            title=get("title", t("zoom.bridge_default_title")),
            meeting_id=get("meeting_id", "voice-bridge"),
            wake_words=tuple(words),
            chunk_interval_seconds=min(max(interval, 10.0), 600.0),
            resume_grace_seconds=min(max(grace, 0.0), 600.0),
            greeting=profile.greeting,
            wake_exclude=profile.wake_exclude,
            instructions=profile.instructions,
            ack=DEFAULT_ACK if profile.ack is None else profile.ack,
        )


@dataclass(frozen=True)
class Attendee:
    """Someone in the meeting as the meeting client shows them."""

    name: str
    muted: bool | None  # None: the client did not say


def parse_attendees(entries: Any) -> list[Attendee]:
    """The bridge page's list (``[{"name", "muted"}]``), cleaned; [] when it is not one."""
    if not isinstance(entries, list):
        return []
    found: list[Attendee] = []
    for entry in entries[:200]:
        if not isinstance(entry, dict):
            continue
        name = " ".join(str(entry.get("name") or "").split())[:100]
        muted = entry.get("muted")
        if name:
            found.append(Attendee(name, muted if isinstance(muted, bool) else None))
    return found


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
        state_dir: Path | None = None,
    ) -> None:
        self.settings = settings
        self._inject_fn = inject
        self._clock = clock
        self.meeting_uuid = f"bridge-{uuid.uuid4().hex[:12]}"
        self._started = clock()
        self._wake = tuple(w for w in (_normalize(x) for x in settings.wake_words) if w)
        # longest first, so a longer excluded word is taken out before a shorter one inside it
        self._wake_exclude = tuple(
            sorted({w for w in (_normalize(x) for x in settings.wake_exclude) if w}, key=len, reverse=True)
        )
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
        # who is in the meeting (from the bridge page) and whose microphone was on when
        self._attendees: list[Attendee] = []
        self._mic_log: list[tuple[datetime, tuple[str, ...]]] = []
        self._name_votes: dict[str, dict[str, float]] = {}
        # asks the bridge page something (meeting chat); set by the voice session
        self._page: Callable[[dict[str, Any], float], Awaitable[dict[str, Any] | None]] | None = None
        # the bridge page has a board it can share in the meeting (set_page(..., board=True))
        self._board = False
        self._state_dir = Path(state_dir) if state_dir is not None else None
        self._save_handle: asyncio.TimerHandle | None = None
        self._speakers_saved = -1
        self._restored_speakers: dict[str, Any] | None = None

    @classmethod
    def attach(
        cls,
        settings: MeetingSettings,
        *,
        inject: Callable[..., Any] | None = None,
        clock: Callable[[], Any] = now_local,
        state_dir: Path | None = None,
    ) -> tuple[VoiceMeeting, bool]:
        """Join the open meeting with this id, or open a new one.

        Returns ``(meeting, resumed)``. Each attach is paired with one
        :meth:`release`. With ``state_dir``, a meeting this server was attending
        before it restarted is continued from disk.
        """
        key = (settings.anima_name, settings.meeting_id)
        meeting = _OPEN_MEETINGS.get(key)
        resumed = meeting is not None and not meeting._closed
        if not resumed and state_dir is not None:
            meeting = cls._restore(settings, Path(state_dir), inject=inject, clock=clock)
            resumed = meeting is not None
        if not resumed:
            meeting = cls(settings, inject=inject, clock=clock, state_dir=state_dir)
        if meeting is not _OPEN_MEETINGS.get(key):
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

    async def suspend(self) -> None:
        """Server shutdown: stop here and keep the meeting on disk, so the restarted server continues it.

        Without a state directory there is nothing to continue from: the meeting is closed instead.
        """
        if self._closed:
            return
        if self._state_dir is None:
            await self.close()
            return
        for task in (self._release_task, self._flush_task, self._speaker_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._release_task = self._flush_task = self._speaker_task = None
        if self._save_handle is not None:
            self._save_handle.cancel()
            self._save_handle = None
        self.save()
        self._closed = True
        key = (self.settings.anima_name, self.settings.meeting_id)
        if _OPEN_MEETINGS.get(key) is self:
            del _OPEN_MEETINGS[key]
        logger.info("Meeting bridge %s kept for the restarted server", self.meeting_uuid)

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
        at = started_at or self._clock() - timedelta(seconds=len(audio or b"") / BYTES_PER_SECOND)
        # the inbox chunk names the speaker when only one microphone was on
        line = self._line(self._only_speaker(at) or PARTICIPANT_LABEL, text)
        if self._speakers is not None and audio:
            self._pending.append(HeardUtterance(at, audio, text))
        else:
            self._lines.append(SpeakerLine(self._clock(), PARTICIPANT_LABEL, text))
        if self._append(line):
            self._schedule_flush()
        self._mark_dirty()
        return line

    def add_own(self, text: str, *, chat: bool = False, board: bool = False) -> None:
        """Record what the Anima itself said in the meeting (``chat``: wrote in the meeting chat, ``board``: on the board)."""
        text = " ".join(text.split())
        if not text:
            return
        if chat:
            text = f"[チャットに書き込み] {text}"
        elif board:
            text = f"[ボードに記載] {text}"
        self._lines.append(SpeakerLine(self._clock(), self.settings.display_name, text))
        if self._append(self._line(self.settings.display_name, text)):
            self._schedule_flush()
        self._mark_dirty()

    # ── Attendees ────────────────────────────────────────────

    def is_self_name(self, name: str) -> bool:
        """The Anima's own entry in the meeting client ("さくら（AI）")."""
        n, me = _normalize(name), _normalize(self.settings.display_name)
        return bool(me) and (n == me or (n.startswith(me) and "ai" in n[len(me) :]))

    def note_attendees(self, attendees: list[Attendee]) -> None:
        """Who is in the meeting now, and whose microphone is on (from the bridge page)."""
        self._attendees = list(attendees)
        could_speak = tuple(sorted(a.name for a in attendees if not self.is_self_name(a.name) and a.muted is not True))
        if not self._mic_log or self._mic_log[-1][1] != could_speak:
            self._mic_log.append((self._clock(), could_speak))
            del self._mic_log[:-2000]

    def _only_speaker(self, at: datetime) -> str | None:
        """The one person whose microphone was on around ``at``; None when several, none or unknown."""
        if not self._mic_log:
            return None
        start, end = at - timedelta(seconds=1), at + timedelta(seconds=2)
        names: set[str] = set()
        before: tuple[str, ...] | None = None
        for when, could in self._mic_log:
            if when <= start:
                before = could
            elif when <= end:
                names.update(could)
            else:
                break
        if before is not None:
            names.update(before)
        return next(iter(names)) if len(names) == 1 else None

    def _vote_names(self, lines: list[SpeakerLine]) -> None:
        """A voice label heard while only one microphone was on counts toward that person."""
        for line in lines:
            if not line.speaker.startswith(LABEL_PREFIX) or line.speaker == UNLABELED:
                continue
            name = self._only_speaker(line.at)
            if name:
                votes = self._name_votes.setdefault(line.speaker, {})
                votes[name] = votes.get(name, 0.0) + len(line.text)

    def _name_of(self, label: str) -> str | None:
        votes = self._name_votes.get(label)
        if not votes:
            return None
        name, weight = max(votes.items(), key=lambda kv: kv[1])
        return name if weight >= 6 and weight >= 0.7 * sum(votes.values()) else None

    def _who(self, line: SpeakerLine) -> str:
        """How a line's speaker is shown to the Anima: a name when known, else the voice label."""
        if line.speaker == self.settings.display_name:
            return line.speaker
        return self._name_of(line.speaker) or self._only_speaker(line.at) or line.speaker

    def _attendee_note(self) -> str:
        if not self._attendees:
            return ""
        shown = []
        for a in self._attendees:
            if self.is_self_name(a.name):
                shown.append(t("zoom.bridge_attendee_self", name=a.name))
            else:
                mic = t(
                    "zoom.bridge_mic_unknown"
                    if a.muted is None
                    else "zoom.bridge_mic_off"
                    if a.muted
                    else "zoom.bridge_mic_on"
                )
                shown.append(t("zoom.bridge_attendee", name=a.name, mic=mic))
        return t("zoom.bridge_attendees", names=t("zoom.bridge_attendee_separator").join(shown))

    # ── Meeting chat ─────────────────────────────────────────

    def set_page(
        self, ask: Callable[[dict[str, Any], float], Awaitable[dict[str, Any] | None]] | None, *, board: bool = False
    ) -> None:
        """How to ask the bridge page something (None: the page cannot reach the meeting client).

        ``board``: the page can also show a board in the meeting by screen sharing.
        """
        self._page = ask
        self._board = board and ask is not None

    async def show_board(self, text: str) -> dict[str, Any]:
        """Put ``text`` (Markdown) on the board everyone in the meeting sees; "" takes the board down.

        ``ok``: the board shows it and is shared (or, for "", is cleared); ``shared``: the screen share is on.
        """
        text = text.strip()
        if len(text) > BOARD_MAX_CHARS:
            return {"ok": False, "shared": False, "error": f"too long (at most {BOARD_MAX_CHARS} characters)"}
        if self._page is None or not self._board:
            return {"ok": False, "shared": False, "error": "this meeting has no board"}
        answer = await self._page({"type": "meeting_board", "text": text}, BOARD_WAIT_SEC)
        if answer is None:
            return {"ok": False, "shared": False, "error": "no answer from the meeting page"}
        result: dict[str, Any] = {"ok": answer.get("ok") is True, "shared": answer.get("shared") is True}
        if answer.get("error"):
            result["error"] = str(answer["error"])
        if result["ok"] and text:
            self.add_own(text if len(text) <= BOARD_LOG_CHARS else text[:BOARD_LOG_CHARS] + "…", board=True)
        return result

    async def post_chat(self, text: str) -> dict[str, Any]:
        """Write ``text`` in the meeting chat through the bridge page."""
        text = text.strip()
        if not text:
            return {"posted": False, "error": "empty text"}
        if len(text) > CHAT_MAX_CHARS:
            return {"posted": False, "error": f"too long (at most {CHAT_MAX_CHARS} characters)"}
        if self._page is None:
            return {"posted": False, "error": "the meeting page cannot reach the meeting chat"}
        answer = await self._page({"type": "meeting_chat", "text": text}, CHAT_WAIT_SEC)
        if answer is None:
            return {"posted": False, "error": "no answer from the meeting page"}
        if answer.get("posted") is True:
            self.add_own(text, chat=True)
            return {"posted": True}
        return {"posted": False, "error": str(answer.get("error") or "not posted")}

    async def request_leave(self) -> dict[str, Any]:
        """Ask the bridge page to leave the meeting once the Anima has finished speaking.

        Answers at once whether the page will (``{"leaving": True}``); the page
        reports the actual leave with ``meeting_left``, which ends the meeting.
        """
        if self._closed:
            return {"leaving": False, "error": "not in a meeting"}
        if self._page is None:
            return {"leaving": False, "error": "the meeting page cannot leave the meeting"}
        answer = await self._page({"type": "meeting_leave"}, LEAVE_WAIT_SEC)
        if answer is None:
            return {"leaving": False, "error": "no answer from the meeting page"}
        if answer.get("leaving") is True:
            logger.info("Meeting bridge %s: the Anima leaves the meeting", self.meeting_uuid)
            return {"leaving": True}
        return {"leaving": False, "error": str(answer.get("error") or "the meeting page will not leave")}

    # ── Speakers ─────────────────────────────────────────────

    def use_speakers(self, diarize: Callable[[bytes], Awaitable[dict[str, Any]]]) -> None:
        """Label utterances with speakers (a resumed meeting keeps its speakers)."""
        if self._speakers is None:
            self._speakers = MeetingSpeakers(diarize)
            saved = self._restored_speakers
            if saved:
                self._speakers.restore_state(saved)
                self._speakers_saved = self._speakers.version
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
            self._vote_names(lines)
            self._mark_dirty()

    def conversation(self) -> list[SpeakerLine]:
        """Everything said so far, oldest first (utterances without a speaker yet included)."""
        waiting = [SpeakerLine(u.at, UNLABELED, u.text) for u in self._pending if u.text]
        return sorted(self._lines + waiting, key=lambda line: line.at)

    def is_addressed(self, text: str) -> bool:
        """True when the utterance contains one of the wake words (outside the excluded words)."""
        normalized = _normalize(text)
        for word in self._wake_exclude:
            normalized = normalized.replace(word, "\0")
        return any(word in normalized for word in self._wake)

    def is_called(self, text: str) -> bool:
        """True when a wake word calls the Anima: followed by a pause mark or the end, not by more words.

        「さくら、自己紹介して」「さくらさん？」 call it; 「サクラちゃんが参加してますね」
        「サクラに指示して」 only talk about it. The Anima is asked either way (it may stay
        silent); a call also gets the short acknowledgement at once.
        """
        folded = unicodedata.normalize("NFKC", text).casefold().rstrip()
        for word in self._wake_exclude:
            folded = folded.replace(word, "\0")
        for word in self._wake:
            start = folded.find(word)
            while start >= 0:
                rest = folded[start + len(word) :]
                for honorific in _HONORIFICS:
                    if rest.startswith(honorific):
                        rest = rest[len(honorific) :]
                        break
                if not rest or rest[0] in _CALL_MARKS or unicodedata.category(rest[0])[0] == "P":
                    return True
                start = folded.find(word, start + 1)
        return False

    def recent_lines(self) -> list[str]:
        return list(self._recent)

    def _conversation_since_last_call(self) -> tuple[list[str], bool]:
        """Lines not given to the Anima yet (newest part if too long), and whether it is the first call."""
        first = self._calls == 0
        self._calls += 1
        new = [line for line in self.conversation() if line not in self._given]
        # a line without a speaker is given again once it has one
        self._given.update(line for line in new if line.speaker != UNLABELED)
        self._mark_dirty()
        rendered = [f"{self._who(line)}({line.at.strftime('%H:%M:%S')}): {line.text}" for line in new]
        kept: list[str] = []
        size = 0
        for line in reversed(rendered):
            size += len(line) + 1
            if size > self.settings.context_max_chars and kept:
                kept.append(t("zoom.bridge_omitted"))
                break
            kept.append(line)
        return list(reversed(kept)), first

    def addressed_prompt(self, text: str, *, screen: bool = False, acked: bool = False) -> str:
        """The turn text sent to the Anima when its name comes up.

        ``screen``: a picture of the meeting client's window, taken when the
        Anima was called, goes with the turn. ``acked``: the acknowledgement
        has been said for it.
        """
        s = self.settings
        lines, first = self._conversation_since_last_call()
        since = t("zoom.bridge_since_start") if first else t("zoom.bridge_since_last_call")
        named = t("zoom.bridge_named_by_mic")
        if self._speakers is not None:
            about = (named if self._mic_log else "") + t(
                "zoom.bridge_about_voices", prefix=LABEL_PREFIX, unlabeled=UNLABELED
            )
        elif self._mic_log:
            about = named + t("zoom.bridge_about_mic_only", label=PARTICIPANT_LABEL)
        else:
            about = t("zoom.bridge_about_none", label=PARTICIPANT_LABEL)
        body = "\n".join(lines) or t("zoom.bridge_no_lines")
        instructions = f"{s.instructions}\n" if s.instructions else ""
        if acked and s.ack:
            instructions += t("zoom.bridge_ack_given", ack=s.ack) + "\n"
        instructions += t("zoom.bridge_emotion_face") + "\n"
        if self._page is not None:
            from core.platform.env import server_url

            instructions += t("zoom.bridge_chat_and_leave", server=server_url()) + "\n"
            if self._board:
                instructions += t("zoom.bridge_board", server=server_url(), max=BOARD_MAX_CHARS) + "\n"
        if screen:
            instructions += t("zoom.bridge_screen") + "\n"
        attendees = self._attendee_note()
        if attendees:
            instructions += f"{attendees}\n"
        return t(
            "zoom.bridge_addressed",
            title=s.title,
            meeting_id=s.meeting_id,
            name=s.display_name,
            silent=SILENT_REPLY,
            instructions=instructions,
            since=since,
            about=about,
            body=body,
            text=text.strip(),
        )

    def greeting(self) -> str:
        """Said once on joining: the profile's greeting, a plain introduction when it sets none, "" for none."""
        name = self.settings.display_name
        if self.settings.greeting is not None:
            return self.settings.greeting.replace("{name}", name)
        return t("zoom.bridge_greeting", name=name)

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
            attendees = self._attendee_note()
            if attendees:
                body = [attendees, *body]
            ok = await self._deliver(
                self._header(seq) + "\n" + "\n".join(body), source_seq=str(seq), intent="meeting_transcript"
            )
            if ok:
                self._delivered += 1
                self._mark_dirty()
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
        if self._save_handle is not None:
            self._save_handle.cancel()
            self._save_handle = None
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
        self._forget_saved()
        logger.info("Meeting bridge %s closed (%d chunks delivered)", self.meeting_uuid, self._delivered)

    # ── Kept on disk (a server restart continues the meeting) ─

    @staticmethod
    def _state_path(state_dir: Path, settings: MeetingSettings) -> Path:
        key = f"{settings.anima_name}__{settings.meeting_id}"
        return state_dir / ("".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in key) + ".json")

    def _mark_dirty(self) -> None:
        """Save soon (a few seconds' changes go in one write)."""
        if self._state_dir is None or self._closed or self._save_handle is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.save()
            return
        self._save_handle = loop.call_later(_SAVE_DELAY_SEC, self._save_now)

    def _save_now(self) -> None:
        self._save_handle = None
        if not self._closed:
            self.save()

    def save(self) -> None:
        """Write the meeting's state (the log, what was given, the speakers) to its file."""
        if self._state_dir is None:
            return

        def line(item: SpeakerLine) -> list[str]:
            return [item.at.isoformat(), item.speaker, item.text]

        state = {
            "version": 1,
            "saved_at": self._clock().isoformat(),
            "meeting_uuid": self.meeting_uuid,
            "started": self._started.isoformat(),
            "seq": self._seq,
            "delivered": self._delivered,
            "heard": self._heard,
            "calls": self._calls,
            "buffer": self._buffer,
            "lines": [line(item) for item in self._lines],
            "given": [line(item) for item in self._given],
            # their audio is not kept: after a restart they stay without a speaker
            "pending": [[u.at.isoformat(), u.text] for u in self._pending if u.text],
            "name_votes": self._name_votes,
        }
        path = self._state_path(self._state_dir, self.settings)
        try:
            self._state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            _write_private(path, json.dumps(state, ensure_ascii=False))
            if self._speakers is not None and self._speakers.version != self._speakers_saved:
                _write_private(path.with_suffix(".speakers.json"), json.dumps(self._speakers.export_state()))
                self._speakers_saved = self._speakers.version
        except OSError as e:
            logger.warning("Meeting bridge %s: could not save its state: %s", self.meeting_uuid, e)

    def _forget_saved(self) -> None:
        if self._state_dir is None:
            return
        path = self._state_path(self._state_dir, self.settings)
        for item in (path, path.with_suffix(".speakers.json")):
            with contextlib.suppress(OSError):
                item.unlink(missing_ok=True)

    @classmethod
    def _restore(
        cls,
        settings: MeetingSettings,
        state_dir: Path,
        *,
        inject: Callable[..., Any] | None,
        clock: Callable[[], Any],
    ) -> VoiceMeeting | None:
        """The meeting saved for this id, if it was saved recently; an older one is finished off."""
        path = cls._state_path(state_dir, settings)
        if not path.is_file():
            return None
        meeting = cls(settings, inject=inject, clock=clock, state_dir=state_dir)
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            saved_at = datetime.fromisoformat(state["saved_at"])

            def line(item: list[str]) -> SpeakerLine:
                return SpeakerLine(datetime.fromisoformat(item[0]), str(item[1]), str(item[2]))

            meeting.meeting_uuid = str(state["meeting_uuid"])
            meeting._started = datetime.fromisoformat(state["started"])
            meeting._seq = int(state["seq"])
            meeting._delivered = int(state["delivered"])
            meeting._heard = bool(state["heard"])
            meeting._calls = int(state["calls"])
            meeting._buffer = [str(item) for item in state["buffer"]]
            meeting._buffer_chars = sum(len(item) + 1 for item in meeting._buffer)
            meeting._lines = [line(item) for item in state["lines"]]
            meeting._lines += [
                SpeakerLine(datetime.fromisoformat(at), UNLABELED, text) for at, text in state["pending"]
            ]
            meeting._lines.sort(key=lambda item: item.at)
            meeting._given = {line(item) for item in state["given"]}
            meeting._name_votes = {
                str(label): {str(name): float(weight) for name, weight in votes.items()}
                for label, votes in state.get("name_votes", {}).items()
            }
            speakers_path = path.with_suffix(".speakers.json")
            if speakers_path.is_file():
                meeting._restored_speakers = json.loads(speakers_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, KeyError, TypeError) as e:
            logger.warning("Meeting bridge: saved state unreadable (%s): %s", path, e)
            meeting._forget_saved()
            return None
        if clock() - saved_at > RESTORE_MAX_AGE:
            # the server stopped during that meeting and nobody came back: finish it in the inbox
            meeting._forget_saved()
            meeting._state_dir = None
            with contextlib.suppress(RuntimeError):
                asyncio.get_running_loop().create_task(meeting.close())
            logger.info("Meeting bridge %s: saved state too old, closing it", meeting.meeting_uuid)
            return None
        meeting._gap_pending = meeting._heard
        logger.info("Meeting bridge %s: continued from its saved state", meeting.meeting_uuid)
        return meeting


def _write_private(path: Path, text: str) -> None:
    """Write a file only this user can read, replacing the old one in one step."""
    temporary = path.with_name(f"{path.name}.tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    temporary.replace(path)


async def suspend_open_meetings() -> None:
    """Server shutdown: keep every attended meeting for the restarted server instead of ending it.

    A slow shutdown would otherwise outlast the reconnect grace period and end
    the meeting (the Anima would get its end notice in the middle of it).
    """
    for meeting in list(_OPEN_MEETINGS.values()):
        try:
            await meeting.suspend()
        except Exception:
            logger.exception("Meeting bridge %s: could not keep it for the restart", meeting.meeting_uuid)


async def post_meeting_chat(anima_name: str, text: str) -> dict[str, Any]:
    """Write ``text`` in the chat of the meeting the Anima is attending through a bridge."""
    attending = [m for (anima, _), m in _OPEN_MEETINGS.items() if anima == anima_name and not m._closed]
    if not attending:
        return {"posted": False, "error": "not in a meeting"}
    reachable = [m for m in attending if m._page is not None]
    return await (reachable or attending)[-1].post_chat(text)


async def show_meeting_board(anima_name: str, text: str) -> dict[str, Any]:
    """Put ``text`` on the board of the meeting the Anima is attending through a bridge ("" takes it down)."""
    attending = [m for (anima, _), m in _OPEN_MEETINGS.items() if anima == anima_name and not m._closed]
    if not attending:
        return {"ok": False, "shared": False, "error": "not in a meeting"}
    reachable = [m for m in attending if m._page is not None]
    return await (reachable or attending)[-1].show_board(text)


async def leave_meeting(anima_name: str) -> dict[str, Any]:
    """Leave the meeting the Anima is attending through a bridge (after its voice has finished)."""
    attending = [m for (anima, _), m in _OPEN_MEETINGS.items() if anima == anima_name and not m._closed]
    if not attending:
        return {"leaving": False, "error": "not in a meeting"}
    reachable = [m for m in attending if m._page is not None]
    return await (reachable or attending)[-1].request_leave()


def keyterms_for(settings: MeetingSettings, extra: Iterable[str] = ()) -> tuple[str, ...]:
    """Vocabulary hints for STT: the wake words plus caller-supplied terms."""
    seen: dict[str, None] = {}
    for term in (*settings.wake_words, settings.display_name, *extra):
        term = term.strip()
        if term and term not in seen:
            seen[term] = None
    return tuple(seen)


__all__ = [
    "Attendee",
    "DEFAULT_ACK",
    "MEETING_PROFILE_FILE",
    "MeetingProfile",
    "MeetingSettings",
    "SILENT_REPLY",
    "VoiceMeeting",
    "keyterms_for",
    "leave_meeting",
    "load_meeting_profile",
    "parse_attendees",
    "post_meeting_chat",
    "show_meeting_board",
    "suspend_open_meetings",
    "PARTICIPANT_LABEL",
]
