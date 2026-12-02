from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Speaker labels for a meeting bridge's mixed audio (ElevenLabs diarization).

The bridge hears one mixed stream. Each utterance is transcribed on its own (to
catch the wake word quickly); every so often the utterances heard since are
diarized together. Diarization labels (``speaker_0`` …) only mean something
inside one request, so every request starts with a few seconds of each speaker
already known (their reference clip): the label a reference lands in is that
speaker. A label with no reference is a new speaker (話者A, 話者B, …), and a
clip of their voice becomes their reference for the next requests.

Labels are a guess from the voice: two people can be merged, one person split.
"""

import base64
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
BYTES_PER_SECOND = SAMPLE_RATE * 2  # mono PCM16
LABEL_PREFIX = "話者"
UNLABELED = "話者未確定"


@dataclass
class HeardUtterance:
    """One utterance as the bridge heard it, before speakers are known."""

    at: datetime  # when it started
    pcm: bytes  # 16 kHz mono PCM16
    text: str  # its own (per-utterance) transcript

    @property
    def seconds(self) -> float:
        return len(self.pcm) / BYTES_PER_SECOND


@dataclass(frozen=True)
class SpeakerLine:
    at: datetime
    speaker: str
    text: str


def _label(index: int) -> str:
    return f"{LABEL_PREFIX}{chr(ord('A') + index)}" if index < 26 else f"{LABEL_PREFIX}{index + 1}"


def _silence(seconds: float) -> bytes:
    return b"\x00\x00" * int(SAMPLE_RATE * seconds)


def _even(pcm: bytes) -> bytes:
    return pcm[: len(pcm) - len(pcm) % 2]


@dataclass
class _Span:
    start: float
    end: float
    words: list[dict[str, Any]] = field(default_factory=list)


class MeetingSpeakers:
    """Keeps speaker labels stable across diarization requests of one meeting."""

    def __init__(
        self,
        diarize: Callable[[bytes], Awaitable[dict[str, Any]]],
        *,
        ref_seconds: float = 6.0,
        min_ref_seconds: float = 1.2,
        max_refs: int = 10,
        gap_seconds: float = 0.8,
    ) -> None:
        self._diarize = diarize
        self._ref_seconds = ref_seconds
        self._min_ref_seconds = min_ref_seconds
        self._max_refs = max_refs
        self._gap = gap_seconds
        self._refs: dict[str, bytes] = {}
        self._count = 0
        # goes up whenever the labels or the reference clips change (the meeting saves them then)
        self.version = 0

    def export_state(self) -> dict[str, Any]:
        """The known voices, to continue the same labels after a restart."""
        return {
            "count": self._count,
            "refs": {name: base64.b64encode(pcm).decode() for name, pcm in self._refs.items()},
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        try:
            refs = {
                str(name): base64.b64decode(clip, validate=True) for name, clip in (state.get("refs") or {}).items()
            }
            count = int(state.get("count") or len(refs))
        except (ValueError, TypeError, AttributeError) as e:
            logger.warning("Meeting speakers: saved voices unreadable: %s", e)
            return
        self._refs, self._count = refs, max(count, len(refs))

    @property
    def known(self) -> list[str]:
        return list(self._refs)

    def _new_label(self) -> str:
        label = _label(self._count)
        self._count += 1
        self.version += 1
        return label

    async def label(self, utterances: list[HeardUtterance]) -> list[SpeakerLine]:
        """Diarize ``utterances`` (in order) and return their lines with speakers.

        Raises whatever the diarize call raises; the caller keeps the utterances
        and tries again later.
        """
        if not utterances:
            return []
        audio = bytearray()
        refs: list[tuple[_Span, str]] = []
        for name, clip in self._refs.items():
            start = len(audio) / BYTES_PER_SECOND
            audio += clip
            refs.append((_Span(start, len(audio) / BYTES_PER_SECOND), name))
            audio += _silence(self._gap)
        spans: list[_Span] = []
        for utterance in utterances:
            start = len(audio) / BYTES_PER_SECOND
            audio += _even(utterance.pcm)
            spans.append(_Span(start, len(audio) / BYTES_PER_SECOND))
            audio += _silence(self._gap)

        result = await self._diarize(bytes(audio))
        for word in result.get("words") or []:
            if word.get("start") is None or word.get("end") is None:
                continue
            mid = (float(word["start"]) + float(word["end"])) / 2
            for span in [s for s, _ in refs] + spans:
                if span.start <= mid < span.end + self._gap / 2:
                    span.words.append(word)
                    break

        mapping = self._map_references(refs)
        lines: list[SpeakerLine] = []
        runs: dict[str, list[tuple[float, int, float, float]]] = {}
        for index, (utterance, span) in enumerate(zip(utterances, spans, strict=True)):
            words = [w for w in span.words if w.get("type", "word") in ("word", "spacing")]
            if not any(w.get("type", "word") == "word" for w in words):
                # nothing came back for it: keep the utterance's own transcript
                if utterance.text.strip():
                    lines.append(SpeakerLine(utterance.at, UNLABELED, utterance.text.strip()))
                continue
            for speaker_id, group in _groups(words):
                if speaker_id not in mapping:
                    mapping[speaker_id] = self._new_label()
                name = mapping[speaker_id]
                text = "".join(str(w.get("text") or "") for w in group).strip()
                spoken = [w for w in group if w.get("type", "word") == "word"]
                if not text or not spoken:
                    continue
                first, last = float(spoken[0]["start"]), float(spoken[-1]["end"])
                lines.append(SpeakerLine(utterance.at + timedelta(seconds=max(0.0, first - span.start)), name, text))
                runs.setdefault(name, []).append((last - first, index, first - span.start, last - span.start))
        self._update_refs(utterances, runs)
        return lines

    def _map_references(self, refs: list[tuple[_Span, str]]) -> dict[str, str]:
        """Local speaker id -> known name, by how long each was heard in each reference."""
        votes: list[tuple[float, str, str]] = []
        for span, name in refs:
            seconds: dict[str, float] = {}
            for word in span.words:
                if word.get("type", "word") != "word" or not word.get("speaker_id"):
                    continue
                sid = str(word["speaker_id"])
                seconds[sid] = seconds.get(sid, 0.0) + float(word["end"]) - float(word["start"])
            votes += [(secs, sid, name) for sid, secs in seconds.items()]
        mapping: dict[str, str] = {}
        used: set[str] = set()
        for _secs, sid, name in sorted(votes, reverse=True):
            if sid in mapping or name in used:
                continue
            mapping[sid] = name
            used.add(name)
        return mapping

    def _update_refs(
        self, utterances: list[HeardUtterance], runs: dict[str, list[tuple[float, int, float, float]]]
    ) -> None:
        """Keep (or lengthen) one clean clip of each speaker's voice."""
        for name, found in runs.items():
            length, index, start, end = max(found)
            if length < self._min_ref_seconds:
                continue
            have = self._refs.get(name)
            if have is not None and len(have) / BYTES_PER_SECOND >= min(length, self._ref_seconds):
                continue
            if have is None and len(self._refs) >= self._max_refs:
                continue
            pcm = utterances[index].pcm
            a = max(0, int((start - 0.1) * SAMPLE_RATE)) * 2
            b = min(len(pcm), int((min(end, start + self._ref_seconds) + 0.1) * SAMPLE_RATE) * 2)
            if b - a >= int(self._min_ref_seconds * BYTES_PER_SECOND):
                self._refs[name] = pcm[a:b]
                self.version += 1


def _groups(words: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    """Consecutive words of one speaker (spacing goes with the word before it)."""
    groups: list[tuple[str, list[dict[str, Any]]]] = []
    for word in words:
        sid = str(word.get("speaker_id") or "")
        if word.get("type", "word") == "spacing" or not sid:
            if groups:
                groups[-1][1].append(word)
            continue
        if groups and groups[-1][0] == sid:
            groups[-1][1].append(word)
        else:
            groups.append((sid, [word]))
    return groups


__all__ = ["HeardUtterance", "LABEL_PREFIX", "MeetingSpeakers", "SpeakerLine", "UNLABELED"]
