# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Japanese-aware sentence splitting for streaming TTS."""

from __future__ import annotations

import re

# ── Split pattern ──────────────────────────────────────────────

# (?!--): don't split after the "!" of "<!--" so emotion-tag HTML comments
# stay in one piece for sanitize_for_tts to strip.
_SPLIT_PATTERN = re.compile(r"(?<=[。！？\!\?\n])(?!--)")
_COMMENT_OPEN = "<!--"


def _splittable_end(buffer: str) -> int:
    """Where a streamed buffer may be split: before an HTML comment that is not closed yet.

    A delta can end inside the emotion tag (``…<!`` then ``-- emotion: … -->``):
    splitting there would send the tag's tail to TTS as a sentence.
    """
    start = buffer.find(_COMMENT_OPEN)
    while start != -1:
        close = buffer.find("-->", start + len(_COMMENT_OPEN))
        if close == -1:
            return start
        start = buffer.find(_COMMENT_OPEN, close + 3)
    for size in (3, 2, 1):  # "<!-", "<!", "<" may begin one
        if buffer.endswith(_COMMENT_OPEN[:size]):
            return len(buffer) - size
    return len(buffer)


# ── Batch splitter ──────────────────────────────────────────────


def split_sentences(text: str) -> list[str]:
    """Split text into sentences at Japanese/English punctuation.

    Args:
        text: Input text.

    Returns:
        List of non-empty sentence strings.
    """
    parts = _SPLIT_PATTERN.split(text)
    return [p.strip() for p in parts if p.strip()]


# ── Streaming splitter ──────────────────────────────────────────


class StreamingSentenceSplitter:
    """Accumulate text_delta chunks and yield complete sentences."""

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, text: str) -> list[str]:
        """Feed text chunk, return list of complete sentences (may be empty).

        Args:
            text: Incoming text delta.

        Returns:
            List of complete sentences extracted so far.
        """
        self._buffer += text
        sentences: list[str] = []
        while True:
            match = _SPLIT_PATTERN.search(self._buffer, 0, _splittable_end(self._buffer))
            if match:
                sentence = self._buffer[: match.end()].strip()
                self._buffer = self._buffer[match.end() :]
                if sentence:
                    sentences.append(sentence)
            else:
                break
        return sentences

    def flush(self) -> str | None:
        """Flush remaining buffer as final sentence.

        Returns:
            Remaining text as sentence, or None if buffer empty.
        """
        remaining = self._buffer.strip()
        self._buffer = ""
        return remaining or None
