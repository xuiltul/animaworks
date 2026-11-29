from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Detect truncation markers in content that is about to be written.

Tool results that were cut short end with a marker (the 50KB output cap, the
paged ``read_memory_file`` footer, the old 2000-line cap, the web_fetch cap).
Content that still carries one of those markers is a partial copy of a file;
writing it back silently drops the rest of the file.
"""

from functools import lru_cache

# i18n keys whose text (up to the first placeholder) marks a cut-off read.
_MARKER_STRING_KEYS: tuple[str, ...] = (
    "handler.output_truncated",
    "handler.memory_read_page",
    "handler.memory_read_page_end",
)

# Hardcoded markers, including ones older runtimes wrote into files.
_LITERAL_MARKERS: tuple[str, ...] = (
    "[Truncated: showing ",
    "[Truncated — content exceeded",
)

_MIN_MARKER_LENGTH = 8


@lru_cache(maxsize=1)
def truncation_markers() -> tuple[str, ...]:
    """Return every truncation marker prefix, for every language."""
    from core.i18n import _STRINGS

    markers: list[str] = []
    for key in _MARKER_STRING_KEYS:
        for value in _STRINGS.get(key, {}).values():
            prefix = value.split("{", 1)[0]
            if len(prefix) >= _MIN_MARKER_LENGTH and prefix not in markers:
                markers.append(prefix)
    for literal in _LITERAL_MARKERS:
        if literal not in markers:
            markers.append(literal)
    return tuple(markers)


def find_truncation_marker(text: object) -> str | None:
    """Return the first truncation marker found in *text*, or ``None``."""
    if not isinstance(text, str) or not text:
        return None
    for marker in truncation_markers():
        if marker in text:
            return marker
    return None


def truncation_marker_message(marker: str) -> str:
    """Return the model-facing reason for a refused write."""
    from core.i18n import t

    return t("handler.truncation_marker_rejected", marker=marker.strip())


def truncation_marker_error(text: object) -> str | None:
    """Return a structured tool error when *text* carries a truncation marker."""
    marker = find_truncation_marker(text)
    if marker is None:
        return None
    from core.tooling.handler_base import _error_result

    return _error_result("TruncatedContent", truncation_marker_message(marker))


__all__ = [
    "find_truncation_marker",
    "truncation_marker_error",
    "truncation_marker_message",
    "truncation_markers",
]
