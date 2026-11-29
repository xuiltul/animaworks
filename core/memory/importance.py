from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Recognition of the ``[IMPORTANT]`` memory tag.

A chunk counts as important only when it belongs to ``knowledge/`` or
``procedures/`` and either its file frontmatter says
``importance: important`` or a line (outside fenced code) starts with
``[IMPORTANT]`` (optionally after Markdown heading marks).  Mentions inside
prose, quotes, code examples and episodes are ordinary text.
"""

import re
from collections.abc import Mapping
from typing import Any

IMPORTANT_MEMORY_TYPES: frozenset[str] = frozenset({"knowledge", "procedures"})

_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_TAG_LINE_RE = re.compile(r"^\s*(?:#{1,6}\s+)?\[IMPORTANT\]")


def is_important_chunk(content: str, frontmatter: Mapping[str, Any] | None, memory_type: str) -> bool:
    """Return whether a memory chunk carries the ``[IMPORTANT]`` tag."""
    if memory_type not in IMPORTANT_MEMORY_TYPES:
        return False
    if str((frontmatter or {}).get("importance") or "").strip().lower() == "important":
        return True
    fence_char = ""
    for line in (content or "").splitlines():
        fence = _FENCE_RE.match(line)
        if fence:
            char = fence.group(1)[0]
            if not fence_char:
                fence_char = char
            elif char == fence_char:
                fence_char = ""
            continue
        if not fence_char and _TAG_LINE_RE.match(line):
            return True
    return False
