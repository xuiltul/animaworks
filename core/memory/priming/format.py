from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.

"""Format priming result as Markdown section for system prompt injection."""

from core.i18n import t
from core.memory.priming.result import PrimingResult


def _wrap(source: str, content: str, *, trust: str = "mixed", **kwargs) -> str:
    """Wrap one channel's content verbatim in a ``<priming>`` boundary."""
    # Imported lazily to avoid a circular import during module load.
    from core.trust import wrap_priming

    if not content:
        return ""
    return wrap_priming(source, content, trust=trust, **kwargs)


def format_priming_section(result: PrimingResult, sender_name: str = "human") -> str:
    """Format priming result as a Markdown section for system prompt injection.

    Each non-empty channel is wrapped in ``<priming source=... trust=...>``
    unchanged.

    Args:
        result: The priming result to format
        sender_name: Name of the message sender

    Returns:
        Formatted markdown section, or empty string if no memories primed
    """
    content_fields = (
        result.sender_profile,
        result.pending_tasks,
        result.recent_outbound,
    )
    if result.is_empty() or not any(value.strip() for value in content_fields):
        return ""

    parts: list[str] = []
    parts.append(t("priming.section_title"))
    parts.append("")
    parts.append(t("priming.section_intro"))
    parts.append("")

    if result.sender_profile.strip():
        parts.append(t("priming.about_sender", sender_name=sender_name))
        parts.append("")
        parts.append(_wrap("sender_profile", result.sender_profile, trust="medium"))
        parts.append("")

    if result.pending_tasks.strip():
        parts.append(t("priming.pending_tasks_header"))
        parts.append("")
        parts.append(_wrap("pending_tasks", result.pending_tasks, trust="medium"))
        parts.append("")

    if result.recent_outbound.strip():
        parts.append(_wrap("recent_outbound", result.recent_outbound, trust="trusted"))
        parts.append("")

    return "\n".join(parts)
