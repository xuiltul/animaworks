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


def event_blocks(result: PrimingResult):
    """Keep source and priority explicit until assembly. Never parse rendered text."""
    from core.trust import wrap_priming

    if result.pending_tasks.strip():
        tasks = wrap_priming("pending_tasks", result.pending_tasks, trust="medium")
        yield "pending_tasks", t("priming.pending_tasks_header") + "\n" + tasks
    if result.recent_outbound.strip():
        yield "recent_outbound", wrap_priming("recent_outbound", result.recent_outbound, trust="trusted")
    if result.sender_profile.strip():
        yield "sender_profile", wrap_priming("sender_profile", result.sender_profile, trust="medium")


def format_priming_section(result: PrimingResult, sender_name: str = "human") -> str:
    return "\n\n".join(body for _, body in event_blocks(result))
