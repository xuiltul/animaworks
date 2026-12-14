# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.

"""Priming layer - event-scoped context injected before agent execution.

Automatic semantic recall (knowledge, episodes, facts, recent activity) is
retired; agents use the manual memory search tools instead. What remains:

- A: sender profile (human chat only)
- E: pending tasks (chat, heartbeat, inbox and cron triggers)
- recent outbound messages and pending human notifications
"""

from __future__ import annotations

# Load submodules first so engine can import them without circular import
from core.memory.priming import channel_a, channel_e, outbound
from core.memory.priming.constants import _DEFAULT_MAX_PRIMING_TOKENS
from core.memory.priming.engine import PrimingEngine, PrimingResult
from core.memory.priming.format import format_priming_section
from core.memory.priming.items import MemoryItem, render_items, select_within_budget

__all__ = [
    "PrimingEngine",
    "PrimingResult",
    "MemoryItem",
    "format_priming_section",
    "render_items",
    "select_within_budget",
    "_DEFAULT_MAX_PRIMING_TOKENS",
]
