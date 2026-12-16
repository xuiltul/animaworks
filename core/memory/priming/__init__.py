# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.

"""Trigger-specific context, with no automatic recall or task queue scan."""

from __future__ import annotations

# Load submodules first so engine can import them without circular import
from core.memory.priming import channel_a, channel_e, outbound
from core.memory.priming.constants import _DEFAULT_MAX_PRIMING_TOKENS
from core.memory.priming.engine import collect_event_context
from core.memory.priming.format import format_priming_section
from core.memory.priming.items import MemoryItem, render_items, select_within_budget
from core.memory.priming.result import EventContext

__all__ = [
    "collect_event_context",
    "EventContext",
    "MemoryItem",
    "format_priming_section",
    "render_items",
    "select_within_budget",
    "_DEFAULT_MAX_PRIMING_TOKENS",
]
