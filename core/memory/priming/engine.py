from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.

"""Collect only the sources relevant to an event."""

import asyncio
import logging
from collections.abc import Awaitable
from pathlib import Path

from core.memory.priming import channel_a, channel_e, outbound
from core.memory.priming.items import ItemizedMemory, select_within_budget
from core.memory.priming.result import EventContext
from core.memory.priming.utils import truncate_head, truncate_tail

logger = logging.getLogger("animaworks.priming")

_BUDGET_PENDING_TASKS = 500
_BUDGET_RECENT_OUTBOUND = 250
# Heartbeat handles overflow and task results alongside its own queue snapshot.
PENDING_TASK_TRIGGERS = frozenset({"heartbeat"})
# The sender profile is only loaded for a human chat conversation.
SENDER_PROFILE_TRIGGERS = frozenset({"chat"})


def _is_human_sender(anima_dir: Path, sender_name: str) -> bool:
    """Return False for anima senders (sibling directories of this anima)."""
    name = (sender_name or "").strip()
    if not name:
        return False
    try:
        return not (anima_dir.parent / name).is_dir()
    except OSError:
        return True


async def collect_event_context(
    anima_dir: Path,
    sender_name: str = "human",
    channel: str = "chat",
    max_tokens: int | None = None,
) -> EventContext:
    """Collect event-scoped context for one run.

    Pending human notifications are retained independently of the budget.
    """
    from core.config import load_config
    from core.config.schemas import PrimingConfig

    try:
        config = load_config().priming
    except Exception:
        logger.warning("Using default event limits", exc_info=True)
        config = PrimingConfig()
    token_budget = config.max_tokens if max_tokens is None else max_tokens
    calls: dict[str, Awaitable[str]] = {}
    if channel in outbound.HUMAN_NOTIFICATION_CHANNELS:
        calls["pending_human_notifications"] = outbound.collect_pending_human_notifications(anima_dir, channel=channel)
    if channel in {"heartbeat", "inbox"}:
        calls["outbound"] = outbound.collect_recent_outbound(anima_dir)
    if channel in SENDER_PROFILE_TRIGGERS and _is_human_sender(anima_dir, sender_name):
        calls["sender_profile"] = channel_a.channel_a_sender_profile(anima_dir, sender_name)
    if channel in PENDING_TASK_TRIGGERS:
        # Heartbeat already builds its queue and digest from one snapshot.
        # Keep result and overflow notices on that channel.
        calls["task_notices"] = channel_e.channel_e_pending_tasks(anima_dir)

    if not calls:
        return EventContext()

    async def read(name: str, source: Awaitable[str]) -> str:
        try:
            return await asyncio.wait_for(source, timeout=config.channel_timeout_seconds)
        except Exception:
            logger.warning("Event source %s unavailable", name, exc_info=True)
            return ""

    values = await asyncio.gather(*(read(name, coro) for name, coro in calls.items()))
    data = dict(zip(calls, values, strict=True))
    tasks = data.get("task_notices", "")
    budget = min(token_budget, _BUDGET_PENDING_TASKS)
    if isinstance(tasks, ItemizedMemory):
        tasks = channel_e.render_task_notices(select_within_budget(tasks.items, budget))
    else:
        tasks = truncate_head(tasks, budget)
    return EventContext(
        sender_profile=data.get("sender_profile", ""),
        pending_tasks=tasks,
        recent_outbound=truncate_tail(data.get("outbound", ""), _BUDGET_RECENT_OUTBOUND),
        pending_human_notifications=data.get("pending_human_notifications", ""),
    )
