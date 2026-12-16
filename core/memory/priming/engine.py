from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.

"""PrimingEngine - orchestrator for event-scoped priming (A, E, outbound, notifications)."""

import asyncio
import logging
from pathlib import Path

from core.memory.priming import channel_a, channel_e, outbound
from core.memory.priming.items import ItemizedMemory, select_within_budget
from core.memory.priming.result import PrimingResult
from core.memory.priming.utils import truncate_head, truncate_tail

logger = logging.getLogger("animaworks.priming")

_BUDGET_PENDING_TASKS = 500
_BUDGET_RECENT_OUTBOUND = 250
# Heartbeat handles overflow and task results alongside its own queue snapshot.
PENDING_TASK_TRIGGERS = frozenset({"heartbeat"})
# The sender profile is only loaded for a human chat conversation.
SENDER_PROFILE_TRIGGERS = frozenset({"chat"})


class PrimingEngine:
    """Event-scoped priming engine (no automatic semantic search).

    A. Sender profile (file references; human chat only)
    E. Overflow and task results (Heartbeat only)
    Recent outbound + pending human notifications (safeguards)
    """

    def __init__(self, anima_dir: Path) -> None:
        self.anima_dir = anima_dir

    def _is_human_sender(self, sender_name: str) -> bool:
        """Return False for anima senders (sibling directories of this anima)."""
        name = (sender_name or "").strip()
        if not name:
            return False
        try:
            return not (self.anima_dir.parent / name).is_dir()
        except OSError:
            return True

    async def prime_memories(
        self,
        sender_name: str = "human",
        channel: str = "chat",
        max_tokens: int | None = None,
    ) -> PrimingResult:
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
        calls: list[tuple[str, object]] = []
        if channel in outbound.HUMAN_NOTIFICATION_CHANNELS:
            calls.append(("pending_human_notifications", self._collect_pending_human_notifications(channel=channel)))
        if channel in {"heartbeat", "inbox"}:
            calls.append(("outbound", self._collect_recent_outbound()))
        if channel in SENDER_PROFILE_TRIGGERS and self._is_human_sender(sender_name):
            calls.append(("A", self._channel_a_sender_profile(sender_name)))
        if channel in PENDING_TASK_TRIGGERS:
            # Heartbeat already builds its queue and digest from one snapshot.
            # Keep result and overflow notices on that channel.
            calls.append(("E", self._channel_e_pending_tasks()))

        if not calls:
            return PrimingResult()

        async def read(name, source):
            try:
                return await asyncio.wait_for(source, timeout=config.channel_timeout_seconds)
            except Exception:
                logger.warning("Event source %s unavailable", name, exc_info=True)
                return ""

        values = await asyncio.gather(*(read(name, coro) for name, coro in calls))
        data = dict(zip((name for name, _ in calls), values, strict=True))
        tasks = data.get("E", "")
        budget = min(token_budget, _BUDGET_PENDING_TASKS)
        if isinstance(tasks, ItemizedMemory):
            tasks = channel_e.render_task_notices(select_within_budget(tasks.items, budget))
        else:
            tasks = truncate_head(tasks, budget)
        return PrimingResult(
            sender_profile=data.get("A", ""),
            pending_tasks=tasks,
            recent_outbound=truncate_tail(data.get("outbound", ""), _BUDGET_RECENT_OUTBOUND),
            pending_human_notifications=data.get("pending_human_notifications", ""),
        )

    async def _channel_a_sender_profile(self, sender_name: str) -> str:
        return await channel_a.channel_a_sender_profile(self.anima_dir, sender_name)

    async def _channel_e_pending_tasks(self) -> str:
        return await channel_e.channel_e_pending_tasks(self.anima_dir)

    async def _collect_recent_outbound(self, max_entries: int = 3) -> str:
        return await outbound.collect_recent_outbound(self.anima_dir, max_entries=max_entries)

    async def _collect_pending_human_notifications(self, *, channel: str = "") -> str:
        return await outbound.collect_pending_human_notifications(self.anima_dir, channel=channel)
