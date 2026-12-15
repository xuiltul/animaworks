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
import time
from pathlib import Path

# Import submodules directly to avoid circular import when package __init__ loads engine
from core.memory.priming import (
    channel_a as _channel_a,
)
from core.memory.priming import (
    channel_e as _channel_e,
)
from core.memory.priming import (
    outbound as _outbound,
)
from core.memory.priming.constants import _DEFAULT_MAX_PRIMING_TOKENS
from core.memory.priming.items import ItemizedMemory, MemoryItem, render_items, select_within_budget
from core.memory.priming.result import PrimingResult
from core.memory.priming.utils import truncate_head, truncate_tail

logger = logging.getLogger("animaworks.priming")

_BUDGET_SENDER_PROFILE = 400
_BUDGET_PENDING_TASKS = 500
_BUDGET_RECENT_OUTBOUND = 250
# Heartbeat handles overflow and task results alongside its own queue snapshot.
PENDING_TASK_TRIGGERS = frozenset({"heartbeat"})
# The sender profile is only loaded for a human chat conversation.
SENDER_PROFILE_TRIGGERS = frozenset({"chat"})


class PrimingEngine:
    """Event-scoped priming engine (no automatic semantic search).

    A. Sender profile (direct file read; human chat only)
    E. Overflow and task results (Heartbeat only)
    Recent outbound + pending human notifications (safeguards)
    """

    def __init__(
        self,
        anima_dir: Path,
        shared_dir: Path | None = None,
    ) -> None:
        self.anima_dir = anima_dir
        self.shared_dir = shared_dir
        self._config_loaded = False
        self._channel_timeout_seconds = 60.0

    def _load_channel_timeout(self) -> None:
        if self._config_loaded:
            return
        self._config_loaded = True
        try:
            from core.config.models import load_config

            self._channel_timeout_seconds = float(getattr(load_config().priming, "channel_timeout_seconds", 60.0))
        except Exception:
            logger.debug("Failed to load priming channel timeout; using default", exc_info=True)

    async def _run_priming_channel(self, name: str, coro):
        self._load_channel_timeout()
        started = time.perf_counter()
        try:
            result = await asyncio.wait_for(coro, timeout=self._channel_timeout_seconds)
            result_chars = len(result) if isinstance(result, str) else 0
            logger.info(
                "Priming channel %s complete: elapsed=%.3fs chars=%d",
                name,
                time.perf_counter() - started,
                result_chars,
            )
            return result
        except TimeoutError:
            logger.warning(
                "Priming channel %s timed out: elapsed=%.3fs limit=%.1fs; degrading channel only",
                name,
                time.perf_counter() - started,
                self._channel_timeout_seconds,
            )
            return ""
        except asyncio.CancelledError:
            raise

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
        token_budget = _DEFAULT_MAX_PRIMING_TOKENS if max_tokens is None else max_tokens
        calls: list[tuple[str, object]] = []
        if channel in _outbound.HUMAN_NOTIFICATION_CHANNELS:
            calls.append(("pending_human_notifications", self._collect_pending_human_notifications(channel=channel)))
        if channel in {"heartbeat", "inbox"}:
            calls.append(("outbound", self._collect_recent_outbound()))
        if channel in SENDER_PROFILE_TRIGGERS and self._is_human_sender(sender_name):
            calls.append(("A", self._channel_a_sender_profile(sender_name)))
        if channel in PENDING_TASK_TRIGGERS:
            # Heartbeat already builds its queue and digest from one snapshot.
            # Keep result and overflow notices on that channel.
            calls.append(("E", self._channel_e_pending_tasks(include_queue=False)))

        if not calls:
            return PrimingResult()

        values = await asyncio.gather(
            *(self._run_priming_channel(name, coro) for name, coro in calls),
            return_exceptions=True,
        )
        results = dict(zip((name for name, _ in calls), values, strict=True))

        def content(name: str) -> str:
            value = results.get(name, "")
            return value if isinstance(value, str) else ""

        def bounded(value: str, budget: int) -> str:
            if isinstance(value, ItemizedMemory):
                selected: list[MemoryItem] = select_within_budget(value.items, budget)
                return render_items(selected, "")
            return truncate_head(value, budget)

        result = PrimingResult(
            sender_profile=truncate_head(content("A"), min(_BUDGET_SENDER_PROFILE, token_budget // 4)),
            pending_tasks=bounded(content("E"), min(_BUDGET_PENDING_TASKS, token_budget // 3)),
            recent_outbound=truncate_tail(content("outbound"), _BUDGET_RECENT_OUTBOUND),
            # Notification delivery is a separate contract, never dropped to
            # meet a budget.
            pending_human_notifications=content("pending_human_notifications"),
        )
        logger.info(
            "Priming: channels=%s tokens=%d",
            ",".join(results),
            result.estimated_tokens(),
        )
        return result

    # ── Channel wrappers (delegate to modules; tests may patch these) ────

    async def _channel_a_sender_profile(self, sender_name: str) -> str:
        return await _channel_a.channel_a_sender_profile(self.anima_dir, sender_name)

    async def _channel_e_pending_tasks(self, *, include_queue: bool = True) -> str:
        return await _channel_e.channel_e_pending_tasks(self.anima_dir, include_queue=include_queue)

    async def _collect_recent_outbound(self, max_entries: int = 3) -> str:
        return await _outbound.collect_recent_outbound(self.anima_dir, max_entries=max_entries)

    async def _collect_pending_human_notifications(self, *, channel: str = "") -> str:
        return await _outbound.collect_pending_human_notifications(self.anima_dir, channel=channel)
