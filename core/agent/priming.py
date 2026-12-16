from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""PrimingMixin -- priming, context-window control, prompt size checking.

Extracted from ``core.agent.agent_core.AgentCore`` as a Mixin.  All ``self`` references
are resolved at runtime via MRO when mixed into ``AgentCore``.
"""

import logging
from dataclasses import dataclass
from typing import Any

from core.agent.prompt_log import _PROMPT_HARD_LIMIT_BYTES, _PROMPT_SOFT_LIMIT_BYTES
from core.memory.priming.result import PrimingResult
from core.prompt.builder import build_system_prompt
from core.text.tokens import estimate_tokens

logger = logging.getLogger("animaworks.agent")


@dataclass(frozen=True)
class SystemPromptContext:
    """Inputs shared by every system-prompt rebuild in an agent cycle."""

    priming_section: PrimingResult | None
    execution_mode: str
    message: str
    trigger: str
    context_window: int
    pending_human_notifications: str = ""
    thread_id: str = "default"
    shortterm_text: str = ""


class PrimingMixin:
    """Mixin: event context, context fitting, pre-flight size check."""

    def _compose_system_prompt(self, context: SystemPromptContext):
        """Reserve input space once. Never discard mandatory sections to fit."""
        from core.exceptions import ExecutionError
        from core.i18n import t

        limit = int(context.context_window * 0.8)
        reserved = estimate_tokens(context.message) + self._estimate_tool_overhead(context.execution_mode)
        result = build_system_prompt(
            self.memory,
            tool_registry=self._tool_registry,
            personal_tools=self._personal_tools,
            priming_section=context.priming_section,
            execution_mode=context.execution_mode,
            message=context.message,
            trigger=context.trigger,
            context_window=context.context_window,
            system_budget=max(0, limit - reserved),
            pending_human_notifications=context.pending_human_notifications,
            thread_id=context.thread_id,
            shortterm_text=context.shortterm_text,
        )
        estimated = estimate_tokens(result.system_prompt) + reserved
        if estimated > limit:
            raise ExecutionError(t("agent.context_cannot_fit_safely", estimated=estimated, limit=limit))
        return result

    async def _run_priming(self, trigger: str) -> tuple[PrimingResult, str]:
        from core.execution.session.session_types import resolve_runtime_session_type
        from core.memory.priming import PrimingEngine

        sender = trigger.partition(":")[2] if trigger.startswith("message:") else "human"
        result = await PrimingEngine(self.anima_dir).prime_memories(
            sender, channel=resolve_runtime_session_type(trigger)
        )
        return result, result.pending_human_notifications

    # ── Context window overrides ─────────────────────────────

    def _load_context_window_overrides(self) -> dict[str, int]:
        """Load model_context_windows from config.json."""
        try:
            from core.config import load_config

            config = load_config()
            return config.model_context_windows
        except Exception:
            logger.debug("Failed to load context window overrides; using defaults")
            return {}

    # ── Stream retry config ─────────────────────────────────

    def _load_stream_retry_config(self) -> dict[str, Any]:
        """Load stream retry settings from config.json server section."""
        try:
            from core.config import load_config

            config = load_config()
            return {
                "checkpoint_enabled": config.server.stream_checkpoint_enabled,
                "retry_max": config.server.stream_retry_max,
                "retry_delay_s": config.server.stream_retry_delay_s,
            }
        except Exception:
            logger.debug("Failed to load stream retry config; using defaults")
            return {
                "checkpoint_enabled": True,
                "retry_max": 3,
                "retry_delay_s": 5.0,
            }

    # ── Context-window-aware tier downgrade ─────────────────

    _TOKENS_PER_MCP_SCHEMA = 200
    _TOKENS_PER_TOOL_SCHEMA = 150
    _MIN_TOOL_OVERHEAD = 5000
    _MAX_TOOL_OVERHEAD = 20000

    def _estimate_tool_overhead(self, mode: str | None = None) -> int:
        """Estimate tool definition overhead in tokens based on schema count."""
        registry = getattr(self, "_tool_registry", None) or []
        mode = mode or getattr(self, "_execution_mode", "a")
        per_schema = self._TOKENS_PER_MCP_SCHEMA if mode in ("s", "c", "x", "y") else self._TOKENS_PER_TOOL_SCHEMA
        return min(max(len(registry) * per_schema, self._MIN_TOOL_OVERHEAD), self._MAX_TOOL_OVERHEAD)

    @staticmethod
    async def _preflight_size_check(system_prompt: str, prompt: str) -> tuple[str, str]:
        """Sanitize process inputs without rewriting conversation history."""
        # NUL bytes (e.g. a state file truncated by an unclean shutdown) make
        # CLI engines fail to spawn on every cycle, so drop them here.
        if "\x00" in system_prompt or "\x00" in prompt:
            logger.warning(
                "Stripped NUL bytes from prompt (system=%d, user=%d)",
                system_prompt.count("\x00"),
                prompt.count("\x00"),
            )
            system_prompt = system_prompt.replace("\x00", "")
            prompt = prompt.replace("\x00", "")

        total = len(system_prompt.encode("utf-8")) + len(prompt.encode("utf-8"))
        logger.info(
            "Pre-flight prompt size: %d bytes (system=%d, user=%d)",
            total,
            len(system_prompt.encode("utf-8")),
            len(prompt.encode("utf-8")),
        )

        if total <= _PROMPT_HARD_LIMIT_BYTES:
            if total > _PROMPT_SOFT_LIMIT_BYTES:
                logger.warning("Large executor input: %d bytes", total)
            return system_prompt, prompt

        logger.warning(
            "Prompt size %d exceeds hard limit %d; continuing with the configured executor",
            total,
            _PROMPT_HARD_LIMIT_BYTES,
        )
        return system_prompt, prompt
