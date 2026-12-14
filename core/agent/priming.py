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
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from core.memory.conversation.memory import ConversationMemory

from core.agent.prompt_log import _PROMPT_HARD_LIMIT_BYTES, _PROMPT_SOFT_LIMIT_BYTES
from core.prompt.builder import build_system_prompt
from core.text.tokens import estimate_tokens

logger = logging.getLogger("animaworks.agent")


@dataclass(frozen=True)
class SystemPromptContext:
    """Inputs shared by every system-prompt rebuild in an agent cycle."""

    priming_section: str
    execution_mode: str
    message: str
    trigger: str
    context_window: int
    pending_human_notifications: str = ""
    thread_id: str = "default"
    shortterm_text: str = ""
    harness_profile: str = "full"


class PrimingMixin:
    """Mixin: priming (auto-recall), context fitting, pre-flight size check."""

    def _compose_system_prompt(self, context: SystemPromptContext, **overrides: Any):
        """Build a system prompt from shared cycle inputs plus explicit overrides."""
        kwargs: dict[str, Any] = {
            "tool_registry": self._tool_registry,
            "personal_tools": self._personal_tools,
            "priming_section": context.priming_section,
            "execution_mode": context.execution_mode,
            "message": context.message,
            "trigger": context.trigger,
            "context_window": context.context_window,
            "pending_human_notifications": context.pending_human_notifications,
            "thread_id": context.thread_id,
            "shortterm_text": context.shortterm_text,
            "harness_profile": context.harness_profile,
        }
        kwargs.update(overrides)
        return build_system_prompt(self.memory, **kwargs)

    async def _run_priming(
        self,
        prompt: str,
        trigger: str,
        *,
        message_intent: str = "",
        prompt_tier: str = "full",
        model_config=None,
    ) -> tuple[str, str]:
        """Collect only event context. Message text never initiates a memory search.

        Args:
            prompt: The user message (may include conversation history)
            trigger: Trigger type (e.g., "message:yamada")
            prompt_tier: Prompt tier for budget control
                ("full"/"standard"/"light"/"minimal"/"micro").

        Returns:
            Tuple of (priming_section, pending_human_notifications).
        """
        from core.execution.session.session_types import resolve_runtime_session_type
        from core.memory.priming import PrimingEngine, format_priming_section
        from core.prompt.builder import TIER_STANDARD

        channel = resolve_runtime_session_type(trigger)
        sender_name = "human"
        if trigger.startswith("message:"):
            sender_name = trigger.split(":", 1)[1]
        elif trigger.startswith("inbox:"):
            senders = trigger.split(":", 1)[1]
            sender_name = senders.split(",")[0].strip() or "human"

        try:
            from core.memory.priming.policy import resolve_priming_policy

            policy = resolve_priming_policy()
            if not hasattr(self, "_priming_engine"):
                from core.paths import get_shared_dir

                self._priming_engine = PrimingEngine(self.anima_dir, get_shared_dir())

            result = await self._priming_engine.prime_memories(
                sender_name,
                channel=channel,
                max_tokens=min(policy.max_tokens, 1000) if prompt_tier == TIER_STANDARD else policy.max_tokens,
            )

            pending_notifications = result.pending_human_notifications

            if result.is_empty():
                logger.debug("Priming: No memories found")
                return ("", pending_notifications)

            formatted = format_priming_section(result, sender_name)
            logger.info(
                "Priming: Retrieved %d tokens of memories (tier=%s)",
                result.estimated_tokens(),
                prompt_tier,
            )

            return (formatted, pending_notifications)

        except Exception:
            logger.exception("Priming failed; continuing without primed memories")
            return ("", "")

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

    def _fit_prompt_to_context_window(
        self,
        system_prompt: str,
        prompt: str,
        context_window: int,
        *,
        priming_section: str,
        mode: str,
        trigger: str,
        pending_human_notifications: str = "",
        thread_id: str = "default",
        shortterm_text: str = "",
        harness_profile: str = "full",
    ) -> str:
        """Ensure system prompt fits context window, shrinking budget if needed.

        Estimates total token consumption and rebuilds the system prompt
        with progressively smaller system_budget until it fits within 80%
        of the context window.

        Returns the (possibly rebuilt) system prompt. If mandatory context
        still cannot fit, raise ExecutionError instead of stripping authority
        boundaries, human decisions, or durable task context.
        """
        from core.prompt.builder import _compute_system_budget

        tool_overhead = self._estimate_tool_overhead(mode)
        prompt_tokens = estimate_tokens(prompt)
        estimated_tokens = estimate_tokens(system_prompt) + prompt_tokens + tool_overhead
        max_input_tokens = int(context_window * 0.80)

        if estimated_tokens <= max_input_tokens:
            return system_prompt

        original_budget = _compute_system_budget(context_window)
        logger.warning(
            "Estimated prompt %d tokens exceeds context limit %d "
            "(target=%d, ceiling=%d, context_window=%d); attempting budget shrink",
            estimated_tokens,
            max_input_tokens,
            original_budget.target,
            original_budget.ceiling,
            context_window,
        )

        best_prompt = system_prompt
        for shrink in (0.75, 0.50, 0.25):
            reduced_budget = int(original_budget.target * shrink)
            build_result = self._compose_system_prompt(
                SystemPromptContext(
                    priming_section=priming_section,
                    execution_mode=mode,
                    message=prompt,
                    trigger=trigger,
                    context_window=context_window,
                    pending_human_notifications=pending_human_notifications,
                    thread_id=thread_id,
                    shortterm_text=shortterm_text,
                    harness_profile=harness_profile,
                ),
                system_budget=reduced_budget,
            )
            best_prompt = build_result.system_prompt
            new_estimated = estimate_tokens(best_prompt) + prompt_tokens + tool_overhead
            if new_estimated <= max_input_tokens:
                logger.warning(
                    "Prompt budget shrunk: %d -> %d tokens (estimated %d -> %d tokens, limit %d)",
                    original_budget.target,
                    reduced_budget,
                    estimated_tokens,
                    new_estimated,
                    max_input_tokens,
                )
                return best_prompt

        from core.exceptions import ExecutionError
        from core.i18n import t

        logger.error(
            "Mandatory prompt context cannot safely fit: estimated=%d limit=%d context_window=%d",
            new_estimated,
            max_input_tokens,
            context_window,
        )
        raise ExecutionError(
            t(
                "agent.context_cannot_fit_safely",
                estimated=new_estimated,
                limit=max_input_tokens,
            )
        )

    # ── Pre-flight prompt size check ─────────────────────────

    async def _preflight_size_check(
        self,
        system_prompt: str,
        prompt: str,
        conv_memory: ConversationMemory | None,
        *,
        priming_section: str,
        mode: str,
        message: str,
        trigger: str = "",
        context_window: int = 200_000,
        pending_human_notifications: str = "",
        thread_id: str = "default",
        shortterm_text: str = "",
        harness_profile: str = "full",
    ) -> tuple[str, str]:
        """Check combined prompt size and shrink if necessary.

        Returns (system_prompt, prompt).
        """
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

        if total <= _PROMPT_SOFT_LIMIT_BYTES:
            return system_prompt, prompt

        # ── Stage 1: Force conversation compression for chat only ──────────
        if conv_memory is not None:
            logger.warning(
                "Prompt size %d exceeds soft limit %d; forcing conversation compression",
                total,
                _PROMPT_SOFT_LIMIT_BYTES,
            )
            try:
                await conv_memory._compress()
                prompt = conv_memory.build_chat_prompt(message, "human")
                system_prompt = self._compose_system_prompt(
                    SystemPromptContext(
                        priming_section=priming_section,
                        execution_mode=mode,
                        message=prompt,
                        trigger=trigger,
                        context_window=context_window,
                        pending_human_notifications=pending_human_notifications,
                        thread_id=thread_id,
                        shortterm_text=shortterm_text,
                        harness_profile=harness_profile,
                    )
                ).system_prompt
            except Exception:
                logger.exception("Forced compression failed")
        else:
            logger.warning(
                "Prompt size %d exceeds soft limit %d; skipping conversation compression for non-chat trigger=%s",
                total,
                _PROMPT_SOFT_LIMIT_BYTES,
                trigger,
            )

        total = len(system_prompt.encode("utf-8")) + len(prompt.encode("utf-8"))
        logger.info("Post-compression prompt size: %d bytes", total)

        if total <= _PROMPT_HARD_LIMIT_BYTES:
            return system_prompt, prompt

        logger.warning(
            "Prompt size %d still exceeds hard limit %d after compression; continuing with the configured executor",
            total,
            _PROMPT_HARD_LIMIT_BYTES,
        )
        return system_prompt, prompt
