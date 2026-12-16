# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.

"""Transport retry and runaway detection for LiteLLM."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

logger = logging.getLogger("animaworks.execution.loop_guards")

# Retry / runaway bounds.  Module constants, not config: these are
# conservative Hermes-equivalent defaults and every path is additionally
# bounded so detection remains cheap during long-running sessions.
MAX_LLM_RETRIES = 3
RUNAWAY_WARN_THRESHOLD = 3
RUNAWAY_HALT_THRESHOLD = 5
RUNAWAY_WINDOW_SIZE = 20
RUNAWAY_WINDOW_WARN_THRESHOLD = 8
RUNAWAY_WINDOW_HALT_THRESHOLD = 12

FINAL_RESPONSE_ERROR_TEXT = "Unable to generate a final response. Please try again."


class LlmCallInterrupted(Exception):
    """Raised when an interrupt arrives while waiting out a retry backoff."""


async def call_llm_with_retry(
    call_factory: Callable[[], Awaitable[Any]],
    *,
    classify: Callable[[Exception], tuple[Any, Any]],
    next_backoff: Callable[[float], float],
    interrupt_check: Callable[[], bool] | None = None,
    on_classified_error: Callable[[Any, Any, Exception, int], None] | None = None,
    on_context_overflow: Callable[[], Awaitable[bool]] | None = None,
    max_retries: int = MAX_LLM_RETRIES,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> Any:
    """Call an LLM with in-loop retry on transient failures.

    The call is retried at most ``max_retries`` times when the injected
    classifier reports the error as retryable (``hint.retryable``).  The
    conversation ``messages`` are untouched by a failed call (callers only
    append after a response is received), so re-invoking ``call_factory``
    with the same closure is safe.

    Args:
        call_factory: Zero-arg coroutine factory performing the actual call.
        classify: ``(exc) -> (reason, hint)`` — Issue 02's
            ``classify_llm_error`` pre-bound with the provider family.  The
            hint must expose ``retryable`` and ``backoff_s`` attributes.
        next_backoff: ``(prev_delay) -> delay`` — Issue 02's
            ``decorrelated_jitter``.  Used when the hint carries no
            provider-supplied ``Retry-After``.
        interrupt_check: Returns True when the session was interrupted;
            checked before and after each backoff sleep so a chat collision
            aborts the wait instead of blocking on it.
        on_classified_error: Observability callback invoked once per failed
            attempt (rate-guard reporting, auth logging).  Exceptions from
            the callback are swallowed — reporting must never mask the call
            outcome.
        on_context_overflow: Recovery callback for CONTEXT_OVERFLOW errors.
            Called at most once; must mutate the messages the call_factory
            closure references (e.g. compaction) and return True when the
            call should be re-attempted immediately.
        max_retries: Maximum number of *re*-invocations after the first.
        sleep: Injectable for tests.

    Returns:
        The successful response object.

    Raises:
        LlmCallInterrupted: Interrupt observed during backoff.
        Exception: The original provider exception when the error is not
            retryable or the retry budget is exhausted.
    """
    prev_delay = 0.0
    for attempt in range(max_retries + 1):
        try:
            return await call_factory()
        except Exception as exc:
            reason, hint = classify(exc)
            if on_classified_error is not None:
                try:
                    on_classified_error(reason, hint, exc, attempt)
                except Exception:
                    logger.debug("on_classified_error callback failed", exc_info=True)
            if (
                on_context_overflow is not None
                and getattr(reason, "value", None) == "context_overflow"
                and attempt < max_retries
            ):
                _overflow_cb = on_context_overflow
                on_context_overflow = None  # one recovery attempt only
                try:
                    compacted = await _overflow_cb()
                except Exception:
                    logger.warning("on_context_overflow callback failed", exc_info=True)
                    compacted = False
                if compacted:
                    logger.warning(
                        "Context overflow on attempt %d; compacted messages, retrying",
                        attempt,
                    )
                    continue
            if not getattr(hint, "retryable", False) or attempt >= max_retries:
                raise
            if interrupt_check is not None and interrupt_check():
                raise LlmCallInterrupted() from exc
            backoff_s = getattr(hint, "backoff_s", None)
            delay = float(backoff_s) if backoff_s is not None else float(next_backoff(prev_delay))
            prev_delay = delay
            logger.warning(
                "LLM call failed (%s); in-loop retry %d/%d in %.1fs",
                getattr(reason, "value", reason),
                attempt + 1,
                max_retries,
                delay,
            )
            # Sleep in 1s chunks so an interrupt (chat collision) aborts the
            # wait within a second instead of blocking for the full backoff
            # (up to 120s / Retry-After).
            remaining = delay
            while remaining > 0:
                await sleep(min(1.0, remaining))
                remaining -= 1.0
                if interrupt_check is not None and interrupt_check():
                    raise LlmCallInterrupted() from exc
    # Unreachable: the last loop iteration either returns or raises.
    raise RuntimeError("call_llm_with_retry exited without result")  # pragma: no cover


def tool_call_signature(tool_name: str, args: Mapping[str, Any] | None) -> str:
    """Canonical signature for one tool call: name + sorted-key JSON args hash."""
    try:
        canonical = json.dumps(args or {}, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        canonical = repr(sorted((args or {}).items(), key=lambda kv: str(kv[0])))
    digest = hashlib.sha256(canonical.encode("utf-8", errors="replace")).hexdigest()[:16]
    return f"{tool_name}:{digest}"


class RunawayGuard:
    """Detect repeated tool-call turns consecutively or within a window.

    A *turn signature* is the ordered tuple of per-call signatures in one
    assistant turn.  Consecutive identical turns advance a streak.
    Independently, each signature is counted in a sliding window so
    interleaved or slightly varied loops are also bounded.  The two detectors
    are combined with OR semantics.
    """

    OK = "ok"
    WARN = "warn"
    HALT = "halt"

    def __init__(
        self,
        warn_threshold: int = RUNAWAY_WARN_THRESHOLD,
        halt_threshold: int = RUNAWAY_HALT_THRESHOLD,
        window_size: int = RUNAWAY_WINDOW_SIZE,
        window_warn_threshold: int = RUNAWAY_WINDOW_WARN_THRESHOLD,
        window_halt_threshold: int = RUNAWAY_WINDOW_HALT_THRESHOLD,
    ) -> None:
        self._warn_threshold = warn_threshold
        self._halt_threshold = halt_threshold
        self._window_warn_threshold = window_warn_threshold
        self._window_halt_threshold = window_halt_threshold
        self._last_signature: tuple[str, ...] | None = None
        self._streak = 0
        self._window: deque[tuple[str, ...]] = deque(maxlen=window_size)
        self._window_counts: Counter[tuple[str, ...]] = Counter()
        self._consecutive_warned = False
        self._window_warned_signatures: set[tuple[str, ...]] = set()

    def observe(self, turn_signature: tuple[str, ...]) -> str:
        """Record one tool-call turn; return ``"ok"`` / ``"warn"`` / ``"halt"``.

        ``"warn"`` fires exactly once per streak (at the warn threshold) so a
        second reminder is not stacked while the model still has a chance to
        change course before the halt threshold.
        """
        if not turn_signature:
            return self.OK
        if turn_signature == self._last_signature:
            self._streak += 1
        else:
            self._last_signature = turn_signature
            self._streak = 1
            self._consecutive_warned = False

        if len(self._window) == self._window.maxlen:
            evicted = self._window[0]
            self._window_counts[evicted] -= 1
            if self._window_counts[evicted] <= 0:
                del self._window_counts[evicted]
                self._window_warned_signatures.discard(evicted)
        self._window.append(turn_signature)
        self._window_counts[turn_signature] += 1
        window_count = self._window_counts[turn_signature]

        if self._streak >= self._halt_threshold or window_count >= self._window_halt_threshold:
            return self.HALT
        consecutive_warn = self._streak >= self._warn_threshold and not self._consecutive_warned
        window_warn = (
            window_count >= self._window_warn_threshold and turn_signature not in self._window_warned_signatures
        )
        if consecutive_warn or window_warn:
            if consecutive_warn:
                self._consecutive_warned = True
            self._window_warned_signatures.add(turn_signature)
            return self.WARN
        return self.OK

    @property
    def streak(self) -> int:
        return self._streak

    @property
    def repetition_count(self) -> int:
        """Largest active count for the most recently observed signature."""
        if self._last_signature is None:
            return 0
        return max(self._streak, self._window_counts[self._last_signature])


def record_runaway_event(
    anima_dir: Path,
    *,
    decision: str,
    mode: str,
    iteration: int,
    count: int,
    tool_names: list[str],
) -> None:
    """Best-effort activity-log event for an externally visible loop guard."""
    is_halt = decision == RunawayGuard.HALT
    level = "ERROR" if is_halt else "WARNING"
    event_type = "error" if is_halt else "warning"
    summary = f"{mode} runaway tool loop {'halted' if is_halt else 'warning'}"
    try:
        from core.activity.logger import ActivityLogger

        ActivityLogger(anima_dir).log(
            event_type,
            summary=summary,
            meta={
                "level": level,
                "reason": "runaway_tool_loop",
                "mode": mode,
                "iteration": iteration,
                "count": count,
                "tools": tool_names,
            },
            safe=True,
        )
    except Exception:
        logger.warning("Failed to record runaway activity event", exc_info=True)


def record_finalization_failure(anima_dir: Path, *, mode: str, reason: str) -> None:
    """Record why a mandatory tool-free grace turn produced no answer."""
    try:
        from core.activity.logger import ActivityLogger

        ActivityLogger(anima_dir).log(
            "error",
            summary=f"{mode} final response generation failed",
            meta={
                "level": "ERROR",
                "reason": reason,
                "mode": mode,
                "phase": "grace_turn",
            },
            safe=True,
        )
    except Exception:
        logger.warning("Failed to record finalization failure", exc_info=True)


__all__ = [
    "FINAL_RESPONSE_ERROR_TEXT",
    "MAX_LLM_RETRIES",
    "RUNAWAY_HALT_THRESHOLD",
    "RUNAWAY_WINDOW_HALT_THRESHOLD",
    "RUNAWAY_WINDOW_SIZE",
    "RUNAWAY_WINDOW_WARN_THRESHOLD",
    "RUNAWAY_WARN_THRESHOLD",
    "LlmCallInterrupted",
    "RunawayGuard",
    "call_llm_with_retry",
    "record_finalization_failure",
    "record_runaway_event",
    "tool_call_signature",
]
