# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.

"""Session finalization for conversation memory."""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from core.i18n import t
from core.memory._llm_parse import (
    SESSION_HEADINGS,
    SESSION_NONE_VALUES,
)
from core.memory.conversation.compression import (
    _call_llm,
    _format_turns_for_compression,
    _merge_compressed_history,
)
from core.memory.conversation.models import (
    SESSION_GAP_MINUTES,
    ConversationState,
    ConversationTurn,
    ParsedSessionSummary,
)
from core.paths import load_prompt
from core.time_utils import ensure_aware, now_local, today_local

logger = logging.getLogger("animaworks.conversation_memory")


async def _persist_state(save_fn: Callable[[], Any]) -> None:
    result = save_fn()
    if inspect.isawaitable(result):
        await result


def _gather_activity_context(anima_dir: Path, turns: list[ConversationTurn]) -> str:
    """Gather non-conversation activities from activity log for episode enrichment."""
    try:
        from core.activity.logger import ActivityLogger

        activity = ActivityLogger(anima_dir)

        if not turns:
            return ""
        first_ts = turns[0].timestamp
        last_ts = turns[-1].timestamp

        entries = activity.recent(
            days=1,
            limit=30,
            types=[
                "message_sent",
                "message_received",
                "channel_post",
                "channel_read",
                "tool_use",
                "human_notify",
                "cron_executed",
            ],
        )

        session_entries = [e for e in entries if first_ts <= e.ts <= last_ts]

        if not session_entries:
            return ""

        from core.activity.format import entry_text

        lines = [t("conversation.activity_context_header")]
        for e in session_entries:
            text = e.summary or entry_text(e)[:100]
            lines.append(f"- [{e.type}] {text}")

        return "\n".join(lines)
    except Exception:
        logger.debug("Failed to gather activity context", exc_info=True)
        return ""


async def _summarize_session_with_state(
    turns: list[ConversationTurn],
    activity_context: str = "",
    *,
    anima_dir: Path | None = None,
) -> str:
    """Summarize a conversation session with state change extraction."""
    conversation_text = _format_turns_for_compression(turns)

    system = load_prompt("memory/session_summary")

    user_content = conversation_text
    if activity_context:
        user_content += f"\n\n{activity_context}"

    return await _call_llm(system, user_content, helper_role="episode_summary", anima_dir=anima_dir)


def _parse_session_summary(raw: str) -> ParsedSessionSummary:
    """Parse Markdown-formatted LLM output into structured data.

    Section / sub-section headings are locale-aware (ja + en template
    headings), driven by the shared constant table in ``_llm_parse`` so a
    template change on one side can't silently drift the parser.
    """
    episode_heading = SESSION_HEADINGS["episode"]
    state_heading = SESSION_HEADINGS["state_change"]
    resolved_heading = SESSION_HEADINGS["resolved"]
    tasks_heading = SESSION_HEADINGS["new_tasks"]
    status_heading = SESSION_HEADINGS["current_state"]

    episode_match = re.search(
        rf"##\s*(?:{episode_heading})\s*\n(.+?)(?=##\s*(?:{state_heading})|\Z)",
        raw,
        re.DOTALL,
    )
    episode_body = episode_match.group(1).strip() if episode_match else raw.strip()

    lines = episode_body.splitlines()
    title = lines[0][:50] if lines else t("conversation.title_fallback")
    body = "\n".join(lines[1:]).strip() if len(lines) > 1 else episode_body

    state_match = re.search(
        rf"##\s*(?:{state_heading})\s*\n(.+)",
        raw,
        re.DOTALL,
    )

    resolved_items: list[str] = []
    new_tasks: list[str] = []
    current_status = ""

    def _collect_list(pattern: str, text: str) -> list[str]:
        m = re.search(pattern, text, re.DOTALL)
        if not m:
            return []
        items: list[str] = []
        for line in m.group(1).strip().splitlines():
            item = line.strip().lstrip("- ").strip()
            if item and item not in SESSION_NONE_VALUES:
                items.append(item)
        return items

    if state_match:
        state_text = state_match.group(1)

        resolved_items = _collect_list(
            rf"###\s*(?:{resolved_heading})\s*\n(.+?)(?=###|\Z)",
            state_text,
        )
        new_tasks = _collect_list(
            rf"###\s*(?:{tasks_heading})\s*\n(.+?)(?=###|\Z)",
            state_text,
        )
        status_match = re.search(
            rf"###\s*(?:{status_heading})\s*\n(.+?)(?=###|\Z)",
            state_text,
            re.DOTALL,
        )
        if status_match:
            current_status = status_match.group(1).strip()

    return ParsedSessionSummary(
        title=title,
        episode_body=body,
        resolved_items=resolved_items,
        new_tasks=new_tasks,
        current_status=current_status,
        has_state_changes=bool(resolved_items or new_tasks or current_status),
    )


def _normalize_current_status(status: str) -> str:
    """Normalize LLM-extracted session status before writing it to state."""
    value = status.strip()
    if value.lower() in {"idle", "status: idle"}:
        return "status: idle"
    return value


def _maybe_update_idle_current_state(memory_mgr: Any, current_status: str) -> None:
    """Write finalized status only when current_state.md has no richer context.

    Session finalization already writes an episode summary. Replacing an
    existing working-memory document here can erase agent-maintained plans,
    blockers, and operating context. Keep non-idle state intact; use the
    extracted status only to initialize an empty/idle state.
    """
    new_status = _normalize_current_status(current_status)
    if not new_status:
        return

    current_state = memory_mgr.read_current_state().strip()
    if current_state.lower() in {"", "idle", "status: idle"}:
        memory_mgr.update_state(new_status)


async def finalize_session(
    anima_dir: Path,
    state: ConversationState,
    model_config: Any,
    save_fn: Callable[[], Any],
    min_turns: int = 3,
    injected_procedures: list[str] | None = None,
    session_id: str = "",
) -> bool:
    """Finalize the current conversation session (differential).

    Only summarizes turns since last_finalized_turn_index, preventing
    duplicate episode entries. Also extracts state changes and resolution
    information from the conversation.

    Returns:
        True if session was finalized and written to episodes/, False if skipped.
    """
    del injected_procedures
    new_turns = state.turns[state.last_finalized_turn_index :]
    if len(new_turns) < min_turns:
        logger.debug(
            "Session finalization skipped: only %d new turns (min %d)",
            len(new_turns),
            min_turns,
        )
        return False

    activity_context = _gather_activity_context(anima_dir, new_turns)

    try:
        raw_summary = await _summarize_session_with_state(new_turns, activity_context, anima_dir=anima_dir)
    except Exception:
        logger.exception("Failed to summarize session; skipping episode write")
        return False

    if not raw_summary or not raw_summary.strip():
        logger.warning("Empty session summary; retaining raw conversation")
        return False
    parsed = _parse_session_summary(raw_summary)

    from core.memory.manager import MemoryManager

    memory_mgr = MemoryManager(anima_dir)
    timestamp = now_local()
    time_str = timestamp.strftime("%H:%M")
    episode_entry = f"## {time_str} — {parsed.title}\n\n{parsed.episode_body}\n"
    await asyncio.to_thread(memory_mgr.append_episode, episode_entry)

    # F8: The episode above is now durably written. Advance and persist the
    # finalization cursor before touching the compressed history. A crash
    # during the merge would otherwise leave the episode on disk but the
    # cursor un-advanced, causing the same turns to be re-summarized into a
    # duplicate episode on the next run.
    #
    # If a previous finalization wrote an episode but the merge/save failed,
    # the already-finalized raw turns remain before last_finalized_turn_index.
    # Keep deterministic excerpts of them in the next successful merge.
    retained_turns = list(state.turns[: state.last_finalized_turn_index])
    state.last_finalized_turn_index = len(state.turns)
    advanced_index = state.last_finalized_turn_index
    try:
        await _persist_state(save_fn)
    except Exception:
        # Edge case F8: cursor persistence itself failed. The duplicate window
        # is unchanged from the legacy behavior, but this is worth surfacing.
        logger.exception("Failed to persist finalization cursor after episode append")

    from core.memory.conversation.state_update import (
        _record_resolutions,
    )

    if parsed.resolved_items:
        _record_resolutions(anima_dir, memory_mgr, parsed.resolved_items)

    # Reuse the episode summary that was just written. No second LLM call is
    # made during session finalization.
    session_summary = parsed.episode_body.strip()
    if parsed.title and not session_summary.startswith(parsed.title):
        session_summary = f"{parsed.title}\n\n{session_summary}"

    previous_summary = state.compressed_summary
    previous_turn_count = state.compressed_turn_count
    previous_turns = list(state.turns)
    try:
        merged_summary = _merge_compressed_history(
            previous_summary,
            session_summary,
            retained_turns,
        )
    except Exception:
        # Deterministic merge should not fail, but if it does the raw turns
        # stay in place. The advanced cursor prevents duplicate episodes and
        # the turns are folded into history on the next successful run.
        logger.exception("Failed to merge session summary; keeping raw turns")
    else:
        state.compressed_summary = merged_summary
        # Finalized turns are now represented in compressed_summary; clear to
        # prevent double-counting in total_token_estimate and avoid stale turns
        # triggering needs_compression() at the start of the next session.
        state.turns = []
        state.last_finalized_turn_index = 0
        state.compressed_turn_count += advanced_index
        logger.info(
            "Finalized conversation history merged: %d turns -> summary (%d chars)",
            advanced_index,
            len(merged_summary),
        )
        try:
            await _persist_state(save_fn)
        except Exception:
            # Persistence failure is distinct from merge failure. Restore the
            # raw turns in memory and keep the advanced cursor so a later save
            # cannot resurrect duplicate finalization.
            state.compressed_summary = previous_summary
            state.turns = previous_turns
            state.last_finalized_turn_index = advanced_index
            state.compressed_turn_count = previous_turn_count
            logger.exception("Failed to persist compressed conversation state after finalization")

    if parsed.current_status:
        _maybe_update_idle_current_state(memory_mgr, parsed.current_status)

    logger.info(
        "Session finalized: %d new turns summarized and written to episodes/%s.md",
        len(new_turns),
        today_local().isoformat(),
    )

    return True


async def finalize_if_session_ended(
    lock: Any,
    load_fn: Callable[[], ConversationState],
    save_fn: Callable[[], Any],
    finalize_session_fn: Callable[..., Awaitable[bool]],
    anima_name: str = "",
) -> bool:
    """Finalize if session has ended (10-minute idle gap).

    Session finalization owns the compressed-history update, so there is no
    idle pre-compression step and no separate compression LLM call here.

    Returns True if finalization was performed.
    """
    async with lock:
        state = load_fn()
        if not state.turns:
            return False

        if state.last_finalized_turn_index > len(state.turns):
            logger.info(
                "Clamping stale last_finalized_turn_index %d -> %d",
                state.last_finalized_turn_index,
                len(state.turns),
            )
            state.last_finalized_turn_index = len(state.turns)
            await _persist_state(save_fn)

        last_turn_ts = datetime.fromisoformat(state.turns[-1].timestamp)
        idle_seconds = (now_local() - ensure_aware(last_turn_ts)).total_seconds()
        is_idle = idle_seconds >= SESSION_GAP_MINUTES * 60

        new_turns = state.turns[state.last_finalized_turn_index :]
        if not new_turns:
            return False
        if not is_idle:
            return False

        logger.debug(
            "Finalizing idle session for %s (idle %.0fs, %d turns)",
            anima_name,
            idle_seconds,
            len(state.turns),
        )
        return await finalize_session_fn()
