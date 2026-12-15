# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.

"""Manual session compaction and context-limit handoff."""

from __future__ import annotations

import asyncio
import inspect
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.execution.session.engine_session import clear_engine_session
from core.execution.session.session_store import SessionEngine

if TYPE_CHECKING:
    from core.activity.models import ActivityEntry
    from core.anima.digital_anima import DigitalAnima

logger = logging.getLogger("animaworks.session_compactor")

# ── Activity-log extraction constants ─────────────────────
_MAX_CONVERSATION_ROUNDS = 3
_MAX_TOOL_ENTRIES = 10
_TOOL_INPUT_TRUNCATE = 500
_TOOL_RESULT_TRUNCATE = 500
_SCAN_DAYS = 2
_TOOL_EVENT_TYPES = frozenset({"tool_use", "tool_result"})
# Activity ``ctx`` labels a chat-session tool may carry ("" = mode without ctx).
_CHAT_TOOL_CONTEXTS = frozenset({"chat", ""})


def _extract_recent_chat_context(
    anima_dir: Path,
    thread_id: str = "default",
) -> dict[str, Any]:
    """Extract recent chat context from the activity_log for manual compaction."""
    from core.activity.format import (
        EVENT_SETS,
        EntryRole,
        clip,
        entry_role,
        iter_entries,
    )
    from core.time_utils import now_local

    now = now_local()

    raw_entries: list[ActivityEntry] = []
    in_turn = False
    for entry in iter_entries(
        anima_dir,
        days=_SCAN_DAYS,
        types=list(EVENT_SETS["compaction"]),
    ):
        meta = entry.meta or {}
        trigger = meta.get("trigger", "")
        if (
            entry.channel == "inbox"
            or meta.get("session_type") == "inbox"
            or trigger == "inbox"
            or (isinstance(trigger, str) and trigger.startswith("inbox:"))
        ):
            continue
        if entry.type in _TOOL_EVENT_TYPES:
            # Tool events carry no thread_id, so cron/heartbeat/task tools would
            # otherwise land in the default chat handover. Keep only chat-context
            # tools emitted while a human turn on this thread was open.
            if not in_turn or entry.ctx not in _CHAT_TOOL_CONTEXTS:
                continue
            if meta.get("thread_id", thread_id) != thread_id:
                continue
            raw_entries.append(entry)
            continue
        if meta.get("thread_id", "default") != thread_id:
            continue
        if entry.type == "message_received":
            if meta.get("from_type", "") != "human":
                continue
            in_turn = True
        elif entry.type == "response_sent":
            in_turn = False
        raw_entries.append(entry)

    if not raw_entries:
        return {}

    turns: list[dict[str, Any]] = []
    user_count = 0
    assistant_count = 0
    tool_count = 0

    for entry in reversed(raw_entries):
        etype = entry.type
        role = entry_role(entry)

        if role == EntryRole.USER and user_count < _MAX_CONVERSATION_ROUNDS:
            turns.append({"role": "user", "content": entry.content})
            user_count += 1
        elif role == EntryRole.ASSISTANT and assistant_count < _MAX_CONVERSATION_ROUNDS:
            content = entry.content or entry.summary
            turns.append({"role": "assistant", "content": content})
            assistant_count += 1
        elif etype in ("tool_use", "tool_result") and tool_count < _MAX_TOOL_ENTRIES:
            meta = entry.meta or {}
            turns.append({"role": etype, "entry": entry, "meta": meta})
            tool_count += 1

        if (
            user_count >= _MAX_CONVERSATION_ROUNDS
            and assistant_count >= _MAX_CONVERSATION_ROUNDS
            and tool_count >= _MAX_TOOL_ENTRIES
        ):
            break

    turns.reverse()

    conversation_parts: list[str] = []
    for t in turns:
        if t["role"] in ("user", "assistant"):
            conversation_parts.append(f"{t['role']}: {t['content']}")

    tool_uses: list[dict[str, Any]] = []
    pending_use: dict[str, Any] | None = None
    for t in turns:
        if t["role"] == "tool_use":
            if pending_use:
                tool_uses.append(pending_use)
            entry = t["entry"]
            meta = t["meta"]
            tool_name = entry.tool or clip(entry.content, 100)
            args = meta.get("args", {})
            pending_use = {
                "name": tool_name,
                "input": str(args)[:_TOOL_INPUT_TRUNCATE] if args else clip(entry.content, _TOOL_INPUT_TRUNCATE),
                "tool_use_id": meta.get("tool_use_id", ""),
            }
        elif t["role"] == "tool_result":
            entry = t["entry"]
            meta = t["meta"]
            result_id = meta.get("tool_use_id", "")
            result_text = clip(entry.content, _TOOL_RESULT_TRUNCATE)
            if pending_use and result_id and result_id == pending_use.get("tool_use_id", ""):
                pending_use["result"] = result_text
                del pending_use["tool_use_id"]
                tool_uses.append(pending_use)
                pending_use = None
            else:
                if pending_use:
                    del pending_use["tool_use_id"]
                    tool_uses.append(pending_use)
                    pending_use = None
                tool_uses.append({"name": "tool_result", "input": "", "result": result_text})
    if pending_use:
        pending_use.pop("tool_use_id", None)
        tool_uses.append(pending_use)

    first_user = ""
    for t in turns:
        if t["role"] == "user":
            first_user = t["content"]
            break

    return {
        "accumulated_response": "\n".join(conversation_parts)[:8000],
        "tool_uses": tool_uses[-_MAX_TOOL_ENTRIES:],
        "original_prompt": first_user[:2000],
        "timestamp": now.isoformat(),
        "trigger": "manual_compaction",
        "notes": "Auto-extracted from activity_log (session discarded)",
    }


# ── Mode-specific compaction ──────────────────────────────────


async def _compact_mode_s_shared(
    anima_dir: Path,
    anima_name: str,
    thread_id: str,
    *,
    trigger: str = "manual_compaction",
    notes: str = "",
) -> bool:
    """Extract context, save shortterm, and discard a Mode S session."""
    from core.execution.engines.claude._sdk_session import SESSION_TYPE_CHAT, _clear_session_id
    from core.memory.conversation.shortterm import SessionState, ShortTermMemory

    logger.debug("_compact_mode_s: entry (anima=%s, thread=%s)", anima_name, thread_id)
    ctx = _extract_recent_chat_context(anima_dir, thread_id=thread_id)
    if ctx.get("accumulated_response") or ctx.get("tool_uses"):
        shortterm = ShortTermMemory(anima_dir, session_type="chat", thread_id=thread_id)
        ready = shortterm.ensure_ready()
        if inspect.isawaitable(ready):
            await ready
        await asyncio.to_thread(
            shortterm.save,
            SessionState(
                accumulated_response=ctx.get("accumulated_response", ""),
                tool_uses=ctx.get("tool_uses", []),
                original_prompt=ctx.get("original_prompt", ""),
                timestamp=ctx.get("timestamp", ""),
                trigger=trigger,
                notes=notes or ctx.get("notes", ""),
            ),
        )
        logger.info("_compact_mode_s: shortterm saved from activity_log")
    await asyncio.to_thread(_clear_session_id, anima_dir, SESSION_TYPE_CHAT, thread_id=thread_id)
    logger.info("_compact_mode_s: session_id cleared (anima=%s, thread=%s)", anima_name, thread_id)
    return True


async def _compact_mode_s(anima: DigitalAnima, thread_id: str) -> bool:
    """Mode S: activity_log extraction → shortterm save → session_id clear."""
    return await _compact_mode_s_shared(anima.anima_dir, anima.name, thread_id)


async def _compact_conversation(
    anima: DigitalAnima,
    thread_id: str,
    *,
    clear_engine: SessionEngine | None,
) -> dict[str, Any]:
    """Finalize once, save shortterm context, and optionally discard the engine session."""
    from core.memory.conversation.memory import ConversationMemory
    from core.memory.conversation.shortterm import SessionState, ShortTermMemory
    from core.time_utils import now_local

    logger.debug("_compact_conversation: entry (anima=%s, thread=%s)", anima.name, thread_id)
    conv = ConversationMemory(anima.anima_dir, anima.agent.model_config, thread_id=thread_id)
    raw_turns_before = len(conv.load().turns)
    finalized = await conv.finalize_if_session_ended()

    state = conv.load()
    summary_parts: list[str] = []
    if state.compressed_summary:
        summary_parts.append(state.compressed_summary)
    if state.turns:
        for turn in state.turns[-3:]:
            summary_parts.append(f"{turn.role}: {turn.content[:200]}")

    shortterm_saved = bool(summary_parts)
    if shortterm_saved:
        shortterm = ShortTermMemory(anima.anima_dir, session_type="chat", thread_id=thread_id)
        ready = shortterm.ensure_ready()
        if inspect.isawaitable(ready):
            await ready
        await asyncio.to_thread(
            shortterm.save,
            SessionState(
                accumulated_response="\n".join(summary_parts)[-4000:],
                timestamp=now_local().isoformat(),
                trigger="manual_compaction",
                notes="Saved during manual compaction",
            ),
        )

    if clear_engine is not None:
        await asyncio.to_thread(clear_engine_session, anima.anima_dir, clear_engine, "chat", thread_id)
    return {
        "compression_performed": False,
        "compression_status": "session_finalized" if finalized else "skipped",
        "raw_turns_before": raw_turns_before,
        "raw_turns_after": len(state.turns),
        "shortterm_saved": shortterm_saved,
        "engine_session_cleared": clear_engine is not None,
        "engine": clear_engine,
        "finalized": finalized,
    }


# ── Public API ────────────────────────────────────────────────


async def run_manual_compaction(anima: DigitalAnima, thread_id: str) -> bool:
    """Run mode-specific manual compaction for the given anima and thread.

    Acquires the thread lock with a 30-second timeout. If the lock cannot
    be acquired (or compaction otherwise fails), compaction is skipped and
    ``False`` is returned. On success logs an "manual_compaction" activity
    event and returns ``True``.
    """
    mode = anima.agent.execution_mode
    logger.info(
        "run_manual_compaction: start (anima=%s, mode=%s, thread=%s)",
        anima.name,
        mode,
        thread_id,
    )
    lock = anima._get_thread_lock(thread_id)

    try:
        await asyncio.wait_for(lock.acquire(), timeout=30)
    except TimeoutError:
        logger.warning(
            "Session compaction skipped for %s/%s: lock timeout",
            anima.name,
            thread_id,
        )
        return False

    try:
        compaction_meta: dict[str, Any] = {
            "mode": mode,
            "thread_id": thread_id,
            "session_type": "chat",
        }

        def _record_result(result: Any) -> None:
            if isinstance(result, dict):
                compaction_meta.update(result)
            else:
                compaction_meta["compaction_result"] = bool(result)

        if mode == "s":
            ok = await _compact_mode_s(anima, thread_id)
            compaction_meta["mode_s_ok"] = ok
            if not ok:
                logger.info(
                    "Mode S compaction returned False for %s/%s; falling back to Mode A",
                    anima.name,
                    thread_id,
                )
                _record_result(await _compact_conversation(anima, thread_id, clear_engine=None))
        else:
            executor = getattr(getattr(anima, "agent", None), "_executor", None)
            clear_engine = getattr(executor, "session_engine", None)
            if clear_engine not in {"agent_sdk", "codex", "cursor", "grok", "agy"}:
                clear_engine = None
            _record_result(await _compact_conversation(anima, thread_id, clear_engine=clear_engine))
    except Exception:
        logger.exception("Session compaction failed for %s/%s", anima.name, thread_id)
        return False
    finally:
        lock.release()

    logger.info(
        "run_manual_compaction: success (anima=%s, mode=%s, thread=%s)",
        anima.name,
        mode,
        thread_id,
    )
    try:
        from core.activity.logger import ActivityLogger

        activity = ActivityLogger(anima.anima_dir)
        await activity.alog(
            "manual_compaction",
            summary=f"Session compaction completed (mode={mode}, thread={thread_id})",
            meta=compaction_meta,
        )
    except Exception:
        logger.warning("Failed to log manual_compaction activity", exc_info=True)
    return True
