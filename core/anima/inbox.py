from __future__ import annotations

from core.anima._mixin_protocols import _InboxHost

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""InboxMixin -- Anima-to-Anima message (inbox) processing.

Extracted from ``core.anima.digital_anima.DigitalAnima`` as a Mixin.  All ``self``
references are resolved at runtime via MRO when mixed into ``DigitalAnima``.
"""

import asyncio
import inspect
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.execution.fallback_activity import run_with_model_fallback
from core.i18n import t
from core.llm.guard.error_classifier import classify_llm_error
from core.memory.conversation.streaming_journal import StreamingJournal
from core.messaging.inbox_quiet_window import report_key
from core.messaging.messenger import InboxItem
from core.paths import load_prompt
from core.platform.state_writer import get_state_writer
from core.schemas import CycleResult, Message
from core.time_utils import now_local
from core.trust import (
    ORIGIN_ANIMA,
    ORIGIN_EXTERNAL_PLATFORM,
    ORIGIN_HUMAN,
    ORIGIN_UNKNOWN,
    resolve_trust,
    wrap_inbox_message,
)

logger = logging.getLogger("animaworks.anima")


_SOURCE_TO_ORIGIN: dict[str, str] = {
    "slack": ORIGIN_EXTERNAL_PLATFORM,
    "chatwork": ORIGIN_EXTERNAL_PLATFORM,
    "googlechat": ORIGIN_EXTERNAL_PLATFORM,
    "discord": ORIGIN_EXTERNAL_PLATFORM,
    "zoom": ORIGIN_EXTERNAL_PLATFORM,
    "human": ORIGIN_HUMAN,
    "anima": ORIGIN_ANIMA,
}

_RE_THREAD_CTX = re.compile(
    r"(\[Thread context[^\]]*\].*?\[/Thread context\]\s*)",
    re.DOTALL,
)
_BOARD_REPLY_CHANNEL_RE = re.compile(r"^\[board_reply:channel=([^,\]\s]+),from=")
_THREAD_CTX_BUDGET = 300
_MSG_BODY_BUDGET = 2000
_MAX_INBOX_RETRIES = 3
_INBOX_THREAD_ID = "inbox"
_RESCUE_QUEUE_ACTIVE_STATUSES = {"pending", "in_progress", "delegated"}
_RESCUE_QUEUE_CANCEL_REASONS = {"expired", "archived", "tombstoned"}


def _board_mention_channel(item: InboxItem) -> str:
    """Return the Board channel that triggered one inbox message."""
    msg = item.msg
    if msg.type != "board_mention":
        return ""
    meta_channel = msg.meta.get("board_channel") if isinstance(msg.meta, dict) else None
    if isinstance(meta_channel, str) and meta_channel:
        return meta_channel
    match = _BOARD_REPLY_CHANNEL_RE.match(msg.content or "")
    return match.group(1) if match is not None else ""


def _board_mention_suppression_channels(items: list[InboxItem]) -> frozenset[str]:
    """Collect only the channels whose mention replies must stay suppressed."""
    return frozenset(channel for item in items if (channel := _board_mention_channel(item)))


def _record_board_mention_picks(shared_dir: Any, anima_name: str, items: list[InboxItem]) -> None:
    """Mark board mentions processed in this batch as individually read."""
    if shared_dir is None:
        return
    from core.messaging.board_reads import add_picked

    reader = f"anima:{anima_name}"
    for item in items:
        msg = item.msg
        if msg.type != "board_mention" or not isinstance(msg.meta, dict):
            continue
        channel = msg.meta.get("board_channel")
        post_id = msg.meta.get("board_post_id")
        if not (isinstance(channel, str) and channel and isinstance(post_id, str) and post_id):
            continue
        try:
            add_picked(Path(shared_dir), channel, reader, post_id)
        except Exception as exc:
            logger.warning(
                "[%s] Failed to record Board mention read position for #%s: %s",
                anima_name,
                channel,
                exc,
                exc_info=True,
            )


def _message_wait_hint(anima_dir: Path, messages: list[Message]) -> str:
    """Attach possible follow-ups to this Inbox run, without clearing or executing a wait."""
    from core.tasks.board.tasks import open_task_store, task_database_path

    threads: dict[str, set[str]] = {}
    for message in messages:
        if message.type == "ack" or message.source != "anima":
            continue
        threads.setdefault(message.from_person, set()).update(
            f"thread:{key}" for key in (message.reply_to, message.thread_id) if key
        )
    if not threads:
        return ""
    try:
        store = open_task_store(task_database_path(anima_dir), read_only=True)
        refs = set(threads).union(*threads.values())
        rows = store.wait_candidates("message", refs, anima=anima_dir.name)
        exact = {row["ref"] for row in rows if row["ref"].startswith("thread:")}
        lines = []
        if exact:
            items = [[row["task_id"], row["ref"], row["summary"]] for row in rows if row["ref"] in exact]
            lines.append(t("task_wait.inbox_matches", items=json.dumps(items, ensure_ascii=False)))
        # A sender can own several unrelated conversations. Never expand these
        # to task IDs, and skip even the count if a thread resolved this sender.
        counts: dict[str, int] = {}
        for row in rows:
            sender = row["ref"]
            if sender in threads and threads[sender].isdisjoint(exact):
                counts[sender] = counts.get(sender, 0) + 1
        if counts:
            lines.append(t("task_wait.sender_counts", counts=json.dumps(counts, ensure_ascii=False)))
        return "\n".join(lines)
    except Exception:
        logger.debug("Could not match Inbox messages to pending tasks", exc_info=True)
    return ""


def _record_inbox_answers(items: list[InboxItem], anima_name: str, text: str) -> None:
    """Link this inbox reply to every recorded human message it answers."""
    if not text.strip():
        return
    try:
        from core.hub.timeline_human import find_human_item, record_answered

        answered: set[str] = set()
        for item in items:
            msg = item.msg
            meta = msg.meta if isinstance(msg.meta, dict) else {}
            board_post_id = meta.get("board_post_id")
            if getattr(msg, "source", "anima") == "anima" and not board_post_id:
                # Anima-to-anima messages never have a human item; skip the
                # timeline scan for the bulk of inbox traffic.
                continue
            refs = [msg.id]
            if board_post_id:
                refs.append(str(board_post_id))
            for ref in refs:
                human = find_human_item(str(ref) if ref else None)
                human_id = str(human.get("id") or "") if human else ""
                if not human or not human_id or human_id in answered:
                    continue
                answered.add(human_id)
                record_answered(
                    anima=anima_name,
                    person=str(human.get("from") or ""),
                    text=text,
                    via=human.get("via"),
                    about=human_id,
                )
    except Exception:
        logger.warning(
            "[%s] Failed to record inbox answers on the timeline",
            anima_name,
            exc_info=True,
        )


def _run_trigger_entries(items: list[InboxItem]) -> tuple[dict[str, str], ...]:
    """Describe the inbox messages that triggered this run.

    The entries are exported to tool subprocesses so Board posts and DMs can
    record which message they answer without asking the Anima to do anything.
    """
    triggers: list[dict[str, str]] = []
    for item in items:
        msg = item.msg
        trigger = {"id": msg.id, "from": msg.from_person, "type": msg.type}
        if msg.thread_id:
            trigger["thread_id"] = msg.thread_id
        meta = msg.meta if isinstance(msg.meta, dict) else {}
        for key in ("board_channel", "board_post_id"):
            value = meta.get(key)
            if isinstance(value, str) and value:
                trigger[key] = value
        triggers.append(trigger)
    return tuple(triggers)


async def _append_episode_off_loop(memory: Any, episode: str, *, origin: str) -> None:
    """Append an episode without blocking the async inbox event loop."""
    await asyncio.to_thread(memory.append_episode, episode, origin=origin)


def _truncate_with_thread_ctx(
    content: str,
    *,
    ctx_budget: int = _THREAD_CTX_BUDGET,
    body_budget: int = _MSG_BODY_BUDGET,
) -> str:
    """Truncate content while preserving the user message after thread context.

    When ``[Thread context]...[/Thread context]`` markers are present,
    the context portion is truncated to *ctx_budget* characters and the
    actual user message is kept up to *body_budget* characters.  Without
    markers, the whole content is truncated to *body_budget*.
    """
    m = _RE_THREAD_CTX.match(content)
    if not m:
        return content[:body_budget]
    ctx_part = m.group(1)
    body_part = content[m.end() :]
    if len(ctx_part) > ctx_budget:
        ctx_part = ctx_part[:ctx_budget].rstrip() + "...\n"
    return ctx_part + body_part[:body_budget]


def _extract_user_body(content: str) -> str:
    """Return message body without leading thread-context wrapper."""
    m = _RE_THREAD_CTX.match(content)
    if not m:
        return content.strip()
    return content[m.end() :].strip()


def _is_self_task_completion_notice(msg: Any, anima_name: str) -> bool:
    """True for self-authored task completion chatter that can be deferred."""
    if getattr(msg, "source", "") != "anima":
        return False
    if getattr(msg, "from_person", "") != anima_name:
        return False
    meta = getattr(msg, "meta", None)
    if isinstance(meta, dict) and "event" in meta:
        return meta.get("event") == "task_completed"
    body = _extract_user_body(getattr(msg, "content", ""))
    return body.startswith("タスク「") and "が完了しました" in body


def _is_auto_response_enabled() -> bool:
    """Check if Slack auto-response is enabled in config."""
    try:
        from core.config.models import load_config

        cfg = load_config()
        return cfg.external_messaging.slack.auto_response
    except Exception:
        return False


def _is_auto_response_enabled_discord() -> bool:
    """Check if Discord auto-response is enabled in config."""
    try:
        from core.config.models import load_config

        cfg = load_config()
        return cfg.external_messaging.discord.auto_response
    except Exception:
        return False


def _build_reply_instruction(m: Any) -> str:
    """Build platform-specific reply instruction metadata for external messages.

    Returns a formatted ``[reply_instruction: ...]`` line that the LLM can
    copy-paste to reply via the correct platform, channel, and thread.

    When Slack ``auto_response`` is enabled, returns an ``[auto_reply: ...]``
    annotation instead, telling the LLM that the reply will be sent
    automatically and it should NOT run the Slack CLI reply command.

    When intent is ``observe``, returns an observation-only annotation
    discouraging the LLM from taking action.
    """
    if m.source == "slack":
        if getattr(m, "intent", "") == "observe":
            return f"  [{t('slack.observe_only_hint')}]"

        if _is_auto_response_enabled():
            return "  [auto_reply: Slack返信は自動送信されます。animaworks-tool slack sendを実行する必要はありません]"

        mention = f"<@{m.external_user_id}> " if m.external_user_id else ""
        thread_id = m.external_thread_ts or m.source_message_id
        cmd = f"animaworks-tool slack send {m.external_channel_id} '{mention}{{返信内容}}'"
        if thread_id:
            cmd += f" --thread {thread_id}"
        return f"  [reply_instruction: {cmd}]"

    if m.source == "discord":
        if _is_auto_response_enabled_discord():
            return f"  [auto_reply: {t('discord.auto_reply_instruction')}]"

        mention = f"<@{m.external_user_id}> " if m.external_user_id else ""
        reply_placeholder = t("inbox.reply_placeholder")
        parts = [
            "use tool discord_channel_post with",
            f'channel_id="{m.external_channel_id}"',
            f'text="{mention}{reply_placeholder}"',
        ]
        return f"  [reply_instruction: {', '.join(parts)}]"

    if m.source == "chatwork":
        cmd = f"animaworks-tool chatwork send {m.external_channel_id} '{{返信内容}}'"
        return f"  [reply_instruction: {cmd}]"

    return ""


# ── Delegation DM framework-level helpers ────────────────────

_RE_TASK_ID = re.compile(r"(?:タスクID|Task ID):\s*([a-f0-9]{12})")


def _extract_task_id(msg: Any) -> str | None:
    """Extract task_id from Message meta (preferred) or content regex fallback."""
    if hasattr(msg, "meta") and isinstance(msg.meta, dict):
        tid = msg.meta.get("task_id")
        if tid:
            return tid
    m = _RE_TASK_ID.search(getattr(msg, "content", ""))
    return m.group(1) if m else None


def _split_delegation_items(
    inbox_items: list[InboxItem],
    messages: list[Any],
) -> tuple[list[InboxItem], list[InboxItem]]:
    """Split inbox items into delegation and non-delegation groups.

    Delegation items where task_id cannot be extracted are kept in
    non-delegation (safe fallback: let LLM handle them).
    """
    delegation: list[InboxItem] = []
    non_delegation: list[InboxItem] = []
    for item in inbox_items:
        if item.msg.intent == "delegation" and _extract_task_id(item.msg):
            delegation.append(item)
        else:
            non_delegation.append(item)
    return delegation, non_delegation


def _check_task_state(anima_dir: Path, task_id: str) -> str:
    """Inspect canonical status; result files are artifacts, not completion proof."""
    from core.tasks.queue import TaskQueueManager

    entry = TaskQueueManager(anima_dir, read_only=True).get_task_by_id(task_id)
    if entry is None:
        return "missing"
    return {"done": "completed", "cancelled": "terminal", "in_progress": "processing"}.get(entry.status, "pending")


async def _handle_delegation_dms(anima_mixin: Any, delegation_items: list[InboxItem]) -> list[InboxItem]:
    """Handle delegation DMs at framework level without involving LLM.

    Checks task state and either archives (task exists/completed) or
    rescues (regenerates pending file) for each delegation DM.
    """
    anima_dir = anima_mixin.anima_dir
    unresolved: list[InboxItem] = []

    for item in delegation_items:
        msg = item.msg
        task_id = _extract_task_id(msg)
        if not task_id:
            continue  # should not happen (filtered in _split_delegation_items)

        state = _check_task_state(anima_dir, task_id)

        if state == "missing":
            # A DM is not an executable input. Let the normal inbox handler
            # ask the sender about the missing record; never guess constraints.
            unresolved.append(item)
            continue
        else:
            logger.info(
                "[%s] Delegation DM handled at framework level: task=%s state=%s from=%s",
                anima_mixin.name,
                task_id,
                state,
                msg.from_person,
            )

        # Record episode for the delegation DM (same as regular inbox messages)
        _msg_ts = now_local().strftime("%H:%M")
        _episode = (
            t(
                "anima.msg_received_episode",
                ts=_msg_ts,
                from_person=msg.from_person,
                content=_truncate_with_thread_ctx(msg.content, body_budget=1000),
            )
            + "\n"
        )
        try:
            await _append_episode_off_loop(anima_mixin.memory, _episode, origin=ORIGIN_ANIMA)
        except Exception:
            logger.debug(
                "[%s] Failed to record delegation DM episode from %s",
                anima_mixin.name,
                msg.from_person,
                exc_info=True,
            )

        # Activity log
        await anima_mixin._activity.alog(
            "message_received",
            content=msg.content,
            summary=f"[delegation DM - framework handled, state={state}] {msg.content[:150]}",
            from_person=msg.from_person,
            to_person=anima_mixin.name,
            channel="inbox",
            meta={
                "from_type": msg.source,
                "message_id": msg.id,
                "delegation_state": state,
                "task_id": task_id,
                "trigger": "inbox:delegation",
                "session_type": "inbox",
                "thread_id": _INBOX_THREAD_ID,
            },
            origin=ORIGIN_ANIMA,
            origin_chain=msg.origin_chain if msg.origin_chain else [ORIGIN_ANIMA],
        )

    # Archive delegation DMs immediately
    try:
        anima_mixin.messenger.archive_paths([item for item in delegation_items if item not in unresolved])
    except Exception:
        logger.debug(
            "[%s] Failed to archive delegation DMs",
            anima_mixin.name,
            exc_info=True,
        )
    return unresolved


@dataclass
class InboxResult:
    """Result of inbox message processing."""

    inbox_items: list[InboxItem] = field(default_factory=list)
    messages: list[Any] = field(default_factory=list)
    senders: set[str] = field(default_factory=set)
    unread_count: int = 0
    prompt_parts: list[str] = field(default_factory=list)


class InboxMixin:
    """Mixin: Anima-to-Anima inbox processing, filtering, dedup, archiving."""

    # ── Inbox MSG Immediate Processing ────────────────────────

    async def _undo_failed_inbox_presentation(self: _InboxHost, items: list[InboxItem]) -> None:
        """Provider failure does not consume the unanswered-message limit."""
        path = self.anima_dir / "state" / "inbox_read_counts.json"
        if not items or not path.exists():
            return
        try:
            counts = json.loads(await asyncio.to_thread(path.read_text, encoding="utf-8"))
            if not isinstance(counts, dict):
                return
            for item in items:
                key = item.path.name
                count = counts.get(key)
                if isinstance(count, int) and not isinstance(count, bool):
                    if count > 1:
                        counts[key] = count - 1
                    else:
                        counts.pop(key, None)
            await get_state_writer(self.anima_dir).update_inbox_read_counts(counts)
        except (OSError, ValueError):
            logger.warning("[%s] Failed to restore inbox presentation counters", self.name, exc_info=True)

    async def process_inbox_message(self: _InboxHost) -> CycleResult:
        """Process Anima-to-Anima messages immediately under _inbox_lock.

        Separated from heartbeat to provide instant response to inter-Anima
        messages without triggering the full heartbeat observation cycle.
        """
        self._get_interrupt_event("_inbox").clear()
        logger.info("[%s] process_inbox_message START", self.name)
        started_at = now_local()
        try:
            # Cron runs in a separate task-runner process with its own AgentCore.
            async with self._inbox_lock:
                self._mark_busy_start()
                self._status_slots["inbox"] = "processing"

                inbox_result: InboxResult | None = None
                try:
                    # Resolve the gate before inbox preprocessing so blocked
                    # messages do not advance retry counters.  Framework-only
                    # handlers and fast replies still run below because they do
                    # not start an LLM session.
                    agent = self._agent_for_lane("inbox") if hasattr(self, "_agent_for_lane") else self.agent
                    inbox_budget = getattr(agent.model_config, "token_budget_monthly", None)
                    budget_result = None
                    if isinstance(inbox_budget, int) and not isinstance(inbox_budget, bool):
                        budget_result = agent._check_monthly_token_budget(
                            trigger="inbox",
                            model_config=agent.model_config,
                        )
                        if inspect.isawaitable(budget_result):
                            budget_result = await budget_result

                    await self._activity.alog(
                        "inbox_processing_start",
                        summary=t("anima.inbox_start"),
                        meta={"session_type": "inbox", "thread_id": _INBOX_THREAD_ID},
                    )

                    inbox_result = await self._process_inbox_messages(track_retries=budget_result is None)
                    _record_board_mention_picks(
                        getattr(self, "shared_dir", None),
                        self.name,
                        inbox_result.inbox_items,
                    )

                    if inbox_result.unread_count == 0:
                        if inbox_result.inbox_items:
                            await self._archive_processed_messages(
                                inbox_result.inbox_items,
                                inbox_result.senders,
                                set(),
                            )
                        logger.info("[%s] process_inbox_message: no messages", self.name)
                        return CycleResult(
                            trigger="inbox",
                            action="idle",
                            summary="No unread messages",
                        )

                    senders_str = ", ".join(inbox_result.senders)
                    trigger = f"inbox:{senders_str}"

                    if budget_result is not None:
                        await self._activity.alog(
                            "inbox_processing_end",
                            summary=budget_result.summary,
                            meta={
                                "senders": list(inbox_result.senders),
                                "count": inbox_result.unread_count,
                                "trigger": "inbox",
                                "session_type": "inbox",
                                "thread_id": _INBOX_THREAD_ID,
                            },
                        )
                        return budget_result

                    messages_text = "\n\n".join(inbox_result.prompt_parts)
                    prompt = load_prompt(
                        "inbox_message",
                        messages=messages_text,
                    )

                    # Suppress only the channels that triggered board_mention replies
                    suppression_channels = _board_mention_suppression_channels(inbox_result.inbox_items)
                    run_trigger_entries = _run_trigger_entries(inbox_result.inbox_items)
                    from core.tooling.handler import (
                        active_session_type,
                        run_triggers,
                        suppress_board_fanout_channels,
                    )

                    agent_session_acquired = False
                    agent_session_lock = None
                    agent_session_context = None
                    if hasattr(self, "_agent_session_context"):
                        agent_session_context = self._agent_session_context("inbox")
                    else:
                        agent_session_lock = getattr(self, "_agent_session_lock", None)
                    if isinstance(agent_session_lock, asyncio.Lock):
                        await agent_session_lock.acquire()
                        agent_session_acquired = True
                    elif agent_session_context is not None:
                        await agent_session_context.__aenter__()
                        agent_session_acquired = True
                    agent.set_interrupt_event(self._get_interrupt_event("_inbox"))
                    _fanout_token = (
                        suppress_board_fanout_channels.set(suppression_channels) if suppression_channels else None
                    )
                    _run_triggers_token = run_triggers.set(run_trigger_entries)
                    _session_token = agent._tool_handler.set_active_session_type("inbox")
                    agent._tool_handler._trigger = trigger

                    # Set session origin from the most untrusted message
                    _batch_origins: list[str] = []
                    _batch_chains: list[str] = []
                    for item in inbox_result.inbox_items:
                        m = item.msg
                        _msg_origin = _SOURCE_TO_ORIGIN.get(m.source, ORIGIN_UNKNOWN)
                        _batch_origins.append(_msg_origin)
                        _batch_chains.extend(m.origin_chain if m.origin_chain else [_msg_origin])
                    _unique_chains = list(dict.fromkeys(_batch_chains))
                    _worst_origin = min(
                        _batch_origins or [ORIGIN_ANIMA],
                        key=lambda o: {"untrusted": 0, "medium": 1, "trusted": 2}.get(resolve_trust(o), 0),
                    )
                    agent._tool_handler.set_session_origin(_worst_origin, _unique_chains)

                    agent.reset_reply_tracking(session_type="inbox")
                    agent.reset_posted_channels(session_type="inbox")
                    agent.reset_read_paths()

                    journal = StreamingJournal(self.anima_dir, session_type="inbox")
                    await asyncio.to_thread(journal.open, trigger=trigger, from_person=senders_str)

                    accumulated_text = ""
                    result: CycleResult | None = None

                    original_config = agent.model_config
                    bg_config = self._resolve_background_config("inbox")
                    active_config = bg_config or original_config

                    try:

                        async def _run(config):  # noqa: ANN001
                            nonlocal accumulated_text
                            if config is not agent.model_config:
                                agent.update_model_config(config)
                            attempt_text = ""
                            attempt_result: CycleResult | None = None
                            async for chunk in agent.run_cycle_streaming(
                                prompt,
                                trigger=trigger,
                                thread_id=_INBOX_THREAD_ID,
                            ):
                                if chunk.get("type") == "text_delta":
                                    text = chunk.get("text", "")
                                    attempt_text += text
                                    await asyncio.to_thread(journal.write_text, text)
                                if chunk.get("type") == "cycle_done":
                                    attempt_result = CycleResult.model_validate(
                                        {
                                            "trigger": trigger,
                                            "action": "responded",
                                            **chunk.get("cycle_result", {}),
                                        }
                                    )
                            accumulated_text = attempt_text
                            return attempt_result or CycleResult(
                                trigger=trigger,
                                action="responded",
                                summary=attempt_text[:500] or "(no result)",
                            )

                        try:
                            result = await run_with_model_fallback(
                                _run,
                                activity=self._activity,
                                primary_config=active_config,
                                active_config=active_config,
                                channel="inbox",
                            )
                        except Exception as exc:
                            reason, _hint = classify_llm_error(exc)
                            result = CycleResult(
                                trigger=trigger,
                                action="error",
                                stop_kind="stream_error",
                                summary=str(exc),
                                reason=reason.value,
                            )
                        await asyncio.to_thread(journal.finalize, summary=result.summary[:500])
                    finally:
                        if agent.model_config is not original_config:
                            agent.update_model_config(original_config)
                        await asyncio.to_thread(journal.close)
                        if _fanout_token is not None:
                            suppress_board_fanout_channels.reset(_fanout_token)
                        run_triggers.reset(_run_triggers_token)
                        active_session_type.reset(_session_token)
                        if agent_session_acquired:
                            if isinstance(agent_session_lock, asyncio.Lock):
                                agent_session_lock.release()
                            elif agent_session_context is not None:
                                await agent_session_context.__aexit__(None, None, None)
                            agent_session_acquired = False

                    self._last_activity = now_local()
                    cycle_failed = result.action == "error" or bool(result.reason)

                    # Record inbox response separately from the default chat thread.
                    if not cycle_failed and accumulated_text.strip():
                        await self._activity.alog(
                            "response_sent",
                            content=accumulated_text[:2000],
                            to_person=senders_str,
                            channel="inbox",
                            summary=accumulated_text[:200] if accumulated_text else "",
                            meta={
                                "trigger": trigger,
                                "session_type": "inbox",
                                "thread_id": _INBOX_THREAD_ID,
                            },
                        )
                        _record_inbox_answers(inbox_result.inbox_items, self.name, accumulated_text)

                    # ── Slack auto-response: post LLM reply back to Slack ──
                    if not cycle_failed and accumulated_text.strip() and _is_auto_response_enabled():
                        try:
                            from core.messaging.outbound_auto import SlackAutoResponder

                            _auto = SlackAutoResponder()
                            # Build set of channels the LLM already posted to
                            _already = set()
                            for ch in agent._tool_handler.posted_channels_for("inbox"):
                                _already.add(ch)
                            await _auto.on_inbox_response(
                                anima_name=self.name,
                                response_text=accumulated_text,
                                inbox_items=inbox_result.inbox_items,
                                already_posted=_already,
                            )
                        except Exception:
                            logger.warning(
                                "[%s] Slack auto-response failed",
                                self.name,
                                exc_info=True,
                            )

                    # ── Discord auto-response: post LLM reply back to Discord ──
                    if not cycle_failed and accumulated_text.strip() and _is_auto_response_enabled_discord():
                        try:
                            from core.messaging.outbound_auto import DiscordAutoResponder

                            _discord_auto = DiscordAutoResponder()
                            _already_discord: set[str] = set()
                            await _discord_auto.on_inbox_response(
                                anima_name=self.name,
                                response_text=accumulated_text,
                                inbox_items=inbox_result.inbox_items,
                                already_posted=_already_discord,
                            )
                        except Exception:
                            logger.warning(
                                "[%s] Discord auto-response failed",
                                self.name,
                                exc_info=True,
                            )

                    # Archive processed messages — but NOT when the LLM
                    # returned nothing (e.g. SDK empty response due to API
                    # outage / rate limit).  Keeping them lets the next
                    # inbox cycle retry — up to _MAX_INBOX_RETRIES.
                    if cycle_failed:
                        await self._undo_failed_inbox_presentation(inbox_result.inbox_items)
                        logger.warning(
                            "[%s] Inbox LLM cycle failed — messages NOT archived (reason=%s)",
                            self.name,
                            result.reason,
                        )
                    elif accumulated_text.strip() or agent.replied_to:
                        await self._archive_processed_messages(
                            inbox_result.inbox_items,
                            inbox_result.senders,
                            agent.replied_to,
                        )
                    else:
                        _rc_path = self.anima_dir / "state" / "inbox_read_counts.json"
                        _rc: dict[str, int] = {}
                        try:
                            if _rc_path.exists():
                                _rc = json.loads(await asyncio.to_thread(_rc_path.read_text, encoding="utf-8"))
                        except (json.JSONDecodeError, OSError):
                            logger.warning(
                                "[%s] Failed to read inbox_read_counts.json, using empty counts",
                                self.name,
                                exc_info=True,
                            )
                        _all_exhausted = (
                            all(_rc.get(item.path.name, 0) > _MAX_INBOX_RETRIES for item in inbox_result.inbox_items)
                            if inbox_result.inbox_items
                            else False
                        )
                        if _all_exhausted:
                            logger.warning(
                                "[%s] Empty LLM response for inbox — all %d messages exceeded "
                                "%d retries, force-archiving to prevent infinite loop",
                                self.name,
                                len(inbox_result.inbox_items),
                                _MAX_INBOX_RETRIES,
                            )
                            await self._archive_processed_messages(
                                inbox_result.inbox_items,
                                inbox_result.senders,
                                set(),
                            )
                        else:
                            logger.warning(
                                "[%s] Empty LLM response for inbox — messages NOT archived (will retry)",
                                self.name,
                            )

                    await self._activity.alog(
                        "inbox_processing_end",
                        summary=result.summary[:200],
                        meta={
                            "senders": list(inbox_result.senders),
                            "count": inbox_result.unread_count,
                            "trigger": trigger,
                            "session_type": "inbox",
                            "thread_id": _INBOX_THREAD_ID,
                            "status": "failed" if cycle_failed else "completed",
                            "reason": result.reason,
                            "stop_kind": result.stop_kind,
                        },
                    )

                    logger.info(
                        "[%s] process_inbox_message END duration_ms=%d unread=%d",
                        self.name,
                        result.duration_ms,
                        inbox_result.unread_count,
                    )
                    return result

                except Exception as exc:
                    if locals().get("agent_session_acquired"):
                        if isinstance(locals().get("agent_session_lock"), asyncio.Lock):
                            locals()["agent_session_lock"].release()
                        elif locals().get("agent_session_context") is not None:
                            await locals()["agent_session_context"].__aexit__(None, None, None)
                        agent_session_acquired = False
                    logger.exception("[%s] process_inbox_message FAILED", self.name)
                    # A provider/session failure is not acknowledgement of
                    # unread work. The watcher schedules its bounded retry;
                    # retain the original messages for recovery.
                    if inbox_result is not None:
                        await self._undo_failed_inbox_presentation(inbox_result.inbox_items)
                    await self._activity.alog(
                        "error",
                        summary=t("anima.inbox_error", exc=type(exc).__name__),
                        meta={
                            "phase": "process_inbox_message",
                            "error": str(exc)[:200],
                            "session_type": "inbox",
                            "thread_id": _INBOX_THREAD_ID,
                        },
                        safe=True,
                    )
                    raise
                finally:
                    self._status_slots["inbox"] = "idle"
                    self._task_slots["inbox"] = ""
        finally:
            self._notify_lock_released()

    async def _process_inbox_messages(self: _InboxHost, *, track_retries: bool = True) -> InboxResult:
        """Read, deduplicate, format, and record inbox messages.

        Handles MessageDeduplicator, retry counter, episode recording, and
        activity logging.
        """
        if not self.messenger.has_unread():
            return InboxResult()

        inbox_items = self.messenger.receive_with_paths()
        messages = [item.msg for item in inbox_items]
        unread_count = len(messages)
        senders: set[str] = {m.from_person for m in messages}

        # ── Message overflow handling ──
        if track_retries:
            try:
                from core.anima.inbox_overflow import MessageDeduplicator

                dedup = MessageDeduplicator(self.anima_dir)

                critical, non_critical = dedup.split_critical(messages)
                overflow_result = dedup.overflow_to_files(non_critical)
                if inspect.isawaitable(overflow_result):
                    overflow_result = await overflow_result
                non_critical, overflow_count = overflow_result

                messages = critical + non_critical

                if overflow_count:
                    logger.info(
                        "[%s] %d messages overflowed to state/overflow_inbox/",
                        self.name,
                        overflow_count,
                    )

                unread_count = len(messages)
                senders = {m.from_person for m in messages}
            except Exception:
                logger.debug("[%s] Message dedup failed, using original messages", self.name, exc_info=True)

        logger.info(
            "[%s] Processing %d unread messages in heartbeat (senders: %s)",
            self.name,
            unread_count,
            ", ".join(senders),
        )

        # ── Delegation DM framework-level handling ──
        delegation_items, non_delegation_items = _split_delegation_items(inbox_items, messages)
        if delegation_items:
            unresolved = await _handle_delegation_dms(self, delegation_items)
            non_delegation_items.extend(unresolved)
            inbox_items = non_delegation_items
            messages = [item.msg for item in non_delegation_items]
            unread_count = len(messages)
            senders = {m.from_person for m in messages}

        # When a human/external DM is waiting, self-generated task completion
        # notices add latency without helping the reply. Defer them here.
        external_items = [item for item in inbox_items if getattr(item.msg, "source", "") in {"slack", "chatwork"}]
        deferred_internal = [item for item in inbox_items if _is_self_task_completion_notice(item.msg, self.name)]
        if external_items and deferred_internal and len(deferred_internal) < len(inbox_items):
            try:
                archived = self.messenger.archive_paths(deferred_internal)
                logger.info(
                    "[%s] Deferred %d self task notices while prioritizing external inbox",
                    self.name,
                    archived,
                )
            except Exception:
                logger.debug("[%s] Failed to defer self task notices", self.name, exc_info=True)
            inbox_items = [item for item in inbox_items if item not in deferred_internal]
            messages = [item.msg for item in inbox_items]
            unread_count = len(messages)
            senders = {m.from_person for m in messages}

        # ── Retry counter: track how many times each inbox message is presented ──
        _read_counts_path = self.anima_dir / "state" / "inbox_read_counts.json"
        _read_counts: dict[str, int] = {}
        if track_retries:
            try:
                if _read_counts_path.exists():
                    _read_counts = json.loads(await asyncio.to_thread(_read_counts_path.read_text, encoding="utf-8"))
            except Exception:
                _read_counts = {}

            for item in inbox_items:
                key = item.path.name
                _read_counts[key] = _read_counts.get(key, 0) + 1

            # Prune entries for inbox files that no longer exist
            inbox_dir = self.anima_dir.parent.parent / "shared" / "inbox" / self.name
            _read_counts = {k: v for k, v in _read_counts.items() if (inbox_dir / k).exists()}

        # ── Force-archive messages that exceeded retry limit ──
        _stale_items: list[InboxItem] = []
        _kept_items: list[InboxItem] = []
        for item in inbox_items:
            key = item.path.name
            if track_retries and _read_counts.get(key, 0) > _MAX_INBOX_RETRIES:
                _stale_items.append(item)
                _read_counts.pop(key, None)
            else:
                _kept_items.append(item)

        if _stale_items:
            try:
                from core.anima.inbox_overflow import MessageDeduplicator

                dedup_stale = MessageDeduplicator(self.anima_dir)
                for item in _stale_items:
                    dedup_stale._write_overflow_file(item.msg)
                self.messenger.archive_paths(_stale_items)
            except Exception:
                logger.debug(
                    "[%s] Failed to force-archive stale inbox messages",
                    self.name,
                    exc_info=True,
                )
            logger.warning(
                "[%s] Force-archived %d inbox messages exceeding %d retries",
                self.name,
                len(_stale_items),
                _MAX_INBOX_RETRIES,
            )
            inbox_items = _kept_items
            messages = [item.msg for item in _kept_items]
            unread_count = len(messages)
            senders = {m.from_person for m in messages}

        if track_retries:
            try:
                await get_state_writer(self.anima_dir).update_inbox_read_counts(_read_counts)
            except Exception:
                logger.debug("[%s] Failed to write inbox_read_counts", self.name, exc_info=True)

        if not track_retries:
            return InboxResult(
                inbox_items=inbox_items,
                messages=messages,
                senders=senders,
                unread_count=unread_count,
            )

        # Format messages with retry annotations.
        # External body is trust-boundary wrapped; reply_instruction stays outside.
        prompt_parts: list[str] = []
        lines: list[str] = []
        # Fold progress only in the prompt. Keep every original for audit, retries and replies.
        last_report = None
        last_content = None
        for item in inbox_items:
            m = item.msg
            count = _read_counts.get(item.path.name, 1)
            if count >= 2:
                prefix = t("anima.unread_prefix", from_person=m.from_person, count=count)
            else:
                prefix = f"- {m.from_person}: "
            _origin = _SOURCE_TO_ORIGIN.get(m.source, ORIGIN_UNKNOWN)
            _body = wrap_inbox_message(
                _truncate_with_thread_ctx(m.content),
                source=m.source,
                origin=_origin,
                sender=m.external_user_id or None,
            )
            key = report_key(m) if count == 1 else None
            if key and key == last_report:
                if m.content != last_content:
                    lines[-1] += f"\n  ↳ {_body}"
                    last_content = m.content
                continue
            last_report, last_content = key, m.content
            line = f"{prefix}{_body}"
            if m.source in ("slack", "chatwork", "discord") and m.external_channel_id:
                reply_instr = _build_reply_instruction(m)
                if reply_instr:
                    line += f"\n{reply_instr}"
            lines.append(line)
        # Deferred messages (no InboxItem) are appended without counter
        for m in messages:
            if not any(item.msg is m for item in inbox_items):
                _origin = _SOURCE_TO_ORIGIN.get(m.source, ORIGIN_UNKNOWN)
                _body = wrap_inbox_message(
                    _truncate_with_thread_ctx(m.content),
                    source=m.source,
                    origin=_origin,
                    sender=m.external_user_id or None,
                )
                line = f"- {m.from_person}: {_body}"
                if m.source in ("slack", "chatwork", "discord") and m.external_channel_id:
                    reply_instr = _build_reply_instruction(m)
                    if reply_instr:
                        line += f"\n{reply_instr}"
                lines.append(line)
        summary = "\n".join(lines)
        prompt_parts.append(load_prompt("unread_messages", summary=summary))
        if hint := await asyncio.to_thread(_message_wait_hint, self.anima_dir, messages):
            prompt_parts.append(hint)

        # Record received message content to episodes so that
        # inter-Anima communications survive in episodic memory.
        _msg_ts = now_local().strftime("%H:%M")
        _recordable = [m for m in messages if m.type != "ack"]
        if len(_recordable) > 50:
            logger.warning(
                "[%s] DM burst: %d messages, recording first 50",
                self.name,
                len(_recordable),
            )
        for _m in _recordable[:50]:
            _episode = (
                t(
                    "anima.msg_received_episode",
                    ts=_msg_ts,
                    from_person=_m.from_person,
                    content=_truncate_with_thread_ctx(_m.content, body_budget=1000),
                )
                + "\n"
            )
            _ep_origin = _SOURCE_TO_ORIGIN.get(_m.source, ORIGIN_UNKNOWN)
            try:
                await _append_episode_off_loop(self.memory, _episode, origin=_ep_origin)
            except Exception:
                logger.debug(
                    "[%s] Failed to record message episode from %s",
                    self.name,
                    _m.from_person,
                    exc_info=True,
                )

        # Activity log: message received (full content, summary truncated)
        for _m in _recordable[:50]:
            _msg_origin = _SOURCE_TO_ORIGIN.get(_m.source, ORIGIN_UNKNOWN)
            _msg_origin_chain = _m.origin_chain if _m.origin_chain else [_msg_origin]
            _received_meta: dict[str, Any] = {
                "from_type": _m.source,
                "message_id": _m.id,
                "trigger": f"inbox:{_m.from_person}",
                "session_type": "inbox",
                "thread_id": _INBOX_THREAD_ID,
            }
            if _m.type == "board_mention" and isinstance(_m.meta, dict):
                for _key in ("board_channel", "board_post_id"):
                    _value = _m.meta.get(_key)
                    if isinstance(_value, str) and _value:
                        _received_meta[_key] = _value
            await self._activity.alog(
                "message_received",
                content=_m.content,
                summary=_m.content[:200],
                from_person=_m.from_person,
                to_person=self.name,
                channel="inbox",
                meta=_received_meta,
                origin=_msg_origin,
                origin_chain=_msg_origin_chain,
            )

        return InboxResult(
            inbox_items=inbox_items,
            messages=messages,
            senders=senders,
            unread_count=unread_count,
            prompt_parts=prompt_parts,
        )

    async def _archive_processed_messages(
        self: _InboxHost,
        inbox_items: list[InboxItem],
        senders: set[str],
        replied_to: set[str],
    ) -> None:
        """Archive all inbox messages after successful LLM cycle.

        Once the LLM has completed processing, all messages are archived
        unconditionally.  The LLM already decided whether to reply,
        delegate, or take no action — re-presenting the same messages
        would only produce duplicate ``message_received`` log entries.
        """
        total_archived = self.messenger.archive_paths(inbox_items)

        unreplied = senders - replied_to
        if unreplied:
            logger.info(
                "[%s] Archived %d messages (unreplied senders: %s — processed, no retry)",
                self.name,
                total_archived,
                ", ".join(unreplied),
            )
        else:
            logger.info(
                "[%s] Archived %d/%d messages",
                self.name,
                total_archived,
                len(inbox_items),
            )
