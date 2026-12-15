from __future__ import annotations

from core.anima._mixin_protocols import _HeartbeatHost

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""HeartbeatMixin -- heartbeat/cron prompt construction and cycle execution.

Extracted from ``core.anima.digital_anima.DigitalAnima`` as a Mixin.  All ``self``
references are resolved at runtime via MRO when mixed into ``DigitalAnima``.
"""

import asyncio
import contextlib
import hashlib
import inspect
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from core.execution.fallback_activity import run_with_model_fallback
from core.i18n import t
from core.memory.conversation.memory import ConversationMemory
from core.memory.conversation.streaming_journal import StreamingJournal
from core.messaging.messenger import InboxItem
from core.paths import load_prompt
from core.platform.state_writer import get_state_writer, is_task_runner_process, run_writer_sync
from core.schemas import CycleResult, TaskEntry
from core.skills.cron_context import SkillContextRejection, SkillContextWarning
from core.time_utils import ensure_aware, now_iso, now_local

logger = logging.getLogger("animaworks.anima")


def _cleanup_orphaned_heartbeat_journal(anima_dir: Path) -> bool:
    """Remove a stale heartbeat journal and report whether one was found."""
    if not StreamingJournal.has_orphan(anima_dir, session_type="heartbeat"):
        return False
    StreamingJournal.confirm_recovery(anima_dir, session_type="heartbeat")
    return True


def _heartbeat_config_int(name: str, default: int) -> int:
    """Read an int heartbeat setting, falling back to *default* on any doubt."""
    try:
        from core.config.models import load_config

        value = getattr(load_config().heartbeat, name, default)
    except Exception:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return value


def _build_stale_task_scoreboard(anima_dir: Path, name: str, tasks: list[TaskEntry] | None = None) -> str | None:
    """Build the oldest-first non-terminal task scoreboard for heartbeat."""
    try:
        from core.tasks.queue import TaskQueueManager

        now = now_local()
        rows: list[tuple[bool, float, str]] = []
        if tasks is None:
            tasks = TaskQueueManager(anima_dir, read_only=True).get_all_active()
        for task in tasks:
            if task.status == "delegated" or task.meta.get("waiting_for"):
                continue
            try:
                elapsed_seconds = max(
                    0.0,
                    (now - ensure_aware(datetime.fromisoformat(task.updated_at or task.ts))).total_seconds(),
                )
            except (TypeError, ValueError):
                elapsed_seconds = -1.0
            marker = "⚠️ " if elapsed_seconds > 24 * 60 * 60 else ""
            hours = max(0, int(elapsed_seconds // 3600))
            summary = task.summary.replace("\n", " ")[:80]
            human = task.source == "human"
            row = f"- {marker}{task.task_id[:12]} | {task.status} | {hours}h | {summary}"
            rows.append((human, elapsed_seconds, row + (" 🔴" if human else "")))

        if not rows:
            return None
        rows.sort(key=lambda row: (row[0], row[1]), reverse=True)
        overflow = len(rows) - 20
        return load_prompt(
            "fragments/stale_task_scoreboard",
            tasks="\n".join(row for _, _, row in rows[:20]),
            overflow=f"\n- {t('heartbeat.stale_task_overflow', count=overflow)}" if overflow > 0 else "",
        )
    except Exception:
        logger.debug("[%s] Failed to build stale task scoreboard", name, exc_info=True)
        return None


async def _build_cron_rejected_notice_async(anima_dir: Path, name: str) -> str | None:
    """Return a notice once for each distinct rejected-cron list."""
    registration_path = anima_dir / "state" / "cron_registration.json"
    marker_path = anima_dir / "state" / "cron_rejected_notice.sha256"
    try:
        registration = json.loads(registration_path.read_text(encoding="utf-8"))
        rejected = registration.get("rejected") if isinstance(registration, dict) else None
        if not isinstance(rejected, list):
            return None
        digest = hashlib.sha256(
            json.dumps(rejected, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if marker_path.is_file() and marker_path.read_text(encoding="utf-8").strip() == digest:
            return None
        notice = None
        if rejected:
            jobs = "\n".join(
                f"- {item.get('name', '(unnamed)')}: {item.get('reason', 'unknown reason')}"
                for item in rejected
                if isinstance(item, dict)
            )
            notice = load_prompt("fragments/cron_rejected_notice", rejected_jobs=jobs)
        await get_state_writer(anima_dir).mark_cron_rejected_notice(digest)
        return notice
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        logger.debug("[%s] Failed to build rejected cron notice", name, exc_info=True)
        return None
    except Exception:
        logger.warning("[%s] Failed to persist rejected cron notice marker", name, exc_info=True)
        return None


def _build_cron_rejected_notice(anima_dir: Path, name: str) -> str | None | Any:
    """Synchronous compatibility wrapper; task-runner callers await it."""
    operation = _build_cron_rejected_notice_async(anima_dir, name)
    if is_task_runner_process():
        return operation
    return run_writer_sync(get_state_writer(anima_dir), operation)


class HeartbeatMixin:
    """Mixin: heartbeat/cron prompt building, cycle execution, failure handling."""

    # ── Background model resolution ──────────────────────────

    def _resolve_background_config(self: _HeartbeatHost, channel: str = "background") -> ModelConfig | None:  # noqa: F821
        """Resolve the background lane through the common route selection."""
        from core.config.model_config import resolve_model_selection
        from core.config.models import load_config
        from core.execution.fallback_activity import log_model_fallback
        from core.schemas import ModelConfig

        main_config = self.agent.model_config
        if not isinstance(main_config, ModelConfig):
            return main_config
        selection = resolve_model_selection(main_config, lane="background", config=load_config())
        activity = getattr(self, "_activity", None)
        if activity is not None:
            log_model_fallback(
                activity,
                selection.primary,
                selection.effective,
                channel=channel,
                phase="preflight",
            )
        return None if selection.effective is main_config else selection.effective

    # ── Heartbeat inputs ─────────────────────────────────────

    def _configured_heartbeat_model(self: _HeartbeatHost) -> str:
        """Return the model the heartbeat lane is configured to use (before fallback)."""
        agent = getattr(self, "agent", None)
        main_config = getattr(agent, "model_config", None)
        try:
            from core.config.model_config import resolve_model_selection
            from core.config.models import load_config
            from core.schemas import ModelConfig

            if isinstance(main_config, ModelConfig):
                selection = resolve_model_selection(
                    main_config,
                    lane="background",
                    config=load_config(),
                    apply_fallback=False,
                )
                return selection.primary.model
        except Exception:
            logger.debug("[%s] Failed to resolve the heartbeat model", getattr(self, "name", "?"), exc_info=True)
        model = getattr(main_config, "model", "")
        return model if isinstance(model, str) else ""

    async def _build_heartbeat_main_part(
        self: _HeartbeatHost,
        hb_config: str,
        heartbeat_context: dict[str, Any],
        tasks: list[TaskEntry] | None,
    ) -> str:
        """Render heartbeat.md from the inputs the harness computes."""
        from core.anima.heartbeat_inputs import (
            build_digest,
            extract_objectives,
            human_quota,
            previous_heartbeat_start,
            read_digest_state,
            render_digest_command,
            render_initiatives,
            render_wake_reason,
            task_snapshot,
        )
        from core.config.model_mode import resolve_harness_profile

        activity = getattr(self, "_activity", None)
        since = previous_heartbeat_start(activity) if activity is not None else None
        previous_tasks = read_digest_state(self.anima_dir).get("tasks")
        if not isinstance(previous_tasks, dict):
            previous_tasks = None
        current_tasks = task_snapshot(tasks, previous_tasks) if tasks is not None else None
        digest = build_digest(
            self.anima_dir,
            activity,
            since=since,
            previous_tasks=previous_tasks,
            current_tasks=current_tasks,
            max_chars=_heartbeat_config_int("digest_max_chars", 3000),
        )
        if current_tasks is not None:
            try:
                await get_state_writer(self.anima_dir).save_heartbeat_digest_state(
                    {"ts": now_iso(), "tasks": current_tasks}
                )
            except Exception:
                logger.debug("[%s] Failed to save the digest task snapshot", self.name, exc_info=True)
        command_part = render_digest_command(heartbeat_context.get("digest_command"))
        if command_part:
            digest = f"{digest}\n{command_part}"

        objectives = extract_objectives(hb_config) if hb_config else load_prompt("heartbeat_default_checklist")
        initiatives, top_initiative = render_initiatives(self.anima_dir)
        per_day = _heartbeat_config_int("human_messages_per_day", 2)
        used, remaining = human_quota(activity, per_day) if activity is not None else (0, per_day)
        profile = resolve_harness_profile(self._configured_heartbeat_model())
        steps = load_prompt(
            "fragments/heartbeat_steps_lean" if profile == "lean" else "fragments/heartbeat_steps_full",
            top_initiative=top_initiative or "-",
        ).strip()
        return load_prompt(
            "heartbeat",
            wake_reason=render_wake_reason(heartbeat_context.get("wake")),
            since=t("heartbeat.since_label", ts=since.strftime("%m/%d %H:%M")) if since else t("heartbeat.no_previous"),
            digest=digest,
            objectives=objectives or t("heartbeat.objectives_missing"),
            initiatives=initiatives,
            human_quota=t("heartbeat.human_quota", remaining=remaining, limit=per_day, used=used),
            steps=steps,
        )

    def _get_recent_dialogue_max_age_hours(self: _HeartbeatHost) -> int:
        """Read the heartbeat recent-dialogue freshness window from config."""
        try:
            from core.config.models import load_config

            value = load_config().heartbeat.recent_dialogue_max_age_hours
            if isinstance(value, int) and not isinstance(value, bool):
                return value
        except Exception:
            logger.debug("Could not read heartbeat.recent_dialogue_max_age_hours", exc_info=True)
        return 6

    def _dialogue_is_recent(self: _HeartbeatHost, turns: list[Any]) -> bool:
        """True when the last turn is newer than the configured freshness window.

        Missing or unparseable timestamps default to including the dialogue so
        older callers (and tests) keep working. A window of 0 always includes
        the dialogue.
        """
        max_age_hours = self._get_recent_dialogue_max_age_hours()
        if max_age_hours <= 0:
            return True
        if not turns:
            return True
        ts = getattr(turns[-1], "timestamp", "") or ""
        if not ts:
            return True
        try:
            last_at = ensure_aware(datetime.fromisoformat(str(ts)))
        except (TypeError, ValueError):
            return True
        return (now_local() - last_at).total_seconds() <= max_age_hours * 3600

    # ── Heartbeat private methods ──────────────────────────

    def _build_prior_messages(
        self: _HeartbeatHost,
        prompt_text: str,
    ) -> list[dict[str, Any]] | None:
        """Build prior_messages for A mode, None for S/B."""
        mode = self.agent.execution_mode
        if mode != "a":
            return None
        conv = ConversationMemory(self.anima_dir, self.model_config)
        return conv.build_structured_messages(prompt_text)

    def _build_background_context_parts(self: _HeartbeatHost, include_dialogue: bool = True) -> list[str] | Any:
        """Build shared background context, retaining a sync local adapter."""
        if is_task_runner_process():
            return self._build_background_context_parts_async(include_dialogue)
        writer = get_state_writer(self.anima_dir)
        recovery_content = run_writer_sync(writer, writer.consume_recovery_note())
        notifications = self.drain_background_notifications()
        return self._compose_background_context_parts(include_dialogue, recovery_content, notifications)

    async def _build_background_context_parts_async(
        self: _HeartbeatHost,
        include_dialogue: bool = True,
    ) -> list[str]:
        writer = get_state_writer(self.anima_dir)
        recovery_content = await writer.consume_recovery_note()
        notifications = await writer.consume_background_notifications("all")
        return self._compose_background_context_parts(include_dialogue, recovery_content, notifications)

    def _compose_background_context_parts(
        self: _HeartbeatHost,
        include_dialogue: bool,
        recovery_content: str,
        bg_notifications: list[str],
    ) -> list[str]:
        parts: list[str] = []
        if recovery_content:
            parts.append(load_prompt("fragments/recovery_note_header") + "\n\n" + recovery_content)
            logger.info("[%s] Recovery note loaded and removed", self.name)

        if bg_notifications:
            notif_text = "\n\n".join(bg_notifications)
            parts.append(load_prompt("fragments/bg_task_notification") + "\n\n" + notif_text)

        # Inject recent dialogue context for cross-session continuity
        # Skipped for cron tasks to prevent chat context leaking into scheduled execution
        if include_dialogue:
            try:
                conv_mem = ConversationMemory(self.anima_dir, self.model_config)
                state = conv_mem.load()
                recent_turns = state.turns[-5:] if state.turns else []
                if recent_turns and self._dialogue_is_recent(recent_turns):
                    conv_lines = []
                    for turn in recent_turns:
                        snippet = turn.content[:200]
                        conv_lines.append(f"- [{turn.role}] {snippet}")
                    conv_summary = "\n".join(conv_lines)
                    parts.append(
                        t("agent.recent_dialogue_header")
                        + "\n\n"
                        + t("agent.recent_dialogue_intro")
                        + "\n"
                        + t("agent.recent_dialogue_consider")
                        + "\n\n"
                        + conv_summary
                    )
            except Exception:
                logger.debug("[%s] Failed to load dialogue context", self.name, exc_info=True)

        return parts

    def _get_current_state_max_chars(self: _HeartbeatHost) -> int:
        try:
            from core.config.models import load_config

            return load_config().heartbeat.current_state_max_chars
        except Exception:
            return 0

    def _enforce_state_size_limit(self: _HeartbeatHost) -> None:
        """Hard-trim current_state.md if it exceeds the configured threshold.

        Called after heartbeat completion.  Overflow content is archived
        into today's episode file for traceability.
        Disabled when ``heartbeat.current_state_max_chars`` is 0 (default).
        """
        max_chars = self._get_current_state_max_chars()
        if max_chars <= 0:
            return
        episode_path = None
        with self.memory.state_lock:
            state = self.memory.read_current_state()
            if len(state) <= max_chars:
                return
            trimmed = state[-max_chars:]
            first_nl = trimmed.find("\n")
            if first_nl != -1 and first_nl < max_chars * 0.2:
                trimmed = trimmed[first_nl + 1 :]
            overflow = state[: len(state) - len(trimmed)]
            episode_path = self.memory.append_episode(
                f"## current_state.md overflow archived\n\n{overflow}",
                _defer_index=True,
            )
            if episode_path is None:
                return
            self.memory.update_state(trimmed)
        try:
            self.memory._index_episode_file(episode_path)
        except Exception:
            logger.warning("[%s] Failed to index archived current_state overflow", self.name, exc_info=True)
        logger.info(
            "[%s] current_state.md hard-trimmed: %d → %d chars",
            self.name,
            len(state),
            len(trimmed),
        )

    def _get_heartbeat_md_max_bytes(self: _HeartbeatHost) -> int:
        try:
            from core.config.models import load_config

            return load_config().heartbeat.heartbeat_md_max_bytes
        except Exception:
            return 0

    async def _archive_heartbeat_md_before_cleanup_async(self: _HeartbeatHost) -> str | None:
        return await get_state_writer(self.anima_dir).archive_heartbeat_md_snapshot()

    def _archive_heartbeat_md_before_cleanup(self: _HeartbeatHost) -> str | None:
        """Synchronous compatibility adapter for local callers and tests."""
        writer = get_state_writer(self.anima_dir)
        return run_writer_sync(writer, writer.archive_heartbeat_md_snapshot())

    async def _build_heartbeat_md_cleanup_instruction_async(self: _HeartbeatHost, hb_config: str) -> str | None:
        max_bytes = self._get_heartbeat_md_max_bytes()
        if max_bytes <= 0 or not hb_config:
            return None
        current_bytes = len(hb_config.encode("utf-8"))
        if current_bytes <= max_bytes:
            return None
        logger.info(
            "[%s] HEARTBEAT.md exceeds limit (%d > %d bytes), injecting compaction instruction",
            self.name,
            current_bytes,
            max_bytes,
        )
        archived_path = await self._archive_heartbeat_md_before_cleanup_async()
        archive_notice = t("heartbeat.heartbeat_md_archive_notice", path=archived_path) if archived_path else ""
        return t(
            "heartbeat.heartbeat_md_cleanup_required",
            current_kb=f"{current_bytes / 1024:.1f}",
            max_kb=f"{max_bytes / 1024:.0f}",
            target_kb=f"{max_bytes / 2048:.0f}",
            archive_notice=archive_notice,
        )

    def _build_heartbeat_md_cleanup_instruction(self: _HeartbeatHost, hb_config: str) -> str | None | Any:
        """Return a compaction instruction, using a sync local adapter for tests."""
        if is_task_runner_process():
            return self._build_heartbeat_md_cleanup_instruction_async(hb_config)
        max_bytes = self._get_heartbeat_md_max_bytes()
        if max_bytes <= 0 or not hb_config:
            return None
        current_bytes = len(hb_config.encode("utf-8"))
        if current_bytes <= max_bytes:
            return None
        logger.info(
            "[%s] HEARTBEAT.md exceeds limit (%d > %d bytes), injecting compaction instruction",
            self.name,
            current_bytes,
            max_bytes,
        )
        archived_path = self._archive_heartbeat_md_before_cleanup()
        archive_notice = t("heartbeat.heartbeat_md_archive_notice", path=archived_path) if archived_path else ""
        return t(
            "heartbeat.heartbeat_md_cleanup_required",
            current_kb=f"{current_bytes / 1024:.1f}",
            max_kb=f"{max_bytes / 1024:.0f}",
            target_kb=f"{max_bytes / 2048:.0f}",
            archive_notice=archive_notice,
        )

    async def _build_heartbeat_prompt(
        self: _HeartbeatHost,
        heartbeat_context: dict[str, Any] | None = None,
    ) -> list[str]:
        """Build heartbeat prompt parts.

        The main part (heartbeat.md) carries the harness-computed inputs: wake
        reason, the digest of changes, objectives, initiatives and the human
        quota. Shared background context and the task scoreboard follow.
        """
        hb_config = self.memory.read_heartbeat_config()
        from core.tasks.queue import TaskQueueManager

        try:
            tasks = await asyncio.to_thread(TaskQueueManager(self.anima_dir, read_only=True).list_tasks)
        except Exception:
            logger.debug("[%s] Failed to snapshot tasks for the digest", self.name, exc_info=True)
            tasks = None
        parts = [await self._build_heartbeat_main_part(hb_config, heartbeat_context or {}, tasks)]

        hb_cleanup = self._build_heartbeat_md_cleanup_instruction(hb_config)
        if inspect.isawaitable(hb_cleanup):
            hb_cleanup = await hb_cleanup
        if hb_cleanup:
            parts.append(hb_cleanup)

        cron_notice = _build_cron_rejected_notice(self.anima_dir, self.name)
        if inspect.isawaitable(cron_notice):
            cron_notice = await cron_notice
        if cron_notice:
            parts.append(cron_notice)

        background_parts = self._build_background_context_parts()
        if inspect.isawaitable(background_parts):
            background_parts = await background_parts
        parts.extend(background_parts)

        scoreboard = _build_stale_task_scoreboard(self.anima_dir, self.name, tasks or [])
        if scoreboard:
            parts.append(scoreboard)

        return parts

    def _build_cron_prompt(
        self: _HeartbeatHost,
        task_name: str,
        description: str,
        command_output: str | None = None,
        skills: list[str] | None = None,
        skill_rejections_out: list[SkillContextRejection] | None = None,
        skill_warnings_out: list[SkillContextWarning] | None = None,
    ) -> str | Any:
        """Build a cron prompt using local compatibility or awaited IPC state reads."""
        args = (task_name, description, command_output, skills, skill_rejections_out, skill_warnings_out)
        if is_task_runner_process():
            return self._build_cron_prompt_async(*args)
        background_parts = self._build_background_context_parts(include_dialogue=False)
        return HeartbeatMixin._compose_cron_prompt(
            self,
            task_name,
            description,
            command_output,
            skills,
            skill_rejections_out,
            skill_warnings_out,
            background_context_parts=background_parts,
        )

    async def _build_cron_prompt_async(
        self: _HeartbeatHost,
        task_name: str,
        description: str,
        command_output: str | None = None,
        skills: list[str] | None = None,
        skill_rejections_out: list[SkillContextRejection] | None = None,
        skill_warnings_out: list[SkillContextWarning] | None = None,
    ) -> str:
        background_parts = await self._build_background_context_parts_async(include_dialogue=False)
        return HeartbeatMixin._compose_cron_prompt(
            self,
            task_name,
            description,
            command_output,
            skills,
            skill_rejections_out,
            skill_warnings_out,
            background_context_parts=background_parts,
        )

    def _compose_cron_prompt(
        self: _HeartbeatHost,
        task_name: str,
        description: str,
        command_output: str | None,
        skills: list[str] | None,
        skill_rejections_out: list[SkillContextRejection] | None,
        skill_warnings_out: list[SkillContextWarning] | None,
        *,
        background_context_parts: list[str],
    ) -> str:
        """Build cron task prompt with heartbeat-equivalent context.

        Args:
            task_name: Cron task name from cron.md.
            description: Task description or instruction.
            command_output: Optional stdout from a preceding command-type cron.
            skills: Optional cron skill references from cron.md.
            skill_rejections_out: Optional list populated with rejected skill refs.
        """
        parts: list[str] = []

        # Cron task header
        cron_prompt = load_prompt(
            "cron_task",
            task_name=task_name,
            description=description,
        )
        if cron_prompt:
            parts.append(cron_prompt)

        # Inject command output if this is a follow-up to a command cron
        if command_output:
            parts.append(load_prompt("fragments/command_output", output=command_output))

        if skills:
            from core.skills.cron_context import build_cron_skill_context

            skill_context = build_cron_skill_context(self.anima_dir, skills)
            if skill_rejections_out is not None:
                skill_rejections_out.extend(skill_context.rejections)
            if skill_warnings_out is not None:
                skill_warnings_out.extend(skill_context.warnings)
            rendered = skill_context.render()
            if rendered:
                parts.append(rendered)

        # Shared background context (without dialogue — cron tasks must not inherit chat context)
        parts.extend(background_context_parts)

        return "\n\n".join(parts)

    async def _execute_heartbeat_cycle(
        self: _HeartbeatHost,
        prompt: str,
        inbox_items: list[InboxItem],
        unread_count: int,
        prior_messages: list[dict[str, Any]] | None = None,
    ) -> CycleResult:
        """Write checkpoint, execute agent cycle, record results.

        Args:
            prompt: The heartbeat prompt text.
            inbox_items: Inbox items being processed.
            unread_count: Number of unread messages.
            prior_messages: Structured conversation history for Mode A.

        Returns the CycleResult from the agent execution.
        """
        agent = self._agent_for_lane("background") if hasattr(self, "_agent_for_lane") else self.agent
        # ── Heartbeat Checkpoint ──
        try:
            checkpoint_data = {
                "ts": now_iso(),
                "trigger": "heartbeat",
                "unread_count": unread_count,
            }
            await get_state_writer(self.anima_dir).write_heartbeat_checkpoint(checkpoint_data)
        except Exception:
            logger.debug("[%s] Failed to write heartbeat checkpoint", self.name, exc_info=True)

        # Reset reply tracking before the cycle
        agent.reset_reply_tracking(session_type="heartbeat")
        agent.reset_posted_channels(session_type="heartbeat")
        agent.reset_read_paths()

        accumulated_text = ""
        result: CycleResult | None = None
        cycle_started_at = now_local()

        # Streaming journal for heartbeat crash recovery
        journal = StreamingJournal(self.anima_dir, session_type="heartbeat")
        await asyncio.to_thread(journal.open, trigger="heartbeat")
        journal_finalized = False

        # ── Background model selection ──
        original_config = agent.model_config
        bg_config = self._resolve_background_config("heartbeat")
        active_config = bg_config or original_config

        try:
            from core.config.models import load_config as _load_config_fresh

            _cfg = _load_config_fresh()
            _hb_cfg = _cfg.heartbeat
            _soft_timeout = _hb_cfg.soft_timeout_seconds
            _hard_timeout = _hb_cfg.hard_timeout_seconds
            _full_hard_timeout = getattr(_hb_cfg, "full_profile_hard_timeout_seconds", 900)
            if isinstance(_full_hard_timeout, bool) or not isinstance(_full_hard_timeout, int):
                _full_hard_timeout = 900
            _start = time.monotonic()
            _soft_warned = False
            _hard_exceeded = False
            _hard_used = _hard_timeout
            _last_config = active_config

            async def _run(config):  # noqa: ANN001
                nonlocal accumulated_text, _hard_exceeded, _soft_warned, _hard_used, _last_config
                from core.config.model_mode import resolve_harness_profile

                _last_config = config
                if config is not agent.model_config:
                    agent.update_model_config(config)
                # Full-profile models (a fallback cycle, or nagi) get a real hard
                # timeout even when the global one is off.
                attempt_hard = _hard_timeout
                if resolve_harness_profile(getattr(config, "model", None)) == "full" and _full_hard_timeout:
                    attempt_hard = min(_hard_timeout, _full_hard_timeout) if _hard_timeout else _full_hard_timeout
                _hard_used = attempt_hard
                deadline: asyncio.Timeout | None = (
                    asyncio.timeout(max(1.0, attempt_hard - (time.monotonic() - _start)))
                    if attempt_hard and attempt_hard != _hard_timeout
                    else None
                )
                attempt_text = ""
                attempt_result: CycleResult | None = None
                stream = agent.run_cycle_streaming(
                    prompt,
                    trigger="heartbeat",
                    prior_messages=prior_messages,
                )
                try:
                    async with deadline or contextlib.nullcontext():
                        async for chunk in stream:
                            # ── Timeout checks (Mode A: reminder_queue injection) ──
                            _elapsed = time.monotonic() - _start
                            if _soft_timeout and not _soft_warned and _elapsed > _soft_timeout:
                                _soft_warned = True
                                agent._executor.reminder_queue.push_sync(t("reminder.hb_time_limit"))
                                logger.info(
                                    "[%s] Heartbeat soft timeout reached (%.0fs > %ds)",
                                    self.name,
                                    _elapsed,
                                    _soft_timeout,
                                )
                            if attempt_hard and _elapsed > attempt_hard:
                                _hard_exceeded = True
                                logger.warning(
                                    "[%s] Heartbeat hard timeout reached (%.0fs > %ds) — breaking",
                                    self.name,
                                    _elapsed,
                                    attempt_hard,
                                )
                                break

                            if chunk.get("type") == "text_delta":
                                text = chunk.get("text", "")
                                attempt_text += text
                                await asyncio.to_thread(journal.write_text, text)
                            if chunk.get("type") == "cycle_done":
                                attempt_result = CycleResult.model_validate(
                                    {
                                        "trigger": "heartbeat",
                                        "action": "responded",
                                        **chunk.get("cycle_result", {}),
                                    }
                                )
                except TimeoutError:
                    if deadline is None or not deadline.expired():
                        raise
                    _hard_exceeded = True
                    logger.warning(
                        "[%s] Heartbeat hard timeout reached (%ds, idle stream) — stopping",
                        self.name,
                        attempt_hard,
                    )
                finally:
                    try:
                        await asyncio.wait_for(stream.aclose(), timeout=10)
                    except TimeoutError:
                        logger.warning(
                            "[%s] Timed out closing heartbeat stream after 10 seconds",
                            self.name,
                        )
                    except Exception:
                        logger.warning(
                            "[%s] Failed to close heartbeat stream",
                            self.name,
                            exc_info=True,
                        )
                accumulated_text = attempt_text
                return attempt_result or CycleResult(
                    trigger="heartbeat",
                    action="responded",
                    stop_kind="hard_timeout",
                    summary=attempt_text or "(no result)",
                )

            result = await run_with_model_fallback(
                _run,
                activity=self._activity,
                primary_config=active_config,
                active_config=active_config,
                channel="heartbeat",
            )

            # ── Hard timeout: write recovery note ──
            if _hard_exceeded:
                try:
                    await get_state_writer(self.anima_dir).write_recovery_note(
                        t("reminder.hb_hard_timeout_recovery", timeout=_hard_used)
                    )
                    logger.info("[%s] Hard timeout recovery note saved", self.name)
                except Exception:
                    logger.debug("[%s] Failed to save hard timeout recovery note", self.name, exc_info=True)

            if not journal_finalized:
                await asyncio.to_thread(journal.finalize, summary=result.summary[:500])
                journal_finalized = True

            self._last_activity = now_local()

            # Activity log: heartbeat end, with the heartbeat_done outcome
            _outcome = await self._finish_heartbeat_outcome(cycle_started_at, _last_config)
            _hb_meta: dict[str, Any] = {"outcome": _outcome} if _outcome else {}
            if result.action == "error":
                _hb_meta.update({"status": "failed", "reason": result.reason})
            await self._activity.alog("heartbeat_end", summary=result.summary, meta=_hb_meta)
            _idle = "HEARTBEAT_OK" in (result.summary or "") or (_outcome or {}).get("outcome") == "none"

            # Company timeline: record only runs that actually did something.
            # Same condition as the episode below, plus skip budget-skipped
            # runs where the LLM never started.
            if result.action != "error" and result.summary and not _idle and result.stop_kind != "budget_skipped":
                from core.hub.timeline_activity import record_activity

                record_activity(self.name, via="heartbeat", text=result.summary)

            # Session boundary finalization moved to run_heartbeat()'s finally block,
            # so a hard timeout / cancellation cannot skip it.

            # A-3: Record important heartbeat actions to episodes
            if result.action != "error" and result.summary and not _idle:
                ts = now_local().strftime("%H:%M")
                episode_entry = t(
                    "anima.heartbeat_episode",
                    ts=ts,
                    summary=result.summary[:500],
                )
                if unread_count > 0:
                    episode_entry += t("anima.heartbeat_msgs_processed", count=unread_count)

                try:
                    await asyncio.to_thread(self.memory.append_episode, episode_entry)
                except Exception:
                    logger.debug("[%s] Failed to record heartbeat episode", self.name, exc_info=True)

            logger.info(
                "[%s] run_heartbeat END duration_ms=%d unread_processed=%d",
                self.name,
                result.duration_ms,
                unread_count,
            )
            # Heartbeat completed successfully — remove checkpoint
            if result.action != "error":
                try:
                    await get_state_writer(self.anima_dir).clear_heartbeat_checkpoint()
                except Exception:
                    logger.debug("[%s] Failed to remove heartbeat checkpoint", self.name, exc_info=True)

            # Compact task queue after heartbeat
            try:
                from core.tasks.queue import TaskQueueManager

                _tqm = TaskQueueManager(self.anima_dir)
                _removed = _tqm.compact()
                if _removed:
                    logger.info(
                        "[%s] Task queue compacted after heartbeat: removed %d tasks",
                        self.name,
                        _removed,
                    )
            except Exception:
                logger.debug(
                    "[%s] Task queue compaction failed after heartbeat",
                    self.name,
                    exc_info=True,
                )

            # Keep current_state.md across normal heartbeat boundaries. It is
            # working memory, not a disposable session scratchpad; only trim it
            # when an explicit size limit is configured.
            await asyncio.to_thread(self._enforce_state_size_limit)

            return result
        finally:
            if agent.model_config is not original_config:
                agent.update_model_config(original_config)
            await asyncio.to_thread(journal.close)

    async def _finish_heartbeat_outcome(
        self: _HeartbeatHost,
        cycle_started_at: datetime,
        effective_config: Any,
    ) -> dict[str, Any] | None:
        """Read this cycle's heartbeat_done report and schedule the next wake.

        The requested next wake is honoured only when the effective model is
        lean; a full-profile cycle keeps the regular interval. Never raises.
        """
        try:
            from core.anima.heartbeat_pacing import build_next_wake, current_effective_interval, read_heartbeat_done
            from core.config.model_mode import resolve_harness_profile

            done = read_heartbeat_done(self.anima_dir, since=cycle_started_at)
            if done is None:
                return None
            profile = resolve_harness_profile(getattr(effective_config, "model", None))
            outcome: dict[str, Any] = {
                "outcome": done.get("outcome"),
                "initiative_id": done.get("initiative_id") or "",
                "output_kind": done.get("output_kind") or "draft",
                "empty_steps": done.get("empty_steps") or [],
                "profile": profile,
                "next_wake_minutes": None,
            }
            if profile == "lean":
                record = build_next_wake(
                    done,
                    cycle_started_at=cycle_started_at,
                    interval=current_effective_interval(self.anima_dir),
                    min_minutes=_heartbeat_config_int("min_next_wake_minutes", 20),
                )
                if record is not None:
                    await get_state_writer(self.anima_dir).write_heartbeat_next(record)
                    outcome["next_wake_minutes"] = record["minutes"]
            return outcome
        except Exception:
            logger.warning("[%s] Failed to apply the heartbeat_done report", self.name, exc_info=True)
            return None

    async def _handle_heartbeat_failure(
        self: _HeartbeatHost,
        error: Exception,
        inbox_items: list[InboxItem],
        unread_count: int,
    ) -> None:
        """Keep unread work on failure, log the error, and save recovery state."""
        logger.exception("[%s] run_heartbeat FAILED", self.name)

        # Failed model execution never acknowledges unread requests. Retry
        # cadence remains owned by the scheduler/watcher, not a local loop.

        # Activity log: heartbeat failure (single event to avoid double-fault)
        await self._activity.alog(
            "heartbeat_end",
            summary=f"[ERROR] {type(error).__name__}: {str(error)[:100]}",
            meta={
                "status": "failed",
                "phase": "run_heartbeat",
                "error": str(error)[:200],
            },
            safe=True,
        )

        # ── Save recovery note for next heartbeat ──
        try:
            recovery_content = t(
                "anima.recovery_error_info",
                exc_type=type(error).__name__,
                exc_msg=str(error)[:200],
                ts=now_iso(),
                count=unread_count,
            )
            await get_state_writer(self.anima_dir).write_recovery_note(recovery_content)
            logger.info("[%s] Recovery note saved", self.name)
        except Exception:
            logger.debug("[%s] Failed to save recovery note", self.name, exc_info=True)

        # Clean up orphaned streaming journal in-process so that
        # the next restart does not misreport it as a "crash recovery".
        try:
            cleaned = await asyncio.to_thread(_cleanup_orphaned_heartbeat_journal, self.anima_dir)
            if cleaned:
                logger.info("[%s] Cleaned up orphaned streaming journal", self.name)
        except Exception:
            logger.debug(
                "[%s] Failed to clean up streaming journal",
                self.name,
                exc_info=True,
            )

    # ── run_heartbeat orchestrator ───────────────────────────

    def _trigger_pending_task_execution(self: _HeartbeatHost) -> None:
        """Signal PendingTaskExecutor to check for new tasks.

        Called after heartbeat completion to ensure tasks written
        during planning phase are picked up promptly.
        """
        from core.tasks.wake import request_wake

        request_wake(self.name)
