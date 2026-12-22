from __future__ import annotations

from core.anima._mixin_protocols import _LifecycleHost

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""LifecycleMixin -- heartbeat orchestration, cron execution.

Extracted from ``core.anima.digital_anima.DigitalAnima`` as a Mixin.  All ``self``
references are resolved at runtime via MRO when mixed into ``DigitalAnima``.
"""

import asyncio
import hashlib
import inspect
import logging
import os
import re
import signal
import time
from contextlib import AsyncExitStack, nullcontext
from typing import Any

from core.execution.fallback_activity import run_with_model_fallback
from core.i18n import t
from core.platform.process import kill_tree, signal_tree, snapshot_descendants, subprocess_session_kwargs
from core.schemas import CycleResult
from core.time_utils import now_local
from core.trust import ORIGIN_SYSTEM

logger = logging.getLogger("animaworks.anima")

_CRON_COMMAND_TIMEOUT_SECONDS = 600.0


async def _kill_cron_command_group(proc: asyncio.subprocess.Process) -> None:
    """Kill and reap a timed-out or cancelled cron command and its descendants."""
    descendants = await asyncio.to_thread(snapshot_descendants, proc.pid)
    if os.name == "nt":
        await asyncio.to_thread(kill_tree, proc.pid, descendants=descendants, include_root=True)
    else:
        await asyncio.to_thread(
            signal_tree,
            proc.pid,
            signal.SIGKILL,
            pgid=proc.pid,
            descendants=descendants,
        )
    try:
        await proc.wait()
    except ProcessLookupError:
        pass


_MAX_THREAD_ID_LEN = 36


def _cron_thread_id(task_name: str) -> str:
    """Return a safe, task-specific session thread id for cron work."""
    safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", task_name)
    thread_id = f"cron-{safe_name}"
    if len(thread_id) <= _MAX_THREAD_ID_LEN and task_name.isascii():
        return thread_id
    # The state writer accepts at most 36 chars, and non-ASCII names collapse to
    # underscores, so long or non-ASCII names get a stable hash suffix.
    digest = hashlib.sha1(task_name.encode("utf-8")).hexdigest()[:10]
    head = safe_name.strip("_")[: _MAX_THREAD_ID_LEN - len("cron--") - len(digest)].rstrip("_")
    return f"cron-{head}-{digest}" if head else f"cron-{digest}"


def _agent_for_lane(owner: Any, lane: str):
    getter = getattr(owner, "_agent_for_lane", None)
    if callable(getter):
        return getter(lane)
    return owner.agent


def _agent_session_context(owner: Any, lane: str = "background"):
    getter = getattr(owner, "_agent_session_context", None)
    if callable(getter):
        return getter(lane)
    lock = getattr(owner, "_agent_session_lock", None)
    if isinstance(lock, asyncio.Lock):
        return lock
    return nullcontext()


class LifecycleMixin:
    """Mixin: heartbeat orchestration, cron task execution."""

    async def _keepalive_while_busy(self: _LifecycleHost, interval: float = 60.0) -> None:
        """Periodically update _last_progress_at to prevent busy-hang false positives.

        Start this as a background task during long-running operations (heartbeat,
        cron, etc.) that may not update progress through the normal streaming path.
        """
        try:
            while True:
                await asyncio.sleep(interval)
                if hasattr(self, "_mark_busy_progress"):
                    self._mark_busy_progress()
                else:
                    self._last_progress_at = now_local()
                    self._write_busy_status_sidecar()
        except asyncio.CancelledError:
            pass

    async def run_heartbeat(self: _LifecycleHost, heartbeat_context: dict[str, Any] | None = None) -> CycleResult:
        self._get_interrupt_event("_background").clear()
        # START is logged only after the background lock is held: "START" must mean
        # "running", not "queued behind another background lane".
        logger.info("[%s] run_heartbeat WAITING_LOCK", self.name)
        try:
            async with self._background_lock:
                logger.info("[%s] run_heartbeat START", self.name)
                self._mark_busy_start()
                _keepalive = asyncio.create_task(self._keepalive_while_busy())
                self._status_slots["background"] = "checking"
                self._last_heartbeat = now_local()
                await self._activity.alog("heartbeat_start", summary=t("anima.heartbeat_start"))

                try:
                    if heartbeat_context:
                        parts = await self._build_heartbeat_prompt(heartbeat_context=heartbeat_context)
                    else:
                        parts = await self._build_heartbeat_prompt()
                    if self.messenger.has_unread():
                        logger.warning(
                            "[%s] Unread messages found during heartbeat — "
                            "inbox processing is handled by Path A (process_inbox_message)",
                            self.name,
                        )
                    return await self._run_heartbeat_agent_session(
                        "\n\n".join(parts),
                        _keepalive,
                    )
                except Exception as exc:
                    _unread = 0
                    try:
                        _unread = self.messenger.unread_count()
                    except OSError:
                        pass
                    await self._handle_heartbeat_failure(exc, [], _unread)
                    raise
                finally:
                    self._status_slots["background"] = "idle"
                    self._task_slots["background"] = ""
                    await self._finalize_session_if_ended()
        finally:
            self._notify_lock_released()
            self._trigger_pending_task_execution()

    async def _run_heartbeat_agent_session(
        self: _LifecycleHost,
        heartbeat_text: str,
        keepalive: asyncio.Task[None],
    ) -> CycleResult:
        """Run the heartbeat agent cycle under the background session lane."""
        from core.config.models import load_config as _load_cfg
        from core.tooling.handler import active_session_type

        prior_msgs = self._build_prior_messages(heartbeat_text)
        hard_timeout = _load_cfg().heartbeat.hard_timeout_seconds
        agent = _agent_for_lane(self, "background")
        async with _agent_session_context(self, "background"):
            agent.set_interrupt_event(self._get_interrupt_event("_background"))
            session_token = agent._tool_handler.set_active_session_type("heartbeat")
            agent._tool_handler.set_session_origin(ORIGIN_SYSTEM)
            try:
                cycle = self._execute_heartbeat_cycle(
                    heartbeat_text,
                    [],
                    0,
                    prior_messages=prior_msgs,
                )
                # hard_timeout_seconds == 0 disables forced termination:
                # busy-hang detection (progress-based) remains the safety net.
                if hard_timeout:
                    return await asyncio.wait_for(cycle, timeout=float(hard_timeout))
                return await cycle
            except TimeoutError:
                return await self._handle_hard_timeout(hard_timeout)
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if current is not None and current.cancelling():
                    raise
                logger.warning("[%s] run_heartbeat cancelled by request; runner remains alive", self.name)
                return CycleResult(
                    trigger="heartbeat",
                    action="cancelled",
                    summary="Heartbeat cancelled",
                    duration_ms=0,
                )
            finally:
                active_session_type.reset(session_token)
                keepalive.cancel()

    async def _finalize_session_if_ended(self: _LifecycleHost) -> None:
        """Session-boundary finalize; must not be skippable by cycle timeout/cancel."""
        try:
            from core.memory.conversation.memory import ConversationMemory

            await ConversationMemory(self.anima_dir, self.model_config).finalize_if_session_ended()
        except Exception:
            logger.debug("[%s] finalize_if_session_ended failed", self.name, exc_info=True)

    # ── Hard timeout helper ───────────────────────────────────

    async def _handle_hard_timeout(self: _LifecycleHost, hard_timeout: int) -> CycleResult:
        """Write recovery note and return a timeout CycleResult."""
        logger.warning(
            "[%s] Heartbeat hard timeout (%ds) — forced termination",
            self.name,
            hard_timeout,
        )
        try:
            from core.platform.state_writer import get_state_writer

            await get_state_writer(self.anima_dir).write_recovery_note(
                t("reminder.hb_hard_timeout_recovery", timeout=hard_timeout)
            )
        except Exception:
            logger.debug("[%s] Failed to write timeout recovery note", self.name, exc_info=True)
        self._activity.log(
            "heartbeat_end",
            summary=f"[TIMEOUT] Hard timeout after {hard_timeout}s",
            meta={"status": "timeout", "hard_timeout_s": hard_timeout},
            safe=True,
        )
        return CycleResult(
            trigger="heartbeat",
            action="timeout",
            summary=f"Hard timeout after {hard_timeout}s",
            duration_ms=hard_timeout * 1000,
        )

    async def run_cron_task(
        self: _LifecycleHost,
        task_name: str,
        description: str,
        command_output: str | None = None,
        skills: list[str] | None = None,
    ) -> CycleResult:
        """Execute a cron LLM task with heartbeat-equivalent context.

        Args:
            task_name: Cron task name from cron.md.
            description: Task description/instruction.
            command_output: Optional stdout from a preceding command cron.
            skills: Optional cron skill references from cron.md.
        """
        self._get_interrupt_event("_background").clear()
        logger.info("[%s] run_cron_task WAITING_LOCK task=%s", self.name, task_name)
        from core.tooling.handler import active_session_type

        try:
            async with self._background_lock:
                logger.info("[%s] run_cron_task START task=%s", self.name, task_name)
                self._mark_busy_start()
                _keepalive = asyncio.create_task(self._keepalive_while_busy())
                self._status_slots["background"] = "working"
                self._task_slots["background"] = task_name

                cron_skill_rejections = []
                cron_skill_warnings = []
                prompt = self._build_cron_prompt(
                    task_name,
                    description,
                    command_output=command_output,
                    skills=skills,
                    skill_rejections_out=cron_skill_rejections,
                    skill_warnings_out=cron_skill_warnings,
                )
                if inspect.isawaitable(prompt):
                    prompt = await prompt

                # ── Background model swap ──
                try:
                    agent = _agent_for_lane(self, "background")
                    async with _agent_session_context(self, "background"):
                        agent.set_interrupt_event(self._get_interrupt_event("_background"))
                        _session_token = agent._tool_handler.set_active_session_type("cron")
                        agent._tool_handler.set_session_origin(ORIGIN_SYSTEM)
                        bg_config = self._resolve_background_config("cron")
                        active_config = bg_config or agent.model_config

                        async def _run(config):  # noqa: ANN001
                            return await agent.run_cycle(
                                prompt,
                                trigger=f"cron:{task_name}",
                                thread_id=_cron_thread_id(task_name),
                                model_config_override=config,
                            )

                        try:
                            result = await run_with_model_fallback(
                                _run,
                                activity=self._activity,
                                primary_config=active_config,
                                active_config=active_config,
                                channel="cron",
                            )
                        except asyncio.CancelledError:
                            current = asyncio.current_task()
                            if current is not None and current.cancelling():
                                raise
                            logger.warning(
                                "[%s] run_cron_task cancelled by request; runner remains alive task=%s",
                                self.name,
                                task_name,
                            )
                            return CycleResult(
                                trigger=f"cron:{task_name}",
                                action="cancelled",
                                summary="Cron task cancelled",
                                duration_ms=0,
                            )
                        finally:
                            active_session_type.reset(_session_token)
                    self._last_activity = now_local()

                    # Record cron execution result
                    rejection_dicts = [
                        {"ref": rejection.ref, "reason": rejection.reason} for rejection in cron_skill_rejections
                    ]
                    warning_dicts = [
                        {
                            "ref": warning.ref,
                            "reason": warning.reason,
                            "name": warning.name,
                            "path": warning.path,
                        }
                        for warning in cron_skill_warnings
                    ]
                    result.cron_skill_rejections = rejection_dicts
                    result.cron_skill_warnings = warning_dicts
                    cron_summary = (
                        f"[ERROR:{result.reason or result.stop_kind}] {result.summary}"
                        if result.action == "error"
                        else result.summary
                    )
                    self.memory.append_cron_log(
                        task_name,
                        summary=cron_summary,
                        duration_ms=result.duration_ms,
                        skill_rejections=rejection_dicts,
                    )

                    # Activity log: cron executed
                    cron_entry = await self._activity.alog(
                        "cron_executed",
                        summary=t("anima.cron_task_summary", task=task_name),
                        content=result.summary[:500] if result else "",
                        meta={
                            "task_name": task_name,
                            "duration_ms": result.duration_ms if result else 0,
                            "status": "failed" if result.action == "error" else "completed",
                            "reason": result.reason,
                            "stop_kind": result.stop_kind,
                            "skill_rejections": rejection_dicts,
                            "skill_warnings": warning_dicts,
                        },
                    )

                    # Company timeline: only LLM cron runs that actually did
                    # something.  The noop decision reads the activity log
                    # window [ts - duration_ms, ts], so command-cron output
                    # follow-ups are judged by the same rule.  Command-only
                    # runs never reach this method and are never recorded.
                    from core.hub.timeline_activity import record_cron_activity

                    # Reading the activity window is file I/O; keep it off the
                    # event loop.
                    await asyncio.to_thread(
                        record_cron_activity,
                        self.name,
                        activity=self._activity,
                        cron_entry=cron_entry,
                        task_name=task_name,
                        text=result.summary,
                        failed=result.action == "error",
                        stop_kind=result.stop_kind,
                    )

                    if warning_dicts:
                        await self._activity.alog(
                            "cron_skill_warning",
                            summary=f"Cron skill warnings: {task_name}",
                            meta={
                                "task_name": task_name,
                                "skill_warnings": warning_dicts,
                            },
                        )

                    logger.info(
                        "[%s] run_cron_task END task=%s duration_ms=%d",
                        self.name,
                        task_name,
                        result.duration_ms,
                    )
                    # Preserve current_state.md across normal cron boundaries.
                    # Stale idle cleanup is handled by taskboard housekeeping.
                    self._enforce_state_size_limit()
                    return result
                except Exception as exc:
                    logger.exception(
                        "[%s] run_cron_task FAILED task=%s",
                        self.name,
                        task_name,
                    )
                    try:
                        self.memory.append_cron_log(
                            task_name,
                            summary=f"[ERROR:{type(exc).__name__}] {str(exc)}",
                            duration_ms=0,
                            skill_rejections=[
                                {"ref": rejection.ref, "reason": rejection.reason}
                                for rejection in cron_skill_rejections
                            ],
                        )
                    except Exception:
                        logger.warning("[%s] Failed to append cron error log", self.name, exc_info=True)
                    # Activity log: error (safe=True to prevent double-fault)
                    await self._activity.alog(
                        "error",
                        summary=t("anima.cron_task_error", exc=type(exc).__name__),
                        meta={"phase": "run_cron_task", "error": str(exc)[:200]},
                        safe=True,
                    )
                    raise
                finally:
                    _keepalive.cancel()
                    self._status_slots["background"] = "idle"
                    self._task_slots["background"] = ""
        finally:
            self._notify_lock_released()

    async def run_cron_command(
        self: _LifecycleHost,
        task_name: str,
        *,
        command: str | None = None,
        tool: str | None = None,
        args: dict[str, Any] | None = None,
        env: dict[str, str] | None = None,
        serialize: bool = True,
        dispatcher: list[str] | None = None,
    ) -> dict[str, Any]:
        """Execute a command-type cron task (bash or internal tool).

        Args:
            task_name: Task identifier for logging
            command: Bash command to execute (mutually exclusive with tool)
            tool: Internal tool name (mutually exclusive with command)
            args: Tool arguments (only used with tool)
            env: Optional command environment; ``None`` inherits the current environment.
            serialize: Acquire the shared background lock before running the command.

        Returns:
            Dictionary with execution results (exit_code, stdout, stderr, duration_ms)
        """
        logger.info("[%s] run_cron_command WAITING_LOCK task=%s", self.name, task_name)
        start_ms = time.time_ns() // 1_000_000

        stdout = ""
        stderr = ""
        exit_code = 0

        from core.tooling.handler import active_session_type

        try:
            async with AsyncExitStack() as lock_stack:
                if serialize:
                    await lock_stack.enter_async_context(self._background_lock)
                logger.info("[%s] run_cron_command START task=%s", self.name, task_name)
                from core.execution.session.session_context import RuntimeSessionContext, runtime_session_scope

                _runtime_ctx = RuntimeSessionContext.create(
                    session_type="cron",
                    thread_id=_cron_thread_id(task_name),
                    trigger=f"cron:{task_name}",
                )
                active_commands = getattr(self, "_active_cron_commands", None)
                if active_commands is None:
                    active_commands = {}
                    self._active_cron_commands = active_commands
                active_key = f"{task_name}:{id(asyncio.current_task())}"
                first_command = not active_commands
                active_commands[active_key] = (task_name, None)
                if first_command:
                    self._mark_busy_start()
                else:
                    mark_progress = getattr(self, "_mark_busy_progress", None)
                    if callable(mark_progress):
                        mark_progress()
                self._status_slots["background"] = "working"
                self._task_slots["background"] = task_name

                proc = None
                try:
                    if command:
                        normalized_command = command.strip()
                        if os.name == "nt":
                            if set(normalized_command) == {"="}:
                                stderr = f"Blocked suspicious cron command on Windows: {command}"
                                exit_code = 1
                                logger.warning(
                                    "[%s] Skipping suspicious cron command on Windows: %s",
                                    self.name,
                                    command,
                                )
                                self._last_activity = now_local()
                                return {
                                    "task": task_name,
                                    "exit_code": exit_code,
                                    "stdout": "",
                                    "stderr": stderr,
                                    "duration_ms": (time.time_ns() // 1_000_000) - start_ms,
                                }
                            if normalized_command.startswith("/") and not normalized_command.startswith("//"):
                                stderr = f"Blocked POSIX-only cron command on Windows: {command}"
                                exit_code = 1
                                logger.warning(
                                    "[%s] Skipping POSIX-only cron command on Windows: %s",
                                    self.name,
                                    command,
                                )
                                self._last_activity = now_local()
                                return {
                                    "task": task_name,
                                    "exit_code": exit_code,
                                    "stdout": "",
                                    "stderr": stderr,
                                    "duration_ms": (time.time_ns() // 1_000_000) - start_ms,
                                }
                        # Execute bash command
                        logger.debug("[%s] Executing bash: %s", self.name, command)
                        spawn_proc = asyncio.create_subprocess_exec if dispatcher else asyncio.create_subprocess_shell
                        proc = await spawn_proc(
                            *(dispatcher or [command]),
                            stdout=asyncio.subprocess.PIPE,
                            stderr=asyncio.subprocess.PIPE,
                            env=env,
                            **subprocess_session_kwargs(),
                        )
                        active_commands[active_key] = (task_name, proc.pid)
                        mark_progress = getattr(self, "_mark_busy_progress", None)
                        if callable(mark_progress):
                            mark_progress()
                        try:
                            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                                proc.communicate(),
                                timeout=_CRON_COMMAND_TIMEOUT_SECONDS,
                            )
                        except TimeoutError:
                            logger.warning(
                                "[%s] Cron command '%s' timed out after %.0fs, killing process group",
                                self.name,
                                task_name,
                                _CRON_COMMAND_TIMEOUT_SECONDS,
                            )
                            await _kill_cron_command_group(proc)
                            stderr = f"TimeoutError: cron command exceeded {_CRON_COMMAND_TIMEOUT_SECONDS:g}s limit"
                            exit_code = 1
                        else:
                            stdout = stdout_bytes.decode("utf-8", errors="replace")
                            stderr = stderr_bytes.decode("utf-8", errors="replace")
                            exit_code = proc.returncode or 0

                    elif tool:
                        # Execute internal tool via ToolHandler
                        logger.debug("[%s] Executing tool: %s", self.name, tool)
                        agent = _agent_for_lane(self, "background")
                        async with _agent_session_context(self, "background"):
                            agent._tool_handler.bind_runtime_session(_runtime_ctx)
                            _session_token = agent._tool_handler.set_active_session_type("cron")
                            agent._tool_handler.set_session_origin(ORIGIN_SYSTEM)
                            try:
                                with runtime_session_scope(_runtime_ctx):
                                    result = agent._tool_handler.handle(tool, args or {})
                            finally:
                                active_session_type.reset(_session_token)
                        stdout = str(result)
                        exit_code = 0

                    else:
                        stderr = "Neither command nor tool specified"
                        exit_code = 1

                    self._last_activity = now_local()

                except Exception as exc:
                    stderr = f"{type(exc).__name__}: {exc}"
                    exit_code = 1
                    logger.exception("[%s] run_cron_command FAILED task=%s", self.name, task_name)
                    # Activity log: error (safe=True to prevent double-fault)
                    await self._activity.alog(
                        "error",
                        summary=t("anima.cron_cmd_error", exc=type(exc).__name__),
                        meta={"phase": "run_cron_command", "error": str(exc)[:200]},
                        safe=True,
                    )
                finally:
                    if proc is not None and proc.returncode is None:
                        await _kill_cron_command_group(proc)
                    active_commands.pop(active_key, None)
                    if active_commands:
                        remaining = list(active_commands.values())[-1][0]
                        self._status_slots["background"] = "working"
                        self._task_slots["background"] = remaining
                        mark_progress = getattr(self, "_mark_busy_progress", None)
                        if callable(mark_progress):
                            mark_progress()
                    else:
                        self._status_slots["background"] = "idle"
                        self._task_slots["background"] = ""

            duration_ms = (time.time_ns() // 1_000_000) - start_ms

            # Log to cron_log with command-specific format
            await asyncio.to_thread(
                self.memory.append_cron_command_log,
                task_name,
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
                duration_ms=duration_ms,
            )

            # Activity log: cron command executed (intentionally logs even on
            # failure — exit_code captures the error state, unlike run_cron_task
            # which re-raises and never reaches this point on error)
            await self._activity.alog(
                "cron_executed",
                summary=t("anima.cron_cmd_summary", task=task_name),
                meta={"task_name": task_name, "exit_code": exit_code, "command": command or "", "tool": tool or ""},
            )

            logger.info(
                "[%s] run_cron_command END task=%s exit_code=%d duration_ms=%d",
                self.name,
                task_name,
                exit_code,
                duration_ms,
            )

            return {
                "task": task_name,
                "exit_code": exit_code,
                "stdout": stdout[:1000],  # Preview for response
                "stderr": stderr[:1000],
                "duration_ms": duration_ms,
            }

        finally:
            self._notify_lock_released()
