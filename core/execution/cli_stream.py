from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared L2 execution path for command-line engines.

CLI engines retain their engine-specific command construction and wire-format
adapters. This class owns the common JSONL read boundary and the default
blocking ``execute()`` implementation, which collects the public normalized
``execute_streaming()`` event contract.
"""

import asyncio
import json
import logging
import os
from abc import abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar

from core.execution.base import BaseExecutor, ExecutionResult, TokenUsage, ToolCallRecord
from core.execution.engine_base import GRACEFUL_KILL_WAIT_SECONDS, engine_error_event, engine_error_metadata
from core.execution.events import StreamEvent, as_stream_event, done_event, stream_events, text_delta_event
from core.execution.process_runner import ProcessRunner
from core.execution.watchdog import DEFAULT_EVENT_IDLE_TIMEOUT_SECONDS, wait_for_engine_event
from core.prompt.context import ContextTracker
from core.schemas import ImageData, ModelConfig

logger = logging.getLogger("animaworks.execution.cli_stream")


class CLIStreamExecutor(BaseExecutor):
    """Common L2 implementation for CLI-backed engine streams.

    Subclasses provide their own command, protocol adapter, and ``_stream_events``
    implementation. Event validation, tool evidence, JSONL reading, and
    stream-to-result collection are shared.
    """

    engine_mode: ClassVar[str] = ""
    errors_always_terminal: ClassVar[bool] = True
    event_idle_timeout_seconds: ClassVar[float] = DEFAULT_EVENT_IDLE_TIMEOUT_SECONDS

    workspace_name: ClassVar[str] = ""

    @property
    def supports_streaming(self) -> bool:  # noqa: D102
        return True

    def __init__(
        self,
        model_config: ModelConfig,
        anima_dir: Path,
        tool_registry: list[str] | None = None,
        personal_tools: dict[str, str] | None = None,
        interrupt_event: asyncio.Event | None = None,
    ) -> None:
        super().__init__(model_config, anima_dir, interrupt_event=interrupt_event)
        # CLI tools are supplied through MCP. Accept the factory's uniform arguments
        # without retaining a second tool registry on each executor.
        if self.workspace_name:
            self._workspace = anima_dir / self.workspace_name

    def _cli_env(self) -> dict[str, str]:
        """Provide per-Anima workspace paths and GitHub identity before provider overrides."""
        from core.execution.github_identity import resolve_github_token_env
        from core.execution.workspace_env import update_workspace_env

        env = os.environ.copy()
        update_workspace_env(env, self._anima_dir)
        env.update(resolve_github_token_env(self._anima_dir))
        return env

    @abstractmethod
    async def _stream_events(
        self,
        system_prompt: str,
        prompt: str,
        tracker: ContextTracker,
        images: list[ImageData] | None = None,
        prior_messages: list[dict[str, Any]] | None = None,
        trigger: str = "",
        thread_id: str = "default",
    ) -> AsyncIterator[Mapping[str, Any]]:
        """Yield raw normalized events from the engine-specific adapter."""

    @stream_events
    async def execute_streaming(
        self,
        system_prompt: str,
        prompt: str,
        tracker: ContextTracker,
        images: list[ImageData] | None = None,
        prior_messages: list[dict[str, Any]] | None = None,
        trigger: str = "",
        thread_id: str = "default",
    ) -> AsyncIterator[StreamEvent]:
        """Run the engine stream through common event and tool-evidence hooks."""
        if self.engine_mode == "C":
            async for event in self._stream_events(
                system_prompt,
                prompt,
                tracker,
                images=images,
                prior_messages=prior_messages,
                trigger=trigger,
                thread_id=thread_id,
            ):
                yield event
            return

        from core.execution.tool_evidence import ToolEvidence

        evidence = ToolEvidence(self._anima_dir)
        pending_inputs: dict[str, dict[str, Any]] = {}
        async for raw_event in self._stream_events(
            system_prompt,
            prompt,
            tracker,
            images=images,
            prior_messages=prior_messages,
            trigger=trigger,
            thread_id=thread_id,
        ):
            event = as_stream_event(raw_event)
            tool_id = str(event.get("tool_id") or "")
            tool_name = str(event.get("tool_name") or "unknown")
            if event.get("type") == "tool_start":
                tool_input = event.get("input") or event.get("tool_input") or event.get("tool_detail") or {}
                if isinstance(tool_input, dict):
                    pending_inputs[tool_id] = tool_input
                elif tool_input:
                    pending_inputs[tool_id] = {"input": str(tool_input)}
                else:
                    pending_inputs[tool_id] = {}
            elif event.get("type") == "tool_end":
                evidence.record_tool_call(
                    tool_name,
                    pending_inputs.pop(tool_id, {}),
                    tool_id,
                    str(event.get("result") or event.get("result_summary") or ""),
                    is_error=bool(event.get("is_error", False)),
                )
            yield event

    def _error_metadata(self, message: str) -> dict[str, Any]:
        """Return normalized metadata for this engine's provider error."""
        return engine_error_metadata(
            message,
            mode=self.engine_mode,
            model=self._model_config.model,
            always_terminal=self.errors_always_terminal,
        )

    def _parse_ndjson_event(self, line: str | bytes) -> dict[str, Any] | None:
        """Parse one engine NDJSON event using the shared JSONL boundary."""
        return self.parse_json_line(line)

    async def _kill_process(
        self,
        proc: asyncio.subprocess.Process,
        timeout: float = GRACEFUL_KILL_WAIT_SECONDS,  # noqa: ASYNC109 -- timeout bounds awaited work and is part of this async API
    ) -> None:
        """Terminate a CLI process and its descendants."""
        await ProcessRunner.terminate_process(proc, timeout=timeout)

    @staticmethod
    async def read_line(stream: Any) -> bytes:
        """Read one engine line under the shared event-idle watchdog."""
        return await wait_for_engine_event(stream.readline())

    @classmethod
    async def iter_lines(cls, stream: Any) -> AsyncIterator[bytes]:
        """Yield raw lines from a CLI stream until EOF."""
        while True:
            line = await cls.read_line(stream)
            if not line:
                return
            yield line

    @staticmethod
    def parse_json_line(line: str | bytes) -> dict[str, Any] | None:
        """Decode a JSONL object, ignoring blank, malformed, and non-object lines."""
        if isinstance(line, bytes):
            line = line.decode("utf-8", errors="replace")
        line = line.strip()
        if not line:
            return None
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            logger.debug("Ignoring non-JSON CLI output: %s", line[:200])
            return None
        return value if isinstance(value, dict) else None

    def _format_stream_exception(self, error: Exception) -> tuple[str, str]:
        """Return user-visible text and reason for an uncaught stream failure."""
        return str(error), ""

    def _stream_exception_usage(self, error: Exception) -> TokenUsage | None:
        """Return usage to retain for a stream failure, if an engine requires it."""
        return None

    def _stream_error_text(self, message: str, final_event: dict[str, Any], current_text: str) -> str:
        """Resolve an error event against any partial or completed response."""
        if final_event.get("terminal") is True or not current_text:
            return message
        return current_text

    def _stream_result_truncated(self, final_event: dict[str, Any]) -> bool:
        """Map terminal stream metadata to the blocking truncated flag."""
        return bool(final_event.get("truncated", False))

    def _on_stream_cancel(self, error: asyncio.CancelledError, events: list[dict[str, Any]]) -> None:
        """Attach observed usage and tool evidence before propagating cancellation."""
        usage = TokenUsage()
        records: list[dict[str, Any]] = []
        for event in events:
            if event.get("type") == "usage":
                usage.merge(self._token_usage(event.get("usage")))
            records.extend(event.get("tool_call_records") or [])
        error.usage = usage.to_dict()
        error.usage_already_emitted = False
        error.tool_call_records = records

    @staticmethod
    def _token_usage(value: Any) -> TokenUsage:
        if isinstance(value, TokenUsage):
            return TokenUsage(**value.to_dict())
        if not isinstance(value, dict):
            return TokenUsage()
        fields = TokenUsage.__dataclass_fields__
        return TokenUsage(**{key: int(value.get(key, 0) or 0) for key in fields})

    @staticmethod
    def _tool_records(value: Any) -> list[ToolCallRecord]:
        if not isinstance(value, list):
            return []
        records: list[ToolCallRecord] = []
        for item in value:
            if isinstance(item, ToolCallRecord):
                records.append(item)
            elif isinstance(item, dict):
                try:
                    records.append(ToolCallRecord(**item))
                except TypeError:
                    logger.debug("Ignoring malformed CLI tool record: %r", item)
        return records

    async def execute(
        self,
        prompt: str,
        system_prompt: str = "",
        tracker: ContextTracker | None = None,
        shortterm: Any | None = None,
        trigger: str = "",
        images: list[ImageData] | None = None,
        prior_messages: list[dict[str, Any]] | None = None,
        thread_id: str = "default",
    ) -> ExecutionResult:
        """Collect the normalized stream into the blocking result contract."""
        stream_tracker = tracker or ContextTracker(model=self._model_config.model)
        events: list[dict[str, Any]] = []
        try:
            async for event in self.execute_streaming(
                system_prompt=system_prompt,
                prompt=prompt,
                tracker=stream_tracker,
                images=images,
                prior_messages=prior_messages,
                trigger=trigger,
                thread_id=thread_id,
            ):
                events.append(dict(event))
        except asyncio.CancelledError as exc:
            self._on_stream_cancel(exc, events)
            raise
        except Exception as exc:
            text, reason = self._format_stream_exception(exc)
            usage = self._stream_exception_usage(exc)
            if usage is None and hasattr(exc, "usage"):
                usage = self._token_usage(exc.usage)
            records = self._tool_records(getattr(exc, "tool_call_records", None))
            return ExecutionResult(
                text=text,
                tool_call_records=records,
                usage=usage,
                error=True,
                reason=reason,
            )

        text_parts: list[str] = []
        usage = TokenUsage()
        saw_usage = False
        final_event: dict[str, Any] = {}
        error_message = ""
        error_reason = ""
        for event in events:
            event_type = event.get("type")
            if event_type == "text_delta":
                text_parts.append(str(event.get("text", "")))
            elif event_type == "usage":
                usage.merge(self._token_usage(event.get("usage")))
                saw_usage = True
            elif event_type == "error":
                error_message = str(event.get("message") or "")
                error_reason = str(event.get("reason") or "")
            elif event_type == "done":
                final_event = event

        final_usage = final_event.get("usage")
        if final_usage is not None:
            if final_event.get("usage_already_emitted"):
                # Some adapters emit turn-local deltas before the terminal
                # event; others only include the completed usage snapshot.
                pass
            elif not saw_usage:
                usage = self._token_usage(final_usage)
            else:
                usage.merge(self._token_usage(final_usage))
        full_text = final_event.get("full_text")
        result_text = str(full_text) if full_text is not None else "".join(text_parts)
        if error_message:
            result_text = self._stream_error_text(error_message, final_event, result_text)

        records = self._tool_records(final_event.get("tool_call_records"))
        if not records:
            for event in events:
                records = self._tool_records(event.get("tool_call_records"))
                if records:
                    break

        result_message = final_event.get("result_message")
        if final_usage is None and not saw_usage:
            result_usage = None
        else:
            result_usage = usage

        replied_to = final_event.get("replied_to_from_transcript", set())
        if isinstance(replied_to, (list, tuple)):
            replied_to = set(replied_to)
        elif not isinstance(replied_to, set):
            replied_to = set()

        return ExecutionResult(
            text=result_text,
            result_message=result_message,
            replied_to_from_transcript=replied_to,
            tool_call_records=records,
            usage=result_usage,
            session_rotation_pending=bool(final_event.get("session_rotation_pending", False)),
            truncated=self._stream_result_truncated(final_event),
            error=bool(error_message or final_event.get("error", False)),
            reason=error_reason or str(final_event.get("reason") or ""),
            force_chain=bool(final_event.get("force_chain", False)),
            task_compact_requested=bool(final_event.get("task_compact_requested", False)),
        )


class QueuedCLIExecutor(CLIStreamExecutor):
    """Bridge a callback-driven CLI turn to the public event stream."""

    @staticmethod
    def _format_current_time() -> str:
        from core.time_utils import now_local

        return "[" + now_local().strftime("%Y-%m-%d %H:%M %Z") + "]"

    @abstractmethod
    async def _execute_cli_turn(
        self,
        *,
        prompt: str,
        system_prompt: str,
        tracker: ContextTracker,
        trigger: str,
        images: list[ImageData] | None,
        prior_messages: list[dict[str, Any]] | None,
        thread_id: str,
        _event_sink: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> ExecutionResult:
        """Deliver live events to the sink and return the terminal result."""

    async def _stream_events(
        self,
        system_prompt: str,
        prompt: str,
        tracker: ContextTracker,
        images: list[ImageData] | None = None,
        prior_messages: list[dict[str, Any]] | None = None,
        trigger: str = "",
        thread_id: str = "default",
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream normalized CLI events while the child is running."""
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def _run_turn() -> ExecutionResult:
            try:
                return await self._execute_cli_turn(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    tracker=tracker,
                    trigger=trigger,
                    images=images,
                    prior_messages=prior_messages,
                    thread_id=thread_id,
                    _event_sink=queue.put,
                )
            finally:
                queue.put_nowait(None)

        task = asyncio.create_task(_run_turn())
        streamed_text = False
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                streamed_text = streamed_text or event.get("type") == "text_delta"
                yield event
            result = await task
            if result.text and not streamed_text:
                yield text_delta_event(result.text)
            if result.error:
                yield engine_error_event(result.text, {"terminal": True, "reason": result.reason})
            yield done_event(
                result.text,
                **({"error": True, "reason": result.reason} if result.error else {}),
                result_message=result.result_message,
                replied_to_from_transcript=result.replied_to_from_transcript,
                tool_call_records=[record.__dict__ for record in result.tool_call_records],
                usage=result.usage.to_dict() if result.usage else None,
                session_rotation_pending=result.session_rotation_pending,
                truncated=result.truncated,
                stop_kind="interrupted" if self._check_interrupted() else "normal",
            )
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
