"""Fault-injection tests for Mode A loop guards (retry / empty / runaway)."""
# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytestmark = pytest.mark.asyncio

from core.exceptions import LLMAPIError
from core.schemas import ModelConfig
from core.tooling.handler import ToolHandler
from tests.helpers.mocks import make_litellm_response, make_tool_call


class _RateLimitError(Exception):
    status_code = 429


class _AuthError(Exception):
    status_code = 401


@pytest.fixture(autouse=True)
def _fast_backoff():
    """Zero backoff so retry tests do not sleep."""
    with patch("core.execution.engines.litellm.executor.decorrelated_jitter", return_value=0.0):
        yield


@pytest.fixture(autouse=True)
def _mock_rate_guard():
    guard = MagicMock()
    guard.blocked_remaining.return_value = 0.0
    guard.config.default_block_seconds = 60
    guard.config.quota_block_seconds = 1800
    with patch("core.execution.engines.litellm.executor.get_rate_guard", return_value=guard):
        yield guard


@pytest.fixture
def anima_dir(tmp_path: Path) -> Path:
    d = tmp_path / "animas" / "test"
    d.mkdir(parents=True)
    (d / "permissions.md").write_text("", encoding="utf-8")
    (d / "IDENTITY.md").write_text("# Test", encoding="utf-8")
    for sub in ["episodes", "knowledge", "procedures", "skills", "state", "shortterm"]:
        (d / sub).mkdir(exist_ok=True)
    return d


@pytest.fixture
def model_config() -> ModelConfig:
    return ModelConfig(
        model="openai/gpt-4o",
        api_key="sk-test",
        max_tokens=1024,
        context_threshold=0.50,
    )


@pytest.fixture
def memory(anima_dir: Path) -> MagicMock:
    from core.memory import MemoryManager

    m = MagicMock(spec=MemoryManager)
    m.read_permissions.return_value = ""
    m.anima_dir = anima_dir
    return m


@pytest.fixture
def tool_handler(anima_dir: Path, memory: MagicMock) -> ToolHandler:
    return ToolHandler(anima_dir=anima_dir, memory=memory, tool_registry=[])


def _make_executor(model_config, anima_dir, tool_handler, memory, interrupt_event=None):
    from core.execution.engines.litellm.executor import LiteLLMExecutor

    return LiteLLMExecutor(
        model_config=model_config,
        anima_dir=anima_dir,
        tool_handler=tool_handler,
        tool_registry=[],
        memory=memory,
        interrupt_event=interrupt_event,
    )


@pytest.fixture
def executor(model_config, anima_dir, tool_handler, memory):
    return _make_executor(model_config, anima_dir, tool_handler, memory)


def _messages_of_call(mock: AsyncMock, index: int) -> list[dict]:
    return mock.call_args_list[index].kwargs["messages"]


# ── In-loop retry ────────────────────────────────────────────


class TestInLoopRetry:
    async def test_transient_429_mid_loop_preserves_work(self, executor):
        """A 429 after a tool call is retried and accumulated work survives."""
        tc = make_tool_call("Grep", {"query": "test"})
        resp_tool = make_litellm_response(content="", tool_calls=[tc])
        resp_final = make_litellm_response(content="Final answer", tool_calls=None)

        mock = AsyncMock(side_effect=[resp_tool, _RateLimitError("too many requests"), resp_final])
        with patch("litellm.acompletion", mock):
            result = await executor.execute("test prompt", system_prompt="sys")

        assert mock.call_count == 3
        assert "Final answer" in result.text
        assert len(result.tool_call_records) == 1

    async def test_auth_error_raises_immediately(self, executor, _mock_rate_guard):
        mock = AsyncMock(side_effect=_AuthError("invalid api key"))
        with patch("litellm.acompletion", mock), pytest.raises(LLMAPIError):
            await executor.execute("test", system_prompt="sys")
        assert mock.call_count == 1
        _mock_rate_guard.report_block.assert_called_once_with("openai:api", 1800, "auth", reset_in_s=None)

    async def test_streaming_reporter_blocks_quota_and_auth(self):
        from core.execution.engines.litellm.executor import _make_rate_guard_reporter
        from core.llm.guard.error_classifier import classify_llm_error_message

        guard = MagicMock()
        guard.config.quota_block_seconds = 1800
        reporter = _make_rate_guard_reporter(guard, "openai:api", "A stream")

        for message in ("usageLimitExceeded", "Missing credentials"):
            reason, hint = classify_llm_error_message(message)
            reporter(reason, hint, RuntimeError(message), 0)

        assert guard.report_block.call_args_list[0].args == ("openai:api", 1800, "quota_exhausted")
        assert guard.report_block.call_args_list[1].args == ("openai:api", 1800, "auth")

    async def test_rate_error_reports_to_guard(self, executor, _mock_rate_guard):
        resp_final = make_litellm_response(content="ok", tool_calls=None)
        mock = AsyncMock(side_effect=[_RateLimitError("too many requests"), resp_final])
        with patch("litellm.acompletion", mock):
            result = await executor.execute("test", system_prompt="sys")
        assert "ok" in result.text
        _mock_rate_guard.report_block.assert_called_once()
        assert _mock_rate_guard.report_block.call_args.args[0] == "openai:api"

    async def test_retry_budget_exhausted_raises(self, executor):
        mock = AsyncMock(side_effect=_RateLimitError("too many requests"))
        with patch("litellm.acompletion", mock), pytest.raises(LLMAPIError):
            await executor.execute("test", system_prompt="sys")
        # 1 initial + MAX_LLM_RETRIES(3)
        assert mock.call_count == 4

    async def test_inner_litellm_retries_disabled(self, executor):
        """num_retries=0 on wrapped calls — in-loop retry is the single authority."""
        resp = make_litellm_response(content="ok", tool_calls=None)
        mock = AsyncMock(side_effect=[resp])
        with patch("litellm.acompletion", mock):
            await executor.execute("test", system_prompt="sys")
        assert mock.call_args_list[0].kwargs.get("num_retries") == 0

    async def test_interrupt_during_retry_backoff(self, model_config, anima_dir, tool_handler, memory):
        interrupt_event = asyncio.Event()
        executor = _make_executor(model_config, anima_dir, tool_handler, memory, interrupt_event=interrupt_event)

        async def _fail_and_interrupt(**kwargs):
            interrupt_event.set()
            raise _RateLimitError("too many requests")

        mock = AsyncMock(side_effect=_fail_and_interrupt)
        with patch("litellm.acompletion", mock):
            result = await executor.execute("test", system_prompt="sys")
        assert result.text == "[Session interrupted by user]"
        assert result.truncated is True
        assert mock.call_count == 1


# ── Empty-response recovery ──────────────────────────────────


class TestEmptyResponseRecovery:
    async def test_empty_answer_fails_once(self, executor):
        empty = make_litellm_response(content="", tool_calls=None)
        mock = AsyncMock(side_effect=[empty, empty, empty])
        with patch("litellm.acompletion", mock):
            result = await executor.execute("test", system_prompt="sys")
        assert mock.call_count == 1
        assert result.error and result.reason == "empty_response"
        assert result.truncated

    async def test_thinking_only_response_counts_as_empty(self, executor):
        thinking_only = make_litellm_response(content="<think>pondering...</think>", tool_calls=None)
        final = make_litellm_response(content="Answer", tool_calls=None)
        mock = AsyncMock(side_effect=[thinking_only, final])
        with patch("litellm.acompletion", mock):
            result = await executor.execute("test", system_prompt="sys")
        assert mock.call_count == 1
        assert result.error


# ── Runaway guard ────────────────────────────────────────────


class TestRunawayGuard:
    def _identical_tool_resp(self):
        tc = make_tool_call("Grep", {"query": "same"})
        return make_litellm_response(content="", tool_calls=[tc])

    async def test_no_reminder_at_three_consecutive(self, executor):
        responses = [self._identical_tool_resp() for _ in range(3)]
        responses.append(make_litellm_response(content="Done", tool_calls=None))
        mock = AsyncMock(side_effect=responses)
        with patch("litellm.acompletion", mock):
            result = await executor.execute("test", system_prompt="sys")
        assert "Done" in result.text
        assert "<system-reminder>" not in str(_messages_of_call(mock, 3))

    async def test_halt_at_five_consecutive_without_another_request(self, executor):
        responses = [self._identical_tool_resp() for _ in range(5)]
        responses.append(make_litellm_response(content="Summary of work", tool_calls=None))
        mock = AsyncMock(side_effect=responses)
        with patch("litellm.acompletion", mock):
            result = await executor.execute("test", system_prompt="sys")
        assert mock.call_count == 5
        assert result.error and result.reason == "runaway_halt"
        assert result.truncated
        assert len(result.tool_call_records) == 4

    async def test_varied_calls_do_not_trigger_guard(self, executor):
        responses = []
        for i in range(4):
            tc = make_tool_call("Grep", {"query": f"q{i}"})
            responses.append(make_litellm_response(content="", tool_calls=[tc]))
        responses.append(make_litellm_response(content="Done", tool_calls=None))
        mock = AsyncMock(side_effect=responses)
        with patch("litellm.acompletion", mock):
            result = await executor.execute("test", system_prompt="sys")
        assert "Done" in result.text
        assert mock.call_count == 5


# ── Streaming: retry only before first yield ─────────────────


class TestStreamingRetry:
    @pytest.fixture
    def ollama_executor(self, anima_dir, tool_handler, memory):
        config = ModelConfig(
            model="ollama/qwen3:8b",
            max_tokens=1024,
            context_threshold=0.50,
        )
        return _make_executor(config, anima_dir, tool_handler, memory)

    async def _collect(self, gen):
        return [event async for event in gen]

    async def test_iteration0_transient_error_is_retried(self, ollama_executor):
        from core.prompt.context import ContextTracker

        final = make_litellm_response(content="Streamed answer", tool_calls=None)
        mock = AsyncMock(side_effect=[_RateLimitError("too many requests"), final])
        with (
            patch("litellm.acompletion", mock),
            patch("core.execution.engines.litellm.executor.decorrelated_jitter", return_value=0.0),
        ):
            events = await self._collect(
                ollama_executor.execute_streaming(
                    system_prompt="sys",
                    prompt="test",
                    tracker=ContextTracker(model="ollama/qwen3:8b"),
                )
            )
        assert mock.call_count == 2
        done = [e for e in events if e["type"] == "done"]
        assert done and "Streamed answer" in done[0]["full_text"]

    async def test_error_after_first_yield_is_not_retried(self, ollama_executor):
        from core.exceptions import StreamDisconnectedError
        from core.prompt.context import ContextTracker

        tc = make_tool_call("Grep", {"query": "x"})
        resp_tool = make_litellm_response(content="working on it", tool_calls=[tc])
        err = _RateLimitError("too many requests")
        mock = AsyncMock(side_effect=[resp_tool, err, err, err, err])
        with (
            patch("litellm.acompletion", mock),
            patch("core.execution.engines.litellm.executor.decorrelated_jitter", return_value=0.0),
            pytest.raises(StreamDisconnectedError),
        ):
            await self._collect(
                ollama_executor.execute_streaming(
                    system_prompt="sys",
                    prompt="test",
                    tracker=ContextTracker(model="ollama/qwen3:8b"),
                )
            )
        # iteration 0 succeeded, iteration 1 failed once — no retry attempts
        # (pre-existing fail-fast behavior preserved after partial yield).
        assert mock.call_count == 2
        assert all(call.kwargs.get("num_retries") == 0 for call in mock.call_args_list)

    async def test_context_overflow_at_later_iteration_compacts_and_resends_once(self, ollama_executor):
        """A later iteration is a fresh request: overflow is rejected before any chunk, so compact and resend."""
        from core.prompt.context import ContextTracker

        tc = make_tool_call("Grep", {"query": "x"})
        resp_tool = make_litellm_response(content="working on it", tool_calls=[tc])
        resp_done = make_litellm_response(content="done")
        overflow = RuntimeError("maximum context length exceeded")
        mock = AsyncMock(side_effect=[resp_tool, overflow, resp_done])
        compact = AsyncMock(return_value=True)
        with (
            patch("litellm.acompletion", mock),
            patch.object(ollama_executor, "_try_compact_messages", compact),
        ):
            await self._collect(
                ollama_executor.execute_streaming(
                    system_prompt="sys",
                    prompt="test",
                    tracker=ContextTracker(model="ollama/qwen3:8b"),
                )
            )

        assert mock.call_count == 3
        compact.assert_awaited_once()
        assert all(call.kwargs.get("num_retries") == 0 for call in mock.call_args_list)

    async def test_transient_error_at_later_iteration_is_not_retried(self, ollama_executor):
        from core.exceptions import StreamDisconnectedError
        from core.prompt.context import ContextTracker

        tc = make_tool_call("Grep", {"query": "x"})
        resp_tool = make_litellm_response(content="working on it", tool_calls=[tc])
        mock = AsyncMock(side_effect=[resp_tool, _RateLimitError("too many requests")])
        compact = AsyncMock(return_value=True)
        with (
            patch("litellm.acompletion", mock),
            patch.object(ollama_executor, "_try_compact_messages", compact),
            pytest.raises(StreamDisconnectedError),
        ):
            await self._collect(
                ollama_executor.execute_streaming(
                    system_prompt="sys",
                    prompt="test",
                    tracker=ContextTracker(model="ollama/qwen3:8b"),
                )
            )

        assert mock.call_count == 2
        compact.assert_not_awaited()

    async def test_token_stream_failure_after_chunk_is_not_retried(self, executor):
        from core.exceptions import StreamDisconnectedError
        from core.prompt.context import ContextTracker

        async def broken_stream():
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="partial", tool_calls=None, reasoning_content=None),
                        finish_reason=None,
                    )
                ],
                usage=None,
            )
            raise _RateLimitError("too many requests")

        mock = AsyncMock(return_value=broken_stream())
        emitted = []
        with (
            patch("litellm.acompletion", mock),
            pytest.raises(StreamDisconnectedError),
        ):
            async for event in executor.execute_streaming(
                system_prompt="sys",
                prompt="test",
                tracker=ContextTracker(model="openai/gpt-4o"),
            ):
                emitted.append(event)

        assert emitted[0] == {"type": "text_delta", "text": "partial"}
        assert mock.call_count == 1
        assert mock.call_args.kwargs.get("num_retries") == 0
