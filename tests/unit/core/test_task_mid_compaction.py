"""Task-only same-session context compaction in the streaming cycle."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from core.prompt.builder import BuildResult
from tests.unit.core.test_agent import _make_agent


@pytest.fixture
def task_cycle(tmp_path):
    agent = _make_agent(tmp_path, model="claude-sonnet-4-6", resolved_mode="S")
    agent.model_config.task_compaction_tokens = 100
    agent.model_config.task_compaction_max = 6
    agent._collect_event_context = AsyncMock(return_value=None)
    agent._preflight_size_check = AsyncMock(return_value=("system", "prompt"))
    agent._load_stream_retry_config = lambda: {
        "checkpoint_enabled": False,
        "retry_max": 0,
        "retry_delay_s": 0,
    }
    agent._executor.supports_streaming = True
    agent._executor.compact_session_by_id = AsyncMock(return_value=True)
    with (
        patch("core.agent.priming.build_system_prompt", return_value=BuildResult(system_prompt="system")),
        patch("core.agent.cycle._save_prompt_log"),
        patch("core.agent.cycle._save_prompt_log_end"),
        patch("core.agent.cycle._log_session_token_usage"),
    ):
        yield agent


def _stream_responses(agent, responses):
    calls = []

    async def stream(*args, **kwargs):
        tracker = args[2]
        calls.append({"args": args, "kwargs": kwargs.copy()})
        response = responses[len(calls) - 1]
        if "tokens" in response:
            tracker.update_from_message_start({"input_tokens": response["tokens"]})
            yield {"type": "context_update", "input_tokens": response["tokens"]}
        yield {"type": "text_delta", "text": response["text"]}
        yield {
            "type": "done",
            "full_text": response["text"],
            "result_message": SimpleNamespace(
                session_id=response.get("session_id", "sdk-task-session"),
                num_turns=1,
            ),
            "task_compact_requested": response.get("compact", False),
            "usage": {"input_tokens": 10, "output_tokens": 2},
        }

    agent._executor.execute_streaming = stream
    return calls


@pytest.mark.asyncio
async def test_task_below_threshold_finishes_in_one_attempt(task_cycle):
    calls = _stream_responses(task_cycle, [{"text": "finished", "tokens": 99}])

    events = [event async for event in task_cycle._run_cycle_streaming_inner("original task", trigger="task:task-1")]

    assert len(calls) == 1
    task_cycle._executor.compact_session_by_id.assert_not_awaited()
    assert events[-1]["cycle_result"]["summary"] == "finished"


@pytest.mark.parametrize(
    ("trigger", "task_tokens"),
    [("chat", 100), ("heartbeat", 100), ("task:task-5", 0), ("task:task-5", 100)],
)
@pytest.mark.asyncio
async def test_retired_signal_cannot_replay_a_task(task_cycle, trigger: str, task_tokens: int):
    task_cycle.model_config.task_compaction_tokens = task_tokens
    calls = _stream_responses(
        task_cycle,
        [{"text": "finished", "compact": True, "session_id": "sdk-session-3"}],
    )

    events = [event async for event in task_cycle._run_cycle_streaming_inner("task", trigger=trigger)]

    assert len(calls) == 1
    assert "resume_session_id" not in calls[0]["kwargs"]
    task_cycle._executor.compact_session_by_id.assert_not_awaited()
    assert events[-1]["cycle_result"]["summary"] == "finished"
