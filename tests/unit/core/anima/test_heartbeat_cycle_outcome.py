"""Heartbeat cycle: heartbeat_done outcome, next wake per profile, full-profile timeout."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.anima.heartbeat import HeartbeatMixin
from core.runtime.heartbeat_pacing import HEARTBEAT_DONE_FILE, HEARTBEAT_NEXT_FILE
from core.time_utils import now_iso

_TEMPLATE_MODELS = Path(__file__).resolve().parents[4] / "templates" / "_shared" / "config_defaults" / "models.json"


def _models() -> dict:
    return json.loads(_TEMPLATE_MODELS.read_text(encoding="utf-8"))


def _anima(tmp_path: Path, model: str, stream) -> tuple[HeartbeatMixin, SimpleNamespace]:
    (tmp_path / "state").mkdir(exist_ok=True)
    model_config = SimpleNamespace(model=model)
    reminder_queue = MagicMock()
    agent = SimpleNamespace(
        model_config=model_config,
        _executor=SimpleNamespace(reminder_queue=reminder_queue),
        reset_reply_tracking=MagicMock(),
        reset_posted_channels=MagicMock(),
        reset_read_paths=MagicMock(),
        run_cycle_streaming=stream,
        update_model_config=lambda config: setattr(agent, "model_config", config),
    )
    anima = HeartbeatMixin()
    anima.name = "alice"
    anima.anima_dir = tmp_path
    anima.model_config = model_config
    anima.memory = MagicMock()
    anima._activity = MagicMock()
    anima._activity.alog = AsyncMock()
    anima._agent_for_lane = MagicMock(return_value=agent)
    anima._resolve_background_config = MagicMock(return_value=None)
    anima._enforce_state_size_limit = MagicMock()
    return anima, agent


def _stream_calling_heartbeat_done(tmp_path: Path, minutes: int):
    async def stream(*_args, **_kwargs):
        (tmp_path / HEARTBEAT_DONE_FILE).write_text(
            json.dumps(
                {
                    "ts": now_iso(),
                    "outcome": "initiative",
                    "initiative_id": "ini-1",
                    "output_kind": "draft",
                    "empty_steps": [4],
                    "next_wake_minutes": minutes,
                    "wake_reason": "CI が終わる頃",
                }
            ),
            encoding="utf-8",
        )
        yield {"type": "text_delta", "text": "PR を出した"}
        yield {"type": "cycle_done", "cycle_result": {"summary": "PR を出した"}}

    return stream


def _config(**heartbeat) -> SimpleNamespace:
    values = {"soft_timeout_seconds": 0, "hard_timeout_seconds": 0, "full_profile_hard_timeout_seconds": 900}
    values.update(heartbeat)
    return SimpleNamespace(activity_level=100, heartbeat=SimpleNamespace(**values))


async def _run_cycle(anima: HeartbeatMixin, config: SimpleNamespace, run_with_fallback=None):
    patches = [
        patch("core.config.models.load_config", return_value=config),
        patch("core.config.model_mode._load_models_json", return_value=_models()),
        patch("core.runtime.heartbeat_pacing.current_effective_interval", return_value=43),
        patch("core.anima.heartbeat.StreamingJournal"),
        patch("core.tasks.queue.TaskQueueManager"),
        patch("core.hub.timeline_activity.record_activity"),
    ]
    if run_with_fallback is not None:
        patches.append(patch("core.anima.heartbeat.run_with_model_fallback", new=run_with_fallback))
    for item in patches:
        item.start()
    try:
        return await anima._execute_heartbeat_cycle("prompt", inbox_items=[], unread_count=0)
    finally:
        for item in reversed(patches):
            item.stop()


def _heartbeat_end_meta(anima: HeartbeatMixin) -> dict:
    calls = [c for c in anima._activity.alog.await_args_list if c.args and c.args[0] == "heartbeat_end"]
    assert calls
    return calls[-1].kwargs["meta"]


@pytest.mark.asyncio
async def test_lean_cycle_schedules_clamped_next_wake(tmp_path: Path) -> None:
    anima, _agent = _anima(tmp_path, "claude-opus-5-5", _stream_calling_heartbeat_done(tmp_path, 5))
    await _run_cycle(anima, _config())

    record = json.loads((tmp_path / HEARTBEAT_NEXT_FILE).read_text(encoding="utf-8"))
    assert record["minutes"] == 20
    assert record["requested_minutes"] == 5
    assert record["reason"] == "CI が終わる頃"
    outcome = _heartbeat_end_meta(anima)["outcome"]
    assert outcome["outcome"] == "initiative"
    assert outcome["profile"] == "lean"
    assert outcome["next_wake_minutes"] == 20


@pytest.mark.asyncio
async def test_out_of_range_request_is_capped_at_current_interval(tmp_path: Path) -> None:
    anima, _agent = _anima(tmp_path, "codex/gpt-6.1-sol", _stream_calling_heartbeat_done(tmp_path, 600))
    await _run_cycle(anima, _config())
    record = json.loads((tmp_path / HEARTBEAT_NEXT_FILE).read_text(encoding="utf-8"))
    assert record["minutes"] == 43


@pytest.mark.asyncio
async def test_full_profile_ignores_next_wake(tmp_path: Path) -> None:
    anima, _agent = _anima(tmp_path, "openai/deepseek-v4.1-flash-1017", _stream_calling_heartbeat_done(tmp_path, 20))
    await _run_cycle(anima, _config())
    assert not (tmp_path / HEARTBEAT_NEXT_FILE).exists()
    outcome = _heartbeat_end_meta(anima)["outcome"]
    assert outcome["profile"] == "full"
    assert outcome["next_wake_minutes"] is None


@pytest.mark.asyncio
async def test_fallback_swap_to_full_model_switches_rules(tmp_path: Path) -> None:
    """A lean primary that falls back to grok runs with full-profile rules."""
    anima, _agent = _anima(tmp_path, "claude-opus-5-5", _stream_calling_heartbeat_done(tmp_path, 20))
    fallback_config = SimpleNamespace(model="grok/grok-4.7")

    async def fake_fallback(run, **_kwargs):
        return await run(fallback_config)

    await _run_cycle(anima, _config(), run_with_fallback=fake_fallback)
    assert not (tmp_path / HEARTBEAT_NEXT_FILE).exists()
    assert _heartbeat_end_meta(anima)["outcome"]["profile"] == "full"


@pytest.mark.asyncio
async def test_no_heartbeat_done_keeps_regular_interval(tmp_path: Path) -> None:
    async def stream(*_args, **_kwargs):
        yield {"type": "cycle_done", "cycle_result": {"summary": "HEARTBEAT_OK"}}

    anima, _agent = _anima(tmp_path, "claude-opus-5-5", stream)
    await _run_cycle(anima, _config())
    assert not (tmp_path / HEARTBEAT_NEXT_FILE).exists()
    assert "outcome" not in _heartbeat_end_meta(anima)


@pytest.mark.asyncio
async def test_full_profile_cycle_gets_hard_timeout_on_idle_stream(tmp_path: Path) -> None:
    async def idle_stream(*_args, **_kwargs):
        await asyncio.sleep(30)
        yield {"type": "text_delta", "text": "never"}

    anima, _agent = _anima(tmp_path, "openai/deepseek-v4.1-flash-1017", idle_stream)
    result = await asyncio.wait_for(_run_cycle(anima, _config(full_profile_hard_timeout_seconds=1)), timeout=15)
    assert result.stop_kind == "hard_timeout"
    assert (tmp_path / "state" / "recovery_note.md").exists()


@pytest.mark.asyncio
async def test_soft_timeout_zero_never_pushes_wrap_up(tmp_path: Path) -> None:
    async def stream(*_args, **_kwargs):
        yield {"type": "text_delta", "text": "working"}
        yield {"type": "cycle_done", "cycle_result": {"summary": "done"}}

    anima, agent = _anima(tmp_path, "claude-opus-5-5", stream)
    ticks = iter([0.0, 5000.0, 5000.0, 5000.0, 5000.0])
    with patch("core.anima.heartbeat.time", SimpleNamespace(monotonic=lambda: next(ticks, 5000.0))):
        await _run_cycle(anima, _config(soft_timeout_seconds=0))
    agent._executor.reminder_queue.push_sync.assert_not_called()
