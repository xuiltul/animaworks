"""Heartbeat self-pacing: heartbeat_done -> clamped due time -> scheduler fires."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.runtime.heartbeat_pacing import (
    HEARTBEAT_NEXT_FILE,
    build_next_wake,
    clamp_next_wake_minutes,
    effective_interval_minutes,
    read_next_wake,
    self_scheduled_due,
)
from core.time_utils import now_local


def test_clamp_to_min_and_current_interval() -> None:
    assert clamp_next_wake_minutes(5, interval=43, min_minutes=20) == 20
    assert clamp_next_wake_minutes(30, interval=43, min_minutes=20) == 30
    assert clamp_next_wake_minutes(500, interval=43, min_minutes=20) == 43
    # An interval shorter than the minimum wins: never later than today's schedule.
    assert clamp_next_wake_minutes(60, interval=10, min_minutes=20) == 10


def test_effective_interval_matches_scheduler_rule() -> None:
    assert effective_interval_minutes(30, 70) == 43
    assert effective_interval_minutes(30, 20) == 150
    assert effective_interval_minutes(15, 400) == 5


def _done(ts, minutes, reason="CI ends") -> dict:
    return {"ts": ts.isoformat(), "next_wake_minutes": minutes, "wake_reason": reason}


def test_build_next_wake_clamps_and_caps_at_interval_from_start() -> None:
    start = now_local()
    done_at = start + timedelta(minutes=10)
    record = build_next_wake(_done(done_at, 5), cycle_started_at=start, interval=43, min_minutes=20)
    assert record["minutes"] == 20
    assert record["requested_minutes"] == 5
    assert record["reason"] == "CI ends"
    assert record["due_at"] == (done_at + timedelta(minutes=20)).isoformat()

    late = build_next_wake(_done(done_at, 999), cycle_started_at=start, interval=43, min_minutes=20)
    assert late["due_at"] == (start + timedelta(minutes=43)).isoformat()

    assert build_next_wake({"ts": done_at.isoformat()}, cycle_started_at=start, interval=43, min_minutes=20) is None
    assert build_next_wake(_done(done_at, True), cycle_started_at=start, interval=43, min_minutes=20) is None


def _write_next(anima_dir: Path, record: dict) -> None:
    path = anima_dir / HEARTBEAT_NEXT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


def test_self_scheduled_due_honours_fresh_record_only(tmp_path: Path) -> None:
    start = now_local() - timedelta(minutes=30)
    record = build_next_wake(
        _done(start + timedelta(minutes=5), 20), cycle_started_at=start, interval=43, min_minutes=20
    )
    _write_next(tmp_path, record)
    due = self_scheduled_due(tmp_path, last_heartbeat_start=start, interval=43, min_minutes=20)
    assert due is not None
    assert due[0] == start + timedelta(minutes=25)
    assert due[1] == "CI ends"

    # A newer heartbeat started after the record was written: the record is stale.
    assert self_scheduled_due(tmp_path, last_heartbeat_start=now_local(), interval=43, min_minutes=20) is None
    # No heartbeat yet.
    assert self_scheduled_due(tmp_path, last_heartbeat_start=None, interval=43, min_minutes=20) is None


def test_missing_or_corrupt_file_falls_back(tmp_path: Path) -> None:
    assert read_next_wake(tmp_path) is None
    path = tmp_path / HEARTBEAT_NEXT_FILE
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")
    assert read_next_wake(tmp_path) is None
    path.write_text(json.dumps({"due_at": "yesterday", "set_at": "x"}), encoding="utf-8")
    assert read_next_wake(tmp_path) is None
    assert self_scheduled_due(tmp_path, last_heartbeat_start=now_local(), interval=43, min_minutes=20) is None


def test_self_due_is_reclamped_when_interval_shrinks(tmp_path: Path) -> None:
    start = now_local() - timedelta(minutes=10)
    _write_next(
        tmp_path,
        {
            "set_at": (start + timedelta(minutes=1)).isoformat(),
            "due_at": (start + timedelta(minutes=100)).isoformat(),
            "reason": "night",
        },
    )
    # The interval is now 43: the regular schedule comes first, so no self wake.
    assert self_scheduled_due(tmp_path, last_heartbeat_start=start, interval=43, min_minutes=20) is None


# ── Scheduler integration ───────────────────────────────────


def _make_mgr(tmp_path: Path, *, interval: int = 43):
    from core.runtime.scheduler_manager import SchedulerManager

    anima = MagicMock()
    anima.memory.read_heartbeat_config.return_value = ""
    anima._activity = MagicMock()
    anima_dir = tmp_path / "animas" / "alice"
    anima_dir.mkdir(parents=True, exist_ok=True)
    mgr = SchedulerManager(anima=anima, anima_name="alice", anima_dir=anima_dir, emit_event=MagicMock())
    mgr._hb_effective_interval = interval
    mgr._hb_active_start = None
    mgr._hb_active_end = None
    mgr._hb_first_check_done = True
    mgr.heartbeat_tick = AsyncMock()
    return mgr, anima_dir


@pytest.mark.asyncio
async def test_scheduler_fires_at_requested_due_time_and_survives_restart(tmp_path: Path) -> None:
    start = now_local() - timedelta(minutes=26)
    mgr, anima_dir = _make_mgr(tmp_path)
    entry = MagicMock()
    entry.ts = start.isoformat()
    mgr._anima._activity.recent.return_value = [entry]
    record = build_next_wake(
        _done(start + timedelta(minutes=5), 20, "PR #12 CI"), cycle_started_at=start, interval=43, min_minutes=20
    )
    _write_next(anima_dir, record)

    # A fresh manager (restart) reads the persisted due time.
    restarted, _ = _make_mgr(tmp_path)
    restarted._anima._activity.recent.return_value = [entry]
    await restarted._heartbeat_check()
    restarted.heartbeat_tick.assert_awaited_once()
    wake = restarted.heartbeat_tick.await_args.args[0]
    assert wake["kind"] == "self"
    assert wake["reason"] == "PR #12 CI"


@pytest.mark.asyncio
async def test_scheduler_waits_until_due_then_falls_back_to_interval(tmp_path: Path) -> None:
    start = now_local() - timedelta(minutes=10)
    mgr, anima_dir = _make_mgr(tmp_path)
    entry = MagicMock()
    entry.ts = start.isoformat()
    mgr._anima._activity.recent.return_value = [entry]
    record = build_next_wake(
        _done(start + timedelta(minutes=5), 20), cycle_started_at=start, interval=43, min_minutes=20
    )
    _write_next(anima_dir, record)
    await mgr._heartbeat_check()
    mgr.heartbeat_tick.assert_not_awaited()

    # Without a record the interval decides.
    (anima_dir / HEARTBEAT_NEXT_FILE).unlink()
    entry.ts = (now_local() - timedelta(minutes=44)).isoformat()
    await mgr._heartbeat_check()
    wake = mgr.heartbeat_tick.await_args.args[0]
    assert wake == {"kind": "interval", "minutes": 43}


@pytest.mark.asyncio
@patch("core.runtime.scheduler_manager.load_config")
async def test_setup_always_polls(mock_load_config, tmp_path: Path) -> None:
    from core.config.models import AnimaWorksConfig
    from core.runtime.scheduler_manager import SchedulerManager

    mock_load_config.return_value = AnimaWorksConfig(activity_level=100)
    anima = MagicMock()
    anima.memory.read_heartbeat_config.return_value = "## 活動時間\n9:00 - 22:00\n"
    anima.memory.read_cron_config.return_value = ""
    anima_dir = tmp_path / "animas" / "alice"
    anima_dir.mkdir(parents=True)
    mgr = SchedulerManager(anima=anima, anima_name="alice", anima_dir=anima_dir, emit_event=MagicMock())
    mgr.setup()
    try:
        job = mgr.scheduler.get_job("alice_heartbeat")
        assert job is not None
        assert job.func == mgr._heartbeat_check
        assert mgr._hb_effective_interval == 30
    finally:
        mgr.shutdown()


@pytest.mark.asyncio
async def test_digest_command_runs_through_command_cron_runner(tmp_path: Path) -> None:
    mgr, anima_dir = _make_mgr(tmp_path)
    mgr._anima.memory.read_heartbeat_config.return_value = "## 変化の材料\ndigest_command: echo hi\n"
    mgr._anima.run_cron_command = AsyncMock(return_value={"exit_code": 0, "stdout": "open: 3\n", "stderr": ""})
    mgr._task_runner_supervisor.build_cron_command_environment = MagicMock(return_value={"PATH": "/bin"})

    first = await mgr._build_heartbeat_context({"kind": "manual"})
    assert first["wake"] == {"kind": "manual"}
    assert first["digest_command"]["changed"] is True
    assert first["digest_command"]["output"] == "open: 3"
    call = mgr._anima.run_cron_command.await_args
    assert call.kwargs["command"] == "echo hi"
    assert call.kwargs["serialize"] is False

    second = await mgr._build_heartbeat_context({"kind": "manual"})
    assert second["digest_command"]["changed"] is False

    mgr._anima.run_cron_command = AsyncMock(side_effect=RuntimeError("boom"))
    third = await mgr._build_heartbeat_context({"kind": "manual"})
    assert "digest_command" not in third
