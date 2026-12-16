"""Unit tests for PrimingEngine pending-task channel (E) and trigger gating."""
# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from core.memory.priming import PrimingEngine, PrimingResult


@pytest.fixture
def temp_anima_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        anima_dir = Path(tmpdir) / "animas" / "test"
        for directory in ["episodes", "knowledge", "skills", "state"]:
            (anima_dir / directory).mkdir(parents=True)
        yield anima_dir


class TestPrimingResultPendingTasks:
    def test_pending_tasks_field(self):
        result = PrimingResult(pending_tasks="test tasks")
        assert result.pending_tasks == "test tasks"

    def test_is_empty_with_pending_tasks(self):
        result = PrimingResult(pending_tasks="task")
        assert not result.is_empty()

    def test_total_chars_includes_pending(self):
        result = PrimingResult(pending_tasks="12345")
        assert result.total_chars() >= 5


class TestChannelEPendingTasks:
    async def test_channel_e_no_tasks(self, temp_anima_dir):
        engine = PrimingEngine(temp_anima_dir)
        result = await engine._channel_e_pending_tasks()
        assert result == ""

    async def test_channel_e_with_tasks(self, temp_anima_dir):
        from core.tasks.queue import TaskQueueManager

        manager = TaskQueueManager(temp_anima_dir)
        manager.add_task(
            source="human",
            original_instruction="Test task",
            assignee="rin",
            summary="Test summary",
        )
        engine = PrimingEngine(temp_anima_dir)
        result = await engine._channel_e_pending_tasks()
        assert "🔴 HIGH" not in result
        assert "Test summary" not in result

    def test_budget_constant(self):
        from core.memory.priming.engine import _BUDGET_PENDING_TASKS

        assert _BUDGET_PENDING_TASKS == 500

    async def test_empty_overflow_dir(self, temp_anima_dir):
        (temp_anima_dir / "state" / "overflow_inbox").mkdir(parents=True)
        engine = PrimingEngine(temp_anima_dir)
        result = await engine._channel_e_pending_tasks()
        assert "overflow_inbox" not in result

    async def test_overflow_files_shown(self, temp_anima_dir):
        overflow_dir = temp_anima_dir / "state" / "overflow_inbox"
        overflow_dir.mkdir(parents=True)
        for i in range(3):
            (overflow_dir / f"20260318_1200_sender{i}.md").write_text(
                f"---\nfrom: sender{i}\n---\ntest message {i}",
                encoding="utf-8",
            )
        engine = PrimingEngine(temp_anima_dir)
        result = await engine._channel_e_pending_tasks()
        assert "3" in result
        assert "overflow_inbox" in result
        assert "read_memory_file" in result
        assert "archive_memory_file" in result

    async def test_overflow_more_than_5_shows_count(self, temp_anima_dir):
        overflow_dir = temp_anima_dir / "state" / "overflow_inbox"
        overflow_dir.mkdir(parents=True)
        for i in range(8):
            (overflow_dir / f"20260318_1200_sender{i}.md").write_text(
                f"---\nfrom: sender{i}\n---\nmsg",
                encoding="utf-8",
            )
        engine = PrimingEngine(temp_anima_dir)
        result = await engine._channel_e_pending_tasks()
        assert "未処理メッセージ 8件" in result
        assert "read_memory_file" in result
        assert "archive_memory_file" in result
        assert "sender0" not in result
        assert "sender7" not in result

    async def test_non_md_files_ignored(self, temp_anima_dir):
        overflow_dir = temp_anima_dir / "state" / "overflow_inbox"
        overflow_dir.mkdir(parents=True)
        (overflow_dir / "not_a_message.txt").write_text("ignored")
        (overflow_dir / "actual.md").write_text("---\nfrom: a\n---\nmsg")
        engine = PrimingEngine(temp_anima_dir)
        result = await engine._channel_e_pending_tasks()
        assert "1 " in result or "1件" in result

    async def test_prime_memories_skips_queue_and_preserves_heartbeat_overflow(self, temp_anima_dir, monkeypatch):
        from core.tasks.queue import TaskQueueManager

        manager = TaskQueueManager(temp_anima_dir)
        manager.add_task(
            source="human",
            original_instruction="Important task",
            assignee="test",
            summary="Important task summary",
        )

        engine = PrimingEngine(temp_anima_dir)
        monkeypatch.setattr(engine, "_collect_recent_outbound", _empty_text)
        monkeypatch.setattr(engine, "_collect_pending_human_notifications", lambda **kwargs: _empty_text())
        result = await engine.prime_memories(sender_name="test", channel="inbox")
        assert "Important task" not in result.pending_tasks
        overflow = temp_anima_dir / "state" / "overflow_inbox"
        overflow.mkdir()
        (overflow / "1.md").touch()
        heartbeat = await engine.prime_memories(sender_name="test", channel="heartbeat")
        assert "Important task" not in heartbeat.pending_tasks
        assert "未処理メッセージ" in heartbeat.pending_tasks


async def _empty_text(*args, **kwargs) -> str:
    return ""


async def test_pending_tasks_skipped_for_irrelevant_trigger(temp_anima_dir, monkeypatch):
    from core.tasks.queue import TaskQueueManager

    TaskQueueManager(temp_anima_dir).add_task(
        source="human", original_instruction="Important task", assignee="test", summary="Important task summary"
    )
    engine = PrimingEngine(temp_anima_dir)
    monkeypatch.setattr(engine, "_collect_recent_outbound", _empty_text)
    monkeypatch.setattr(engine, "_collect_pending_human_notifications", lambda **kwargs: _empty_text())
    result = await engine.prime_memories(sender_name="test", channel="task")
    assert result.pending_tasks == ""


async def test_sender_profile_only_for_human_chat(temp_anima_dir, monkeypatch):
    engine = PrimingEngine(temp_anima_dir)
    calls: list[str] = []

    async def profile(sender_name: str) -> str:
        calls.append(sender_name)
        return "profile"

    monkeypatch.setattr(engine, "_channel_a_sender_profile", profile)
    monkeypatch.setattr(engine, "_collect_recent_outbound", _empty_text)
    monkeypatch.setattr(engine, "_collect_pending_human_notifications", lambda **kwargs: _empty_text())
    (temp_anima_dir.parent / "peer").mkdir()

    assert (await engine.prime_memories(sender_name="operator", channel="chat")).sender_profile == "profile"
    assert (await engine.prime_memories(sender_name="peer", channel="chat")).sender_profile == ""
    assert (await engine.prime_memories(sender_name="operator", channel="inbox")).sender_profile == ""
    assert (await engine.prime_memories(sender_name="operator", channel="heartbeat")).sender_profile == ""
    assert calls == ["operator"]


@pytest.mark.parametrize(
    ("channel", "expected"),
    [
        ("chat", {"profile", "notifications"}),
        ("heartbeat", {"notifications", "outbound", "results"}),
        ("inbox", {"outbound"}),
        ("cron", set()),
        ("task", set()),
    ],
)
async def test_context_reads_are_scoped_to_trigger(temp_anima_dir, channel, expected, monkeypatch):
    from unittest.mock import AsyncMock

    engine = PrimingEngine(temp_anima_dir)
    sources = {
        "profile": "_channel_a_sender_profile",
        "notifications": "_collect_pending_human_notifications",
        "outbound": "_collect_recent_outbound",
        "results": "_channel_e_pending_tasks",
    }
    for name in sources.values():
        monkeypatch.setattr(engine, name, AsyncMock(return_value=""))
    await engine.prime_memories(sender_name="human", channel=channel)
    assert {key for key, name in sources.items() if getattr(engine, name).await_count} == expected
    if channel == "heartbeat":
        engine._channel_e_pending_tasks.assert_awaited_once_with()


async def test_source_failure_does_not_lose_notifications(temp_anima_dir, monkeypatch):
    from unittest.mock import AsyncMock

    engine = PrimingEngine(temp_anima_dir)
    monkeypatch.setattr(engine, "_collect_pending_human_notifications", AsyncMock(return_value="keep"))
    monkeypatch.setattr(engine, "_channel_a_sender_profile", AsyncMock(side_effect=OSError()))
    result = await engine.prime_memories(channel="chat")
    assert result.pending_human_notifications == "keep"
    assert not result.sender_profile
