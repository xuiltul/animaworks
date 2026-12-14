from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from core.activity.logger import ActivityEntry
from core.memory.priming import outbound
from core.memory.priming.channel_e import _itemize_pending_tasks
from core.memory.priming.items import MemoryItem, render_items, select_within_budget
from core.text.tokens import estimate_tokens


def test_select_within_budget_keeps_whole_items_in_priority_order() -> None:
    lower = MemoryItem("recent_activity", "lower", "低" * 40, updated="2026-09-07T10:00:00+09:00", rank=1)
    older = MemoryItem("recent_activity", "older", "古" * 40, updated="2026-09-07T09:00:00+09:00", rank=2)
    newer = MemoryItem("recent_activity", "newer", "新" * 40, updated="2026-09-07T11:00:00+09:00", rank=2)
    budget = estimate_tokens(render_items([newer, older], ""))

    selected = select_within_budget([lower, older, newer], budget)

    assert selected == [newer, older]
    assert estimate_tokens(render_items(selected, "")) <= budget
    assert all(item.text in render_items(selected, "") for item in selected)
    assert lower.text not in render_items(selected, "")


def test_pending_tasks_are_split_with_task_ids_as_keys() -> None:
    items = _itemize_pending_tasks(
        "## Active Parallel Tasks\n"
        "- [task-a] First task (running 1m)\n"
        "  first description\n"
        "- [task-b] Second task (running 2m)"
    )

    assert [item.key for item in items] == ["task-a", "task-b"]
    assert "first description" in items[0].text
    assert "Second task" in items[1].text


@pytest.mark.asyncio
async def test_recent_outbound_returns_one_item_per_activity(tmp_path: Path, monkeypatch) -> None:
    anima_dir = tmp_path / "animas" / "mei"
    anima_dir.mkdir(parents=True)
    entry = ActivityEntry(
        ts="2026-09-07T12:00:00+09:00",
        type="message_sent",
        summary="release report sent",
        from_person="mei",
        to_person="human",
    )

    class FakeActivityLogger:
        def __init__(self, path: Path) -> None:
            assert path == anima_dir

        def recent(self, **kwargs):
            return [entry]

    monkeypatch.setattr("core.activity.logger.ActivityLogger", FakeActivityLogger)
    monkeypatch.setattr(outbound, "now_local", lambda: datetime.fromisoformat(entry.ts))

    output = await outbound.collect_recent_outbound(anima_dir)

    assert len(output.items) == 1
    assert output.items[0].key == f"{entry.ts}||mei"
    assert "release report sent" in output.items[0].text
