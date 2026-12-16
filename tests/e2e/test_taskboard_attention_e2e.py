from __future__ import annotations

from pathlib import Path

import pytest

from core.memory.priming import channel_e
from core.tasks.queue import TaskQueueManager

pytestmark = pytest.mark.e2e


async def test_taskboard_separates_results_from_queue_end_to_end(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    anima_dir = data_dir / "animas" / "sakura"
    for subdir in ["episodes", "knowledge", "skills", "state"]:
        (anima_dir / subdir).mkdir(parents=True, exist_ok=True)

    queue = TaskQueueManager(anima_dir)
    queue.add_task(
        source="human",
        original_instruction="ship visible work",
        assignee="sakura",
        summary="ship visible work",
        task_id="visible1234",
    )
    queue.add_task(
        source="human",
        original_instruction="pending archive task",
        assignee="sakura",
        summary="pending archive task",
        task_id="hidden1234",
    )

    results_dir = anima_dir / "state" / "task_results"
    results_dir.mkdir(parents=True)
    (results_dir / "hidden1234.md").write_text("hidden completed result", encoding="utf-8")
    (results_dir / "visible-result.md").write_text("fresh completed result", encoding="utf-8")

    output = await channel_e.channel_e_pending_tasks(
        anima_dir,
    )

    assert "ship visible work" not in output
    assert "pending archive task" not in output
    assert "hidden completed result" in output
    assert "fresh completed result" in output
