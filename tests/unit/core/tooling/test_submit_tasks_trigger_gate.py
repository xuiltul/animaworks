"""submit_tasks availability per trigger.

Heartbeat must expose submit_tasks: the harness never re-executes a ledger
``pending`` task by itself, so the anima re-submits its own pending work
during heartbeat (2026-09-03). Cron runs may also submit, so a scheduled
intake can file one task per new item, and an inbox run can file the work a
message asks for. TaskExec / chat stay closed.
"""

from core.tooling.policy.schemas.builder import build_unified_tool_list
from core.tooling.policy.surface import (
    ToolSurfaceContext,
    resolve_tool_surface,
    submit_tasks_enabled_for_trigger,
)


def test_heartbeat_enables_submit_tasks() -> None:
    assert submit_tasks_enabled_for_trigger("heartbeat")
    assert submit_tasks_enabled_for_trigger("background")
    assert submit_tasks_enabled_for_trigger("background:x")


def test_non_authoring_triggers_stay_closed() -> None:
    for trig in ("", "chat", "task:abc", "consolidation:daily"):
        assert not submit_tasks_enabled_for_trigger(trig), trig


def test_cron_enables_submit_tasks() -> None:
    assert submit_tasks_enabled_for_trigger("cron")
    assert submit_tasks_enabled_for_trigger("cron:daily")


def test_inbox_enables_submit_tasks() -> None:
    assert submit_tasks_enabled_for_trigger("inbox")
    assert submit_tasks_enabled_for_trigger("inbox:rin")
    for mode in ("S", "C", "A"):
        assert "submit_tasks" in resolve_tool_surface(ToolSurfaceContext(), "inbox:rin", mode), mode


def test_cron_tool_surface_contains_submit_tasks() -> None:
    for mode in ("S", "C", "A"):
        names = resolve_tool_surface(ToolSurfaceContext(), "cron:daily", mode)
        assert "submit_tasks" in names, mode
    names = {t["name"] for t in build_unified_tool_list(trigger="cron:daily")}
    assert "submit_tasks" in names


def test_heartbeat_tool_list_contains_submit_tasks() -> None:
    names = {t["name"] for t in build_unified_tool_list(trigger="heartbeat")}
    assert "submit_tasks" in names
    assert "update_task" in names


def test_task_session_tool_list_excludes_submit_tasks() -> None:
    names = {t["name"] for t in build_unified_tool_list(trigger="task:abc")}
    assert "submit_tasks" not in names
