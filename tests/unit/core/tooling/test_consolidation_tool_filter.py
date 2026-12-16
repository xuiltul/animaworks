"""Tests for consolidation-trigger tool filtering in build_unified_tool_list."""

from __future__ import annotations

from core.tooling.policy.schemas import build_unified_tool_list


def _tool_names(tools: list[dict]) -> set[str]:
    return {t["name"] for t in tools}


class TestConsolidationToolFilter:
    """Verify delegation/messaging tools are excluded during consolidation."""

    def test_normal_trigger_excludes_submit_tasks(self):
        tools = build_unified_tool_list(
            include_supervisor_tools=True,
            include_create_skill=False,
            trigger="chat",
        )
        names = _tool_names(tools)
        assert "delegate_task" in names
        assert "submit_tasks" not in names
        assert "send_message" in names

    def test_background_trigger_includes_submit_tasks(self):
        tools = build_unified_tool_list(
            include_supervisor_tools=True,
            include_create_skill=False,
            trigger="background:manual",
        )
        names = _tool_names(tools)
        assert "submit_tasks" in names

    def test_empty_trigger_excludes_submit_tasks(self):
        tools = build_unified_tool_list(
            include_supervisor_tools=True,
            include_create_skill=False,
            trigger="",
        )
        names = _tool_names(tools)
        assert "delegate_task" in names
        assert "submit_tasks" not in names
        assert "send_message" in names

    def test_trust_skill_only_available_for_human_triggers(self):
        human = build_unified_tool_list(trigger="message:user")
        heartbeat = build_unified_tool_list(trigger="heartbeat")
        cron = build_unified_tool_list(trigger="cron:daily")
        consolidation = build_unified_tool_list(trigger="consolidation:daily")

        assert "trust_skill" in _tool_names(human)
        assert "trust_skill" not in _tool_names(heartbeat)
        assert "trust_skill" not in _tool_names(cron)
        assert "trust_skill" not in _tool_names(consolidation)
