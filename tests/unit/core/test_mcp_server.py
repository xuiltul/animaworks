"""Unit tests for AnimaWorks MCP server."""
# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from mcp.types import TextContent, Tool

# ── Expected internal tool names (fixed set) ─────────────────────────

EXPECTED_INTERNAL_TOOL_NAMES: frozenset[str] = frozenset(
    {
        # AW-essential tools (unified architecture)
        "search_memory",
        "read_memory_file",
        "write_memory_file",
        "send_message",
        "call_human",
        "delegate_task",
        "submit_tasks",
        "update_task",
        "create_skill",
        "promote_procedure_to_skill",
        "curate_skills",
        "archive_skill",
        "restore_skill",
        "block_skill",
        "unblock_skill",
        "delete_skill",
        "set_skill_lifecycle",
    }
)


# ── TestMcpToolSchemas ───────────────────────────────────────────────


class TestMcpToolSchemas:
    """Tests for the static MCP_TOOLS list built at import time."""

    def test_mcp_tools_includes_all_internal(self) -> None:
        """MCP_TOOLS includes at least all AW-essential tools."""
        from core.mcp.server import MCP_TOOLS

        actual_names = {t.name for t in MCP_TOOLS}
        assert actual_names >= EXPECTED_INTERNAL_TOOL_NAMES

    def test_all_expected_internal_tool_names_present(self) -> None:
        """All AW-essential tool names are present in MCP_TOOLS."""
        from core.mcp.server import MCP_TOOLS

        actual_names = {t.name for t in MCP_TOOLS}
        assert actual_names >= EXPECTED_INTERNAL_TOOL_NAMES

    def test_discover_tools_not_exposed(self) -> None:
        """discover_tools is no longer in the MCP tool list."""
        from core.mcp.server import MCP_TOOLS

        actual_names = {t.name for t in MCP_TOOLS}
        assert "discover_tools" not in actual_names
        assert "post_channel" not in actual_names

    def test_each_tool_has_nonempty_description(self) -> None:
        """Every tool has a non-empty description string."""
        from core.mcp.server import MCP_TOOLS

        for tool in MCP_TOOLS:
            assert isinstance(tool.description, str), f"Tool '{tool.name}' description is not a string"
            assert len(tool.description) > 0, f"Tool '{tool.name}' has an empty description"

    def test_each_tool_has_object_input_schema(self) -> None:
        """Every tool has an inputSchema with type 'object'."""
        from core.mcp.server import MCP_TOOLS

        for tool in MCP_TOOLS:
            schema = tool.inputSchema
            assert isinstance(schema, dict), f"Tool '{tool.name}' inputSchema is not a dict"
            assert schema.get("type") == "object", (
                f"Tool '{tool.name}' inputSchema type is '{schema.get('type')}', expected 'object'"
            )


# ── TestBuildMcpTools ────────────────────────────────────────────────


class TestBuildMcpTools:
    """Tests for the _build_mcp_tools() helper function."""

    def test_returns_tuple(self) -> None:
        """_build_mcp_tools() returns a (tools, exposed_names) tuple."""
        from core.mcp.server import _build_mcp_tools

        result = _build_mcp_tools()
        assert isinstance(result, tuple)
        tools, exposed = result
        assert isinstance(tools, list)
        assert isinstance(exposed, frozenset)
        for tool in tools:
            assert isinstance(tool, Tool)

    def test_internal_tools_always_included(self) -> None:
        """The shared MCP profile is materialized by the MCP server."""
        from core.mcp.server import _build_mcp_tools
        from core.tooling.policy.surface import MCP_TOOL_NAMES

        tools, exposed = _build_mcp_tools()
        expected = frozenset(MCP_TOOL_NAMES)
        actual_names = {t.name for t in tools}
        assert actual_names >= expected
        assert exposed >= expected

    def test_outcome_tools_are_exposed(self) -> None:
        from core.mcp.server import _build_mcp_tools
        from core.tooling.policy.surface import MCP_TOOL_NAMES

        tools, _ = _build_mcp_tools()
        actual_names = {t.name for t in tools}
        assert "report_procedure_outcome" in MCP_TOOL_NAMES
        assert "report_knowledge_outcome" in MCP_TOOL_NAMES
        assert "report_procedure_outcome" in actual_names
        assert "report_knowledge_outcome" in actual_names


# ── TestListToolsHandler ─────────────────────────────────────────────


class TestListToolsHandler:
    """Tests for the list_tools() MCP handler with dynamic supervisor filtering."""

    async def test_filters_submit_tasks_in_normal_supervisor_session(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """list_tools() hides submit_tasks even when Anima has subordinates."""
        import core.mcp.server as mcp_mod
        from core.mcp.server import MCP_TOOLS, list_tools

        monkeypatch.setenv("ANIMAWORKS_TRIGGER", "")
        with (
            patch.object(mcp_mod, "_is_supervisor", True),
            patch.object(mcp_mod, "_has_newstaff", True),
            patch.object(mcp_mod, "_has_notification_channels_for_anima", return_value=True),
        ):
            result = await list_tools()

        result_names = {t.name for t in result}
        assert "submit_tasks" not in result_names
        assert result_names == {
            t.name for t in MCP_TOOLS if t.name not in {"submit_tasks", "attach_file", "heartbeat_done"}
        }

    async def test_background_session_can_list_submit_tasks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """submit_tasks is listed only for explicit background task-authoring sessions.

        ``background:*`` is a scoped (default) trigger, so skill-management
        tools are still omitted but submit_tasks is advertised.
        """
        import core.mcp.server as mcp_mod
        from core.mcp.server import list_tools

        monkeypatch.setenv("ANIMAWORKS_TRIGGER", "background:manual")
        with (
            patch.object(mcp_mod, "_is_supervisor", True),
            patch.object(mcp_mod, "_has_newstaff", True),
        ):
            result = await list_tools()

        result_names = {t.name for t in result}
        assert "submit_tasks" in result_names
        # background is a scoped trigger -> skill-management tools are omitted
        from core.tooling.policy.surface import SKILL_MANAGEMENT_TOOL_NAMES

        assert not result_names & SKILL_MANAGEMENT_TOOL_NAMES

    async def test_message_reply_lists_attach_file(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """attach_file is listed only for triggers that reply to a chat message."""
        import core.mcp.server as mcp_mod
        from core.mcp.server import list_tools

        monkeypatch.setenv("ANIMAWORKS_TRIGGER", "message:user")
        with (
            patch.object(mcp_mod, "_is_supervisor", True),
            patch.object(mcp_mod, "_has_newstaff", True),
            patch.object(mcp_mod, "_has_notification_channels_for_anima", return_value=True),
        ):
            result = await list_tools()

        assert "attach_file" in {tool.name for tool in result}

    async def test_filters_supervisor_tools_when_non_supervisor(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """list_tools() excludes delegate_task when Anima has no subordinates."""
        import core.mcp.server as mcp_mod
        from core.mcp.server import MCP_TOOLS, list_tools

        monkeypatch.setenv("ANIMAWORKS_TRIGGER", "")
        with (
            patch.object(mcp_mod, "_is_supervisor", False),
            patch.object(mcp_mod, "_has_newstaff", True),
            patch.object(mcp_mod, "_has_notification_channels_for_anima", return_value=False),
        ):
            result = await list_tools()

        result_names = {t.name for t in result}
        assert "delegate_task" not in result_names
        assert result_names == {
            t.name
            for t in MCP_TOOLS
            if t.name
            not in {"delegate_task", "submit_tasks", "call_human", "attach_file", "heartbeat_done", "review_initiative"}
        }

    async def test_includes_create_anima_when_newstaff_skill(self) -> None:
        """list_tools() exposes create_anima when anima has newstaff skill."""
        import core.mcp.server as mcp_mod
        from core.mcp.server import list_tools

        with (
            patch.object(mcp_mod, "_is_supervisor", True),
            patch.object(mcp_mod, "_has_newstaff", True),
        ):
            result = await list_tools()

        assert "create_anima" in {t.name for t in result}

    async def test_excludes_create_anima_without_newstaff_skill(self) -> None:
        """list_tools() hides create_anima when anima lacks newstaff skill."""
        import core.mcp.server as mcp_mod
        from core.mcp.server import list_tools

        with (
            patch.object(mcp_mod, "_is_supervisor", True),
            patch.object(mcp_mod, "_has_newstaff", False),
        ):
            result = await list_tools()

        assert "create_anima" not in {t.name for t in result}

    def test_mcp_surface_has_only_delegate_task_for_supervisors(self) -> None:
        from core.tooling.policy.surface import ToolSurfaceContext, resolve_tool_surface

        regular = set(resolve_tool_surface(ToolSurfaceContext(), "chat", "S"))
        supervisor = set(resolve_tool_surface(ToolSurfaceContext(has_subordinates=True), "chat", "S"))
        assert "delegate_task" not in regular
        assert "delegate_task" in supervisor
        assert "ping_subordinate" not in supervisor

    def test_list_tools_is_async(self) -> None:
        """list_tools should be a coroutine function."""
        import asyncio

        from core.mcp.server import list_tools

        assert asyncio.iscoroutinefunction(list_tools)

    async def test_environment_whitelist_limits_list_tools(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import core.mcp.server as mcp_mod

        monkeypatch.setenv("ANIMAWORKS_TRIGGER", "")
        monkeypatch.setenv(
            "ANIMAWORKS_MCP_TOOLS",
            "search_memory,read_memory_file,not_exposed",
        )
        tools, exposed = mcp_mod._build_mcp_tools()
        with (
            patch.object(mcp_mod, "MCP_TOOLS", tools),
            patch.object(mcp_mod, "_EXPOSED_NAMES", exposed),
            patch.object(mcp_mod, "_is_supervisor", False),
            patch.object(mcp_mod, "_has_newstaff", False),
        ):
            result = await mcp_mod.list_tools()

        assert {tool.name for tool in result} == {"search_memory", "read_memory_file"}
        assert exposed == frozenset({"search_memory", "read_memory_file"})


# ── TestCallToolHandler ──────────────────────────────────────────────


class TestCallToolHandler:
    """Tests for the call_tool() MCP handler."""

    async def test_rejects_tool_not_in_exposed_set(self) -> None:
        """call_tool() rejects tool names outside the resolved MCP surface."""
        import core.mcp.server as mcp_mod

        result = await mcp_mod.call_tool("nonexistent_tool", {"arg": "val"})

        assert len(result) == 1
        assert isinstance(result[0], TextContent)
        payload = json.loads(result[0].text)
        assert payload["status"] == "error"
        assert payload["error_type"] == "ToolNotFound"
        assert "nonexistent_tool" in payload["message"]

    async def test_rejects_tool_name_not_in_exposed_names(self) -> None:
        """call_tool() rejects a tool not in the dynamic _EXPOSED_NAMES set."""
        import core.mcp.server as mcp_mod

        # A completely fabricated name that won't be in any exposed set
        result = await mcp_mod.call_tool("__totally_fake_tool__", {"query": "test"})

        assert len(result) == 1
        payload = json.loads(result[0].text)
        assert payload["status"] == "error"
        assert payload["error_type"] == "ToolNotFound"

    async def test_returns_error_when_tool_handler_not_initialised(self) -> None:
        """When _get_tool_handler returns None, returns error TextContent."""
        import core.mcp.server as mcp_mod

        with (
            patch.object(mcp_mod, "_get_tool_handler", return_value=None),
            patch.object(mcp_mod, "_init_error", "Test init error"),
        ):
            result = await mcp_mod.call_tool("send_message", {"to": "x", "content": "y"})

        assert len(result) == 1
        assert isinstance(result[0], TextContent)
        assert result[0].type == "text"
        payload = json.loads(result[0].text)
        assert payload["status"] == "error"
        assert payload["error_type"] == "InitError"
        assert "Test init error" in payload["message"]

    async def test_blocks_submit_tasks_in_normal_session(self) -> None:
        """call_tool() blocks submit_tasks outside explicit background sessions."""
        import core.mcp.server as mcp_mod

        result = await mcp_mod.call_tool("submit_tasks", {"batch_id": "b1", "tasks": []})

        assert len(result) == 1
        payload = json.loads(result[0].text)
        assert payload["status"] == "error"
        assert payload["error_type"] == "ToolBlocked"

    async def test_blocks_attach_file_outside_message_reply(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """call_tool() blocks attach_file when the trigger is not a chat reply."""
        import core.mcp.server as mcp_mod

        monkeypatch.setenv("ANIMAWORKS_TRIGGER", "heartbeat")
        result = await mcp_mod.call_tool("attach_file", {"path": "/tmp/x"})

        assert len(result) == 1
        payload = json.loads(result[0].text)
        assert payload["status"] == "error"
        assert payload["error_type"] == "ToolBlocked"
        assert "attach_file" in payload["message"]

    async def test_blocks_workspace_access_during_consolidation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import core.mcp.server as mcp_mod

        monkeypatch.setenv("ANIMAWORKS_TRIGGER", "consolidation:daily")
        result = await mcp_mod.call_tool("grant_workspace_access", {"alias": "x", "path": "/tmp/x"})

        payload = json.loads(result[0].text)
        assert payload["error_type"] == "ToolBlocked"
        assert "consolidation" in payload["message"]

    async def test_blocks_create_anima_without_newstaff(self) -> None:
        """call_tool() blocks create_anima when newstaff skill is missing."""
        import core.mcp.server as mcp_mod

        with patch.object(mcp_mod, "_has_newstaff", False):
            result = await mcp_mod.call_tool(
                "create_anima",
                {"character_sheet_content": "# Character: x"},
            )

        assert len(result) == 1
        payload = json.loads(result[0].text)
        assert payload["status"] == "error"
        assert payload["error_type"] == "ToolBlocked"
        assert "newstaff" in payload["message"].lower()

    async def test_returns_error_when_init_error_is_none(self) -> None:
        """When handler is None and _init_error is also None, uses fallback message."""
        import core.mcp.server as mcp_mod

        with patch.object(mcp_mod, "_get_tool_handler", return_value=None), patch.object(mcp_mod, "_init_error", None):
            result = await mcp_mod.call_tool("send_message", {"to": "x", "content": "y"})

        assert len(result) == 1
        payload = json.loads(result[0].text)
        assert payload["status"] == "error"
        assert payload["error_type"] == "InitError"
        assert "not available" in payload["message"]

    async def test_returns_error_when_tool_handler_raises(self) -> None:
        """When ToolHandler.handle() raises, returns UnhandledError TextContent."""
        import core.mcp.server as mcp_mod

        mock_handler = MagicMock()
        mock_handler.handle.side_effect = RuntimeError("boom")

        with patch.object(mcp_mod, "_get_tool_handler", return_value=mock_handler):
            result = await mcp_mod.call_tool("send_message", {"to": "x", "content": "y"})

        assert len(result) == 1
        assert isinstance(result[0], TextContent)
        payload = json.loads(result[0].text)
        assert payload["status"] == "error"
        assert payload["error_type"] == "UnhandledError"
        assert "send_message" in payload["message"]
        assert "boom" in payload["message"]

    async def test_returns_result_on_success(self) -> None:
        """When ToolHandler.handle() returns a result, returns wrapped TextContent."""
        import core.mcp.server as mcp_mod

        mock_handler = MagicMock()
        mock_handler.handle.return_value = '{"status": "ok", "data": "hello"}'

        with patch.object(mcp_mod, "_get_tool_handler", return_value=mock_handler):
            result = await mcp_mod.call_tool("send_message", {"to": "x", "content": "y"})

        assert len(result) == 1
        assert isinstance(result[0], TextContent)
        assert result[0].type == "text"
        assert '<tool_result tool="send_message" trust="trusted">' in result[0].text
        assert '{"status": "ok", "data": "hello"}' in result[0].text
        assert "</tool_result>" in result[0].text
        mock_handler.handle.assert_called_once_with("send_message", {"to": "x", "content": "y"})

    async def test_search_memory_injects_project_from_environment(self, monkeypatch) -> None:
        import core.mcp.server as mcp_mod

        mock_handler = MagicMock()
        mock_handler.handle.return_value = '{"status": "ok"}'
        monkeypatch.setenv("ANIMAWORKS_MCP_PROJECT", "animaworks")

        with patch.object(mcp_mod, "_get_tool_handler", return_value=mock_handler):
            await mcp_mod.call_tool("search_memory", {"query": "test"})

        mock_handler.handle.assert_called_once_with(
            "search_memory",
            {"query": "test", "project": "animaworks"},
        )

    async def test_search_memory_explicit_project_overrides_environment(self, monkeypatch) -> None:
        import core.mcp.server as mcp_mod

        mock_handler = MagicMock()
        mock_handler.handle.return_value = '{"status": "ok"}'
        monkeypatch.setenv("ANIMAWORKS_MCP_PROJECT", "default")

        with patch.object(mcp_mod, "_get_tool_handler", return_value=mock_handler):
            await mcp_mod.call_tool("search_memory", {"query": "test", "project": "explicit"})

        mock_handler.handle.assert_called_once_with(
            "search_memory",
            {"query": "test", "project": "explicit"},
        )

    async def test_passes_empty_dict_when_arguments_none(self) -> None:
        """When arguments is None, passes {} to ToolHandler.handle()."""
        import core.mcp.server as mcp_mod

        mock_handler = MagicMock()
        mock_handler.handle.return_value = '{"status": "ok"}'

        with patch.object(mcp_mod, "_get_tool_handler", return_value=mock_handler):
            result = await mcp_mod.call_tool("send_message", None)

        assert result
        mock_handler.handle.assert_called_once_with("send_message", {})

    async def test_returns_tool_timeout_when_handler_exceeds_limit(self) -> None:
        """When handler.handle() exceeds the resolved timeout, returns ToolTimeout."""
        import time

        import core.mcp.server as mcp_mod

        mock_handler = MagicMock()
        mock_handler.handle.side_effect = lambda *_a, **_k: time.sleep(1.0)

        with (
            patch.object(mcp_mod, "_get_tool_handler", return_value=mock_handler),
            patch.object(mcp_mod, "_resolve_tool_timeout", return_value=0.1),
        ):
            result = await mcp_mod.call_tool("search_memory", {"query": "test"})

        assert len(result) == 1
        assert isinstance(result[0], TextContent)
        payload = json.loads(result[0].text)
        assert payload["status"] == "error"
        assert payload["error_type"] == "ToolTimeout"
        assert "search_memory" in payload["message"]
        assert "timed out" in payload["message"].lower()

    async def test_success_unaffected_by_timeout_wrapper(self) -> None:
        """Fast-returning handlers still return normal wrapped results."""
        import core.mcp.server as mcp_mod

        mock_handler = MagicMock()
        mock_handler.handle.return_value = '{"status": "ok", "data": "fast"}'

        with (
            patch.object(mcp_mod, "_get_tool_handler", return_value=mock_handler),
            patch.object(mcp_mod, "_resolve_tool_timeout", return_value=5.0),
        ):
            result = await mcp_mod.call_tool("send_message", {"to": "x", "content": "y"})

        assert len(result) == 1
        assert isinstance(result[0], TextContent)
        assert '<tool_result tool="send_message" trust="trusted">' in result[0].text
        assert '{"status": "ok", "data": "fast"}' in result[0].text
        assert "</tool_result>" in result[0].text

    async def test_raw_timeout_error_when_timeout_disabled_is_unhandled(self) -> None:
        """When timeout is disabled (None), a raw TimeoutError from the handler
        must not become ToolTimeout (and must not TypeError on %.0f formatting).
        """
        import core.mcp.server as mcp_mod

        mock_handler = MagicMock()
        mock_handler.handle.side_effect = TimeoutError("socket timed out")

        with (
            patch.object(mcp_mod, "_get_tool_handler", return_value=mock_handler),
            patch.object(mcp_mod, "_resolve_tool_timeout", return_value=None),
        ):
            result = await mcp_mod.call_tool("send_message", {"to": "x", "content": "y"})

        assert len(result) == 1
        assert isinstance(result[0], TextContent)
        payload = json.loads(result[0].text)
        assert payload["status"] == "error"
        assert payload["error_type"] != "ToolTimeout"
        assert payload["error_type"] == "UnhandledError"
        assert "socket timed out" in payload["message"]


# ── TestTriggerScopedTools ────────────────────────────────────────────────


class TestTriggerScopedTools:
    """Tests for trigger-based aw MCP tool set selection."""

    from core.tooling.policy.surface import SKILL_MANAGEMENT_TOOL_NAMES as SKILL_MANAGEMENT

    def test_default_triggers_omit_skill_management(self) -> None:
        """chat / inbox / cron / task (and friends) drop skill-management tools."""
        from core.tooling.policy.surface import ToolSurfaceContext, resolve_tool_surface

        context = ToolSurfaceContext(has_subordinates=True, has_newstaff_skill=True, include_notification_tools=True)
        for trigger in ("chat", "inbox", "cron", "task", "message", "background:manual"):
            names = set(resolve_tool_surface(context, trigger, "S"))
            assert not names & self.SKILL_MANAGEMENT, trigger
            assert "search_memory" in names
            assert "send_message" in names

    def test_heartbeat_keeps_skill_management(self) -> None:
        """heartbeat and consolidation keep every tool."""
        from core.tooling.policy.surface import ToolSurfaceContext, resolve_tool_surface

        context = ToolSurfaceContext(has_subordinates=True, has_newstaff_skill=True, include_notification_tools=True)
        for trigger in ("heartbeat", "heartbeat:seeded", "consolidation", "consolidation:cc"):
            names = set(resolve_tool_surface(context, trigger, "S"))
            assert names >= self.SKILL_MANAGEMENT, trigger
            assert "curate_skills" in names

    def test_empty_trigger_keeps_everything(self) -> None:
        """An unknown/empty trigger keeps the full default set (safe default)."""
        from core.tooling.policy.surface import MCP_TOOL_NAMES, ToolSurfaceContext, resolve_tool_surface

        context = ToolSurfaceContext(has_subordinates=True, has_newstaff_skill=True, include_notification_tools=True)
        assert set(resolve_tool_surface(context, "", "S")) == set(MCP_TOOL_NAMES) - {
            "submit_tasks",
            "attach_file",
            "heartbeat_done",
        }

    def test_heartbeat_done_only_in_heartbeat_and_review_only_for_supervisors(self) -> None:
        from core.tooling.policy.surface import ToolSurfaceContext, resolve_tool_surface

        supervisor = ToolSurfaceContext(has_subordinates=True)
        worker = ToolSurfaceContext(has_subordinates=False)
        for mode in ("S", "C", "A"):
            assert "heartbeat_done" in resolve_tool_surface(supervisor, "heartbeat", mode)
            assert "heartbeat_done" not in resolve_tool_surface(supervisor, "cron:daily", mode)
            assert "heartbeat_done" not in resolve_tool_surface(supervisor, "message:taka", mode)
            assert "review_initiative" in resolve_tool_surface(supervisor, "cron:retro", mode)
            assert "review_initiative" not in resolve_tool_surface(worker, "heartbeat", mode)

    def test_mcp_tools_env_for_trigger_scoped(self) -> None:
        """A scoped trigger pins an explicit reduced ANIMAWORKS_MCP_TOOLS value."""
        from core.mcp.server import _mcp_tools_env_for_trigger

        value = _mcp_tools_env_for_trigger("inbox", enabled=True)
        assert value is not None
        names = set(value.split(","))
        assert not names & self.SKILL_MANAGEMENT
        assert "search_memory" in names
        assert "attach_file" not in names

    def test_mcp_tools_env_for_message_reply_includes_attach_file(self) -> None:
        """A web-chat reply trigger advertises attach_file to the MCP subprocess."""
        from core.mcp.server import _mcp_tools_env_for_trigger

        value = _mcp_tools_env_for_trigger("message:user", enabled=True)
        assert value is not None
        assert "attach_file" in set(value.split(","))

    def test_mcp_tools_env_for_trigger_full_returns_none(self) -> None:
        """heartbeat and disabled config leave the env var unset (full tool set)."""
        from core.mcp.server import _mcp_tools_env_for_trigger

        assert _mcp_tools_env_for_trigger("heartbeat", enabled=True) is None
        assert _mcp_tools_env_for_trigger("inbox", enabled=False) is None

    @staticmethod
    def _config_with_trigger_scoped(trigger_scoped: bool) -> MagicMock:
        cfg = MagicMock()
        cfg.mcp.trigger_scoped_tools = trigger_scoped
        return cfg

    async def test_trigger_scoped_tools_false_includes_skill_management(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """mcp.trigger_scoped_tools=false exposes skill tools for a scoped trigger."""
        import core.mcp.server as mcp_mod
        from core.mcp.server import list_tools

        monkeypatch.setenv("ANIMAWORKS_TRIGGER", "chat")
        with (
            patch("core.config.models.load_config", return_value=self._config_with_trigger_scoped(False)),
            patch.object(mcp_mod, "_is_supervisor", True),
            patch.object(mcp_mod, "_has_newstaff", True),
        ):
            result = await list_tools()
        result_names = {t.name for t in result}
        assert result_names & self.SKILL_MANAGEMENT

    async def test_trigger_scoped_tools_true_excludes_skill_management(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """mcp.trigger_scoped_tools=true keeps scoping (skill tools hidden for chat)."""
        import core.mcp.server as mcp_mod
        from core.mcp.server import list_tools

        monkeypatch.setenv("ANIMAWORKS_TRIGGER", "chat")
        with (
            patch("core.config.models.load_config", return_value=self._config_with_trigger_scoped(True)),
            patch.object(mcp_mod, "_is_supervisor", True),
            patch.object(mcp_mod, "_has_newstaff", True),
        ):
            result = await list_tools()
        result_names = {t.name for t in result}
        assert not result_names & self.SKILL_MANAGEMENT

    def test_inbox_tool_json_total_under_12500(self) -> None:
        """Inbox-trigger aw MCP tool definitions stay under 12,500 chars.

        The budget grew from 12,000 when inbox runs gained submit_tasks, so an
        inbox message that asks for multi-step work can be filed as a task.

        Simulates the published set for a normal (non-supervisor, non-newstaff)
        Anima in an inbox run: trigger scoping + supervisor + newstaff gates
        + the runtime submit_tasks block.
        """
        import core.mcp.server as mcp_mod
        from core.tooling.policy.surface import ToolSurfaceContext, resolve_tool_surface

        tools, _exposed = mcp_mod._build_mcp_tools()
        by_name = {t.name: t for t in tools}
        names = set(resolve_tool_surface(ToolSurfaceContext(), "inbox", "S"))

        total = sum(
            len(
                json.dumps(
                    {"description": by_name[n].description, "inputSchema": by_name[n].inputSchema},
                    ensure_ascii=False,
                )
            )
            for n in names
        )
        assert total <= 12500, f"inbox MCP tool JSON total {total} > 12500"

    def test_create_anima_not_advertised_without_newstaff(self) -> None:
        """create_anima is not sent to an Anima without the newstaff skill."""
        import asyncio

        import core.mcp.server as mcp_mod
        from core.mcp.server import list_tools

        with (
            patch.object(mcp_mod, "_is_supervisor", False),
            patch.object(mcp_mod, "_has_newstaff", False),
        ):
            result = asyncio.run(list_tools())
        assert "create_anima" not in {t.name for t in result}

    def test_skill_tool_not_found_message_mentions_heartbeat(self) -> None:
        """Not-found message for a skill tool hints it is available in heartbeat."""
        from core.mcp.server import _tool_not_found_message

        msg = _tool_not_found_message("curate_skills")
        assert "heartbeat" in msg or "consolidation" in msg
        plain = _tool_not_found_message("search_memory")
        assert isinstance(plain, str) and plain


class TestAgentSdkMcpTriggerEnv:
    """Tests for the Agent SDK injecting ANIMAWORKS_MCP_TOOLS from the trigger."""

    def _executor(self, tmp_path: Path, anima_dir: Path | None = None):
        from core.schemas import ModelConfig

        mc = ModelConfig(model="claude-sonnet-4-6", api_key="test-key", extra_mcp_servers={})
        from core.execution.engines.claude.executor import AgentSDKExecutor

        return AgentSDKExecutor(model_config=mc, anima_dir=anima_dir or (tmp_path / "animas" / "a"))

    def test_scoped_trigger_sets_mcp_tools_env(self, tmp_path: Path) -> None:
        """A scoped trigger propagates ANIMAWORKS_MCP_TOOLS to the subprocess env."""
        from core.execution.session.session_context import RuntimeSessionContext, runtime_session_scope

        executor = self._executor(tmp_path)
        ctx = RuntimeSessionContext.create(session_type="inbox", thread_id="t", trigger="inbox")
        with runtime_session_scope(ctx):
            env = executor._build_mcp_env()
        assert "ANIMAWORKS_MCP_TOOLS" in env
        names = set(env["ANIMAWORKS_MCP_TOOLS"].split(","))
        assert not names & TestTriggerScopedTools.SKILL_MANAGEMENT

    def test_disabled_config_keeps_full_tool_set(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """With config mcp.trigger_scoped_tools=False the env stays unset (full set)."""
        from core.config.schemas import AnimaWorksConfig
        from core.execution.session.session_context import RuntimeSessionContext, runtime_session_scope

        cfg = AnimaWorksConfig()
        cfg.mcp.trigger_scoped_tools = False
        monkeypatch.setattr("core.config.models.load_config", lambda *a, **k: cfg)

        executor = self._executor(tmp_path)
        ctx = RuntimeSessionContext.create(session_type="inbox", thread_id="t", trigger="inbox")
        with runtime_session_scope(ctx):
            env = executor._build_mcp_env()
        assert "ANIMAWORKS_MCP_TOOLS" not in env or env.get("ANIMAWORKS_MCP_TOOLS") == ""

    def test_heartbeat_leaves_full_tool_set(self, tmp_path: Path) -> None:
        """Heartbeat leaves ANIMAWORKS_MCP_TOOLS unset so the full set is advertised."""
        from core.execution.session.session_context import RuntimeSessionContext, runtime_session_scope

        executor = self._executor(tmp_path)
        ctx = RuntimeSessionContext.create(session_type="heartbeat", thread_id="t", trigger="heartbeat")
        with runtime_session_scope(ctx):
            env = executor._build_mcp_env()
        assert "ANIMAWORKS_MCP_TOOLS" not in env


# ── TestResolveToolTimeout ───────────────────────────────────────────


class TestResolveToolTimeout:
    """Tests for _resolve_tool_timeout() pure resolution logic."""

    def test_default_timeout_is_600(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Unknown tools use the hard-coded 600s default."""
        from core.mcp.server import _resolve_tool_timeout

        monkeypatch.delenv("ANIMAWORKS_MCP_TOOL_TIMEOUT_DEFAULT", raising=False)
        assert _resolve_tool_timeout("send_message") == 600.0

    def test_search_memory_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """search_memory is capped at 120s."""
        from core.mcp.server import _resolve_tool_timeout

        monkeypatch.delenv("ANIMAWORKS_MCP_TOOL_TIMEOUT_DEFAULT", raising=False)
        assert _resolve_tool_timeout("search_memory") == 120.0

    def test_create_anima_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """create_anima is allowed 1800s."""
        from core.mcp.server import _resolve_tool_timeout

        monkeypatch.delenv("ANIMAWORKS_MCP_TOOL_TIMEOUT_DEFAULT", raising=False)
        assert _resolve_tool_timeout("create_anima") == 1800.0

    def test_curate_skills_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """curate_skills is allowed 1800s."""
        from core.mcp.server import _resolve_tool_timeout

        monkeypatch.delenv("ANIMAWORKS_MCP_TOOL_TIMEOUT_DEFAULT", raising=False)
        assert _resolve_tool_timeout("curate_skills") == 1800.0

    def test_env_overrides_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """ANIMAWORKS_MCP_TOOL_TIMEOUT_DEFAULT overrides the hard-coded default."""
        from core.mcp.server import _resolve_tool_timeout

        monkeypatch.setenv("ANIMAWORKS_MCP_TOOL_TIMEOUT_DEFAULT", "30")
        assert _resolve_tool_timeout("send_message") == 30.0
        # Per-tool overrides still take precedence over the env default
        assert _resolve_tool_timeout("search_memory") == 120.0

    def test_env_parse_failure_uses_hardcoded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Invalid env value is ignored; hard-coded default is used."""
        from core.mcp.server import _resolve_tool_timeout

        monkeypatch.setenv("ANIMAWORKS_MCP_TOOL_TIMEOUT_DEFAULT", "not-a-number")
        assert _resolve_tool_timeout("send_message") == 600.0

    def test_zero_or_negative_disables_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Resolved value <= 0 returns None (timeout disabled)."""
        from core.mcp.server import _resolve_tool_timeout

        monkeypatch.setenv("ANIMAWORKS_MCP_TOOL_TIMEOUT_DEFAULT", "0")
        assert _resolve_tool_timeout("send_message") is None

        monkeypatch.setenv("ANIMAWORKS_MCP_TOOL_TIMEOUT_DEFAULT", "-1")
        assert _resolve_tool_timeout("send_message") is None


# ── TestGetToolHandler ───────────────────────────────────────────────


class TestGetToolHandler:
    """Tests for the _get_tool_handler() lazy initialisation."""

    def setup_method(self) -> None:
        """Reset module-level globals before each test."""
        import core.mcp.server as mcp_mod

        mcp_mod._tool_handler = None
        mcp_mod._init_error = None

    def teardown_method(self) -> None:
        """Reset module-level globals after each test to avoid leaking."""
        import core.mcp.server as mcp_mod

        mcp_mod._tool_handler = None
        mcp_mod._init_error = None

    def test_returns_none_when_env_not_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When ANIMAWORKS_ANIMA_DIR is not set, returns None and sets _init_error."""
        import core.mcp.server as mcp_mod

        monkeypatch.delenv("ANIMAWORKS_ANIMA_DIR", raising=False)

        result = mcp_mod._get_tool_handler()

        assert result is None
        assert mcp_mod._init_error is not None
        assert "not set" in mcp_mod._init_error

    def test_returns_none_when_dir_does_not_exist(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """When ANIMAWORKS_ANIMA_DIR points to a nonexistent dir, returns None."""
        import core.mcp.server as mcp_mod

        nonexistent = tmp_path / "does_not_exist"
        monkeypatch.setenv("ANIMAWORKS_ANIMA_DIR", str(nonexistent))

        result = mcp_mod._get_tool_handler()

        assert result is None
        assert mcp_mod._init_error is not None
        assert "does not exist" in mcp_mod._init_error

    def test_caches_error_on_subsequent_calls(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """After an error, subsequent calls return None without retrying."""
        import core.mcp.server as mcp_mod

        monkeypatch.delenv("ANIMAWORKS_ANIMA_DIR", raising=False)

        # First call sets the error
        result1 = mcp_mod._get_tool_handler()
        assert result1 is None
        first_error = mcp_mod._init_error

        # Second call returns immediately (cached error)
        result2 = mcp_mod._get_tool_handler()
        assert result2 is None
        assert mcp_mod._init_error is first_error

    def test_returns_cached_handler_if_already_initialised(self) -> None:
        """If _tool_handler is already set, returns it directly."""
        import core.mcp.server as mcp_mod

        sentinel = MagicMock()
        mcp_mod._tool_handler = sentinel

        result = mcp_mod._get_tool_handler()

        assert result is sentinel

    def test_catches_exception_during_initialisation(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """If ToolHandler construction fails, the error is cached."""
        import core.mcp.server as mcp_mod

        # Create a real directory so the env-var and dir-exist checks pass
        anima_dir = tmp_path / "test-anima"
        anima_dir.mkdir()
        monkeypatch.setenv("ANIMAWORKS_ANIMA_DIR", str(anima_dir))

        # Patch MemoryManager to explode so we never reach ToolHandler
        # We need to patch the import inside _get_tool_handler.
        # The function does `from core.memory import MemoryManager`,
        # so patching the name in the server module after import.
        with (
            patch(
                "core.mcp.server.MemoryManager",
                side_effect=RuntimeError("memory init failed"),
                create=True,
            ),
            patch.dict("sys.modules", {}, clear=False),
            patch(
                "core.memory.MemoryManager",
                side_effect=RuntimeError("memory init failed"),
            ),
        ):
            result = mcp_mod._get_tool_handler()

        assert result is None
        assert mcp_mod._init_error is not None
        assert "initialisation failed" in mcp_mod._init_error
        assert "memory init failed" in mcp_mod._init_error

    def test_successful_initialisation(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """When all dependencies succeed, returns a ToolHandler instance."""
        import core.mcp.server as mcp_mod

        anima_dir = tmp_path / "test-anima"
        anima_dir.mkdir()
        monkeypatch.setenv("ANIMAWORKS_ANIMA_DIR", str(anima_dir))

        mock_memory = MagicMock()
        mock_messenger = MagicMock()
        mock_shared_dir = tmp_path / "shared"
        mock_shared_dir.mkdir()
        mock_tool_handler = MagicMock()

        with (
            patch("core.memory.MemoryManager", return_value=mock_memory),
            patch("core.paths.get_shared_dir", return_value=mock_shared_dir),
            patch("core.messaging.messenger.Messenger", return_value=mock_messenger),
            patch("core.tooling.handler.ToolHandler", return_value=mock_tool_handler) as mock_th_cls,
            patch("core.config.models.load_config"),
            patch("core.notification.notifier.HumanNotifier") as mock_hn_cls,
            patch("core.tooling.policy.registry.TOOL_MODULES", {"web_search": None}),
            patch("core.integrations.discover_common_tools", return_value={}),
            patch("core.integrations.discover_personal_tools", return_value={}),
        ):
            # HumanNotifier with no channels -> None
            mock_hn_inst = MagicMock()
            mock_hn_inst.channel_count = 0
            mock_hn_cls.from_config.return_value = mock_hn_inst

            result = mcp_mod._get_tool_handler()

        assert result is mock_tool_handler
        assert mcp_mod._tool_handler is mock_tool_handler
        assert mcp_mod._init_error is None
        # ToolHandler was constructed with correct anima_dir
        mock_th_cls.assert_called_once()
        call_kwargs = mock_th_cls.call_args.kwargs
        assert call_kwargs["anima_dir"] == anima_dir
        assert call_kwargs["memory"] is mock_memory
        assert call_kwargs["messenger"] is mock_messenger
        # human_notifier should be None (channel_count=0)
        assert call_kwargs["human_notifier"] is None

    def test_successful_init_with_human_notifier(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """When HumanNotifier has channels, it is passed to ToolHandler."""
        import core.mcp.server as mcp_mod

        anima_dir = tmp_path / "test-anima"
        anima_dir.mkdir()
        monkeypatch.setenv("ANIMAWORKS_ANIMA_DIR", str(anima_dir))

        mock_memory = MagicMock()
        mock_messenger = MagicMock()
        mock_shared_dir = tmp_path / "shared"
        mock_shared_dir.mkdir()
        mock_tool_handler = MagicMock()
        mock_hn_inst = MagicMock()
        mock_hn_inst.channel_count = 2  # Has channels

        with (
            patch("core.memory.MemoryManager", return_value=mock_memory),
            patch("core.paths.get_shared_dir", return_value=mock_shared_dir),
            patch("core.messaging.messenger.Messenger", return_value=mock_messenger),
            patch("core.tooling.handler.ToolHandler", return_value=mock_tool_handler) as mock_th_cls,
            patch("core.config.models.load_config"),
            patch("core.notification.notifier.HumanNotifier") as mock_hn_cls,
            patch("core.tooling.policy.registry.TOOL_MODULES", {}),
            patch("core.integrations.discover_common_tools", return_value={}),
            patch("core.integrations.discover_personal_tools", return_value={}),
        ):
            mock_hn_cls.from_config.return_value = mock_hn_inst

            result = mcp_mod._get_tool_handler()

        assert result is mock_tool_handler
        call_kwargs = mock_th_cls.call_args.kwargs
        assert call_kwargs["human_notifier"] is mock_hn_inst

    def test_human_notifier_failure_is_tolerated(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """If HumanNotifier init fails, ToolHandler still initialises."""
        import core.mcp.server as mcp_mod

        anima_dir = tmp_path / "test-anima"
        anima_dir.mkdir()
        monkeypatch.setenv("ANIMAWORKS_ANIMA_DIR", str(anima_dir))

        mock_memory = MagicMock()
        mock_messenger = MagicMock()
        mock_shared_dir = tmp_path / "shared"
        mock_shared_dir.mkdir()
        mock_tool_handler = MagicMock()

        with (
            patch("core.memory.MemoryManager", return_value=mock_memory),
            patch("core.paths.get_shared_dir", return_value=mock_shared_dir),
            patch("core.messaging.messenger.Messenger", return_value=mock_messenger),
            patch("core.tooling.handler.ToolHandler", return_value=mock_tool_handler) as mock_th_cls,
            patch("core.config.models.load_config", side_effect=RuntimeError("no config")),
            patch("core.tooling.policy.registry.TOOL_MODULES", {}),
            patch("core.integrations.discover_common_tools", return_value={}),
            patch("core.integrations.discover_personal_tools", return_value={}),
        ):
            result = mcp_mod._get_tool_handler()

        assert result is mock_tool_handler
        call_kwargs = mock_th_cls.call_args.kwargs
        assert call_kwargs["human_notifier"] is None

    def test_tool_discovery_failure_is_tolerated(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """If tool discovery fails, ToolHandler still initialises with empty tools."""
        import core.mcp.server as mcp_mod

        anima_dir = tmp_path / "test-anima"
        anima_dir.mkdir()
        monkeypatch.setenv("ANIMAWORKS_ANIMA_DIR", str(anima_dir))

        mock_memory = MagicMock()
        mock_messenger = MagicMock()
        mock_shared_dir = tmp_path / "shared"
        mock_shared_dir.mkdir()
        mock_tool_handler = MagicMock()

        with (
            patch("core.memory.MemoryManager", return_value=mock_memory),
            patch("core.paths.get_shared_dir", return_value=mock_shared_dir),
            patch("core.messaging.messenger.Messenger", return_value=mock_messenger),
            patch("core.tooling.handler.ToolHandler", return_value=mock_tool_handler) as mock_th_cls,
            patch("core.config.models.load_config"),
            patch("core.notification.notifier.HumanNotifier") as mock_hn_cls,
            patch("core.tooling.policy.registry.TOOL_MODULES", side_effect=ImportError("no tools")),
            patch("core.integrations.discover_common_tools", return_value={}),
            patch("core.integrations.discover_personal_tools", return_value={}),
        ):
            mock_hn_inst = MagicMock()
            mock_hn_inst.channel_count = 0
            mock_hn_cls.from_config.return_value = mock_hn_inst

            result = mcp_mod._get_tool_handler()

        assert result is mock_tool_handler
        call_kwargs = mock_th_cls.call_args.kwargs
        assert call_kwargs["tool_registry"] == []
        assert call_kwargs["personal_tools"] == {}


# ── TestLoadPermittedCategories ──────────────────────────────────────


class TestLoadPermittedCategories:
    """Tests for _load_permitted_categories() permissions.md parser."""

    def test_no_permissions_file_returns_all(self, tmp_path: Path) -> None:
        """Without permissions.md, all tools are returned."""
        from core.tooling.standalone import _load_permitted_categories

        with (
            patch(
                "core.tooling.policy.registry.TOOL_MODULES",
                {"chatwork": "core.integrations.chatwork", "slack": "core.integrations.slack"},
            ),
            patch("core.tooling.permissions._disabled_service_tools", return_value=set()),
        ):
            result = _load_permitted_categories(tmp_path)
        assert result == {"chatwork", "slack"}

    def test_no_external_tools_section_returns_all(self, tmp_path: Path) -> None:
        """When permissions.md has no 外部ツール section, returns all."""
        from core.tooling.standalone import _load_permitted_categories

        perms = tmp_path / "permissions.md"
        perms.write_text("## 実行できるコマンド\n- git: OK\n", encoding="utf-8")

        with (
            patch("core.tooling.policy.registry.TOOL_MODULES", {"chatwork": "x", "slack": "x"}),
            patch("core.tooling.permissions._disabled_service_tools", return_value=set()),
        ):
            result = _load_permitted_categories(tmp_path)
        assert result == {"chatwork", "slack"}

    def test_whitelist_mode(self, tmp_path: Path) -> None:
        """Individual allow entries produce a whitelist."""
        from core.tooling.standalone import _load_permitted_categories

        perms = tmp_path / "permissions.md"
        perms.write_text(
            "## 外部ツール\n- chatwork: 全権限\n- slack: 読み取りのみ\n",
            encoding="utf-8",
        )

        with (
            patch("core.tooling.policy.registry.TOOL_MODULES", {"chatwork": "x", "slack": "x", "gmail": "x"}),
            patch("core.tooling.permissions._disabled_service_tools", return_value=set()),
        ):
            result = _load_permitted_categories(tmp_path)
        assert result == {"chatwork", "slack"}
        assert "gmail" not in result

    def test_all_yes_mode(self, tmp_path: Path) -> None:
        """'all: yes' enables all tools."""
        from core.tooling.standalone import _load_permitted_categories

        perms = tmp_path / "permissions.md"
        perms.write_text("## 外部ツール\n- all: yes\n", encoding="utf-8")

        with (
            patch("core.tooling.policy.registry.TOOL_MODULES", {"chatwork": "x", "slack": "x", "gmail": "x"}),
            patch("core.tooling.permissions._disabled_service_tools", return_value=set()),
        ):
            result = _load_permitted_categories(tmp_path)
        assert result == {"chatwork", "slack", "gmail"}

    def test_all_yes_with_deny(self, tmp_path: Path) -> None:
        """'all: yes' with individual deny entries."""
        from core.tooling.standalone import _load_permitted_categories

        perms = tmp_path / "permissions.md"
        perms.write_text("## 外部ツール\n- all: yes\n- gmail: no\n", encoding="utf-8")

        with (
            patch("core.tooling.policy.registry.TOOL_MODULES", {"chatwork": "x", "slack": "x", "gmail": "x"}),
            patch("core.tooling.permissions._disabled_service_tools", return_value=set()),
        ):
            result = _load_permitted_categories(tmp_path)
        assert result == {"chatwork", "slack"}
        assert "gmail" not in result


# ── TestExternalToolsInMcpTools ──────────────────────────────────────


class TestExternalToolsInMcpTools:
    """Tests for external tool schema loading in _build_mcp_tools()."""

    def test_use_tool_not_exposed_in_mcp(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """MCP server does NOT expose use_tool (Mode B only)."""
        from core.mcp.server import _build_mcp_tools

        anima_dir = tmp_path / "test-anima"
        anima_dir.mkdir()
        perms = anima_dir / "permissions.md"
        perms.write_text("## 外部ツール\n- chatwork: 全権限\n", encoding="utf-8")
        monkeypatch.setenv("ANIMAWORKS_ANIMA_DIR", str(anima_dir))

        tools, exposed = _build_mcp_tools()

        tool_names = {t.name for t in tools}
        assert "use_tool" not in tool_names
        assert "use_tool" not in exposed

    def test_unpermitted_tools_excluded(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """External tools not in permissions.md are excluded."""
        from core.mcp.server import _build_mcp_tools

        anima_dir = tmp_path / "test-anima"
        anima_dir.mkdir()
        perms = anima_dir / "permissions.md"
        perms.write_text("## 外部ツール\n- chatwork: 全権限\n", encoding="utf-8")
        monkeypatch.setenv("ANIMAWORKS_ANIMA_DIR", str(anima_dir))

        with patch(
            "core.tooling.policy.schemas.load_external_schemas_by_category",
            return_value=[],
        ):
            tools, exposed = _build_mcp_tools()

        tool_names = {t.name for t in tools}
        assert "gmail_send" not in tool_names

    def test_external_tool_dispatch_via_call_tool(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """call_tool() dispatches external tools through ToolHandler."""
        import core.mcp.server as mcp_mod

        # Temporarily add an external tool to the exposed set
        original_exposed = mcp_mod._EXPOSED_NAMES
        mcp_mod._EXPOSED_NAMES = original_exposed | frozenset({"chatwork_send"})

        mock_handler = MagicMock()
        mock_handler.handle.return_value = '{"status": "ok"}'

        try:
            import asyncio

            with patch.object(mcp_mod, "_get_tool_handler", return_value=mock_handler):
                result = asyncio.run(mcp_mod.call_tool("chatwork_send", {"room_id": "123", "body": "test"}))

            assert len(result) == 1
            assert "ok" in result[0].text
            assert "<tool_result" in result[0].text
            mock_handler.handle.assert_called_once_with(
                "chatwork_send",
                {"room_id": "123", "body": "test"},
            )
        finally:
            mcp_mod._EXPOSED_NAMES = original_exposed


# ── TestCallToolTrustWrapping ────────────────────────────────────────


class TestCallToolTrustWrapping:
    """Tests for trust boundary labeling in call_tool()."""

    async def test_untrusted_tool_gets_untrusted_tag(self) -> None:
        """web_search results are wrapped with trust='untrusted'."""
        import core.mcp.server as mcp_mod

        original_exposed = mcp_mod._EXPOSED_NAMES
        mcp_mod._EXPOSED_NAMES = original_exposed | frozenset({"web_search"})

        mock_handler = MagicMock()
        mock_handler.handle.return_value = "Search results here"

        try:
            with patch.object(mcp_mod, "_get_tool_handler", return_value=mock_handler):
                result = await mcp_mod.call_tool("web_search", {"query": "test"})

            assert len(result) == 1
            assert '<tool_result tool="web_search" trust="untrusted">' in result[0].text
            assert "Search results here" in result[0].text
            assert "</tool_result>" in result[0].text
        finally:
            mcp_mod._EXPOSED_NAMES = original_exposed

    async def test_trusted_tool_gets_trusted_tag(self) -> None:
        """search_memory results are wrapped with trust='trusted'."""
        import core.mcp.server as mcp_mod

        mock_handler = MagicMock()
        mock_handler.handle.return_value = "Memory result"

        with patch.object(mcp_mod, "_get_tool_handler", return_value=mock_handler):
            result = await mcp_mod.call_tool("search_memory", {"query": "test"})

        assert len(result) == 1
        assert '<tool_result tool="search_memory" trust="trusted">' in result[0].text
        assert "Memory result" in result[0].text

    async def test_medium_trust_tool_gets_medium_tag(self) -> None:
        """read_file results are wrapped with trust='medium'."""
        import core.mcp.server as mcp_mod

        original_exposed = mcp_mod._EXPOSED_NAMES
        mcp_mod._EXPOSED_NAMES = original_exposed | frozenset({"read_file"})

        mock_handler = MagicMock()
        mock_handler.handle.return_value = "file contents"

        try:
            with patch.object(mcp_mod, "_get_tool_handler", return_value=mock_handler):
                result = await mcp_mod.call_tool("read_file", {"path": "/tmp/x"})

            assert len(result) == 1
            assert '<tool_result tool="read_file" trust="medium">' in result[0].text
            assert "file contents" in result[0].text
        finally:
            mcp_mod._EXPOSED_NAMES = original_exposed

    async def test_empty_result_not_wrapped(self) -> None:
        """Empty tool results are returned as-is (not wrapped)."""
        import core.mcp.server as mcp_mod

        mock_handler = MagicMock()
        mock_handler.handle.return_value = ""

        with patch.object(mcp_mod, "_get_tool_handler", return_value=mock_handler):
            result = await mcp_mod.call_tool("send_message", {"to": "x", "content": "y"})

        assert len(result) == 1
        assert result[0].text == ""
        assert "<tool_result" not in result[0].text

    async def test_error_responses_not_wrapped(self) -> None:
        """Error JSON responses (ToolNotFound, InitError, UnhandledError) have no trust tag."""
        import core.mcp.server as mcp_mod

        # ToolNotFound
        result = await mcp_mod.call_tool("__nonexistent__", {})
        assert "<tool_result" not in result[0].text
        payload = json.loads(result[0].text)
        assert payload["status"] == "error"

        # InitError
        with (
            patch.object(mcp_mod, "_get_tool_handler", return_value=None),
            patch.object(mcp_mod, "_init_error", "init failed"),
        ):
            result = await mcp_mod.call_tool("send_message", {"to": "x", "content": "y"})
        assert "<tool_result" not in result[0].text
        payload = json.loads(result[0].text)
        assert payload["status"] == "error"

        # UnhandledError
        mock_handler = MagicMock()
        mock_handler.handle.side_effect = RuntimeError("boom")
        with patch.object(mcp_mod, "_get_tool_handler", return_value=mock_handler):
            result = await mcp_mod.call_tool("send_message", {"to": "x", "content": "y"})
        assert "<tool_result" not in result[0].text
        payload = json.loads(result[0].text)
        assert payload["status"] == "error"

    async def test_unknown_tool_defaults_to_untrusted(self) -> None:
        """Tools not in TOOL_TRUST_LEVELS default to trust='untrusted'."""
        import core.mcp.server as mcp_mod

        original_exposed = mcp_mod._EXPOSED_NAMES
        mcp_mod._EXPOSED_NAMES = original_exposed | frozenset({"custom_tool_xyz"})

        mock_handler = MagicMock()
        mock_handler.handle.return_value = "custom output"

        try:
            with patch.object(mcp_mod, "_get_tool_handler", return_value=mock_handler):
                result = await mcp_mod.call_tool("custom_tool_xyz", {})

            assert len(result) == 1
            assert '<tool_result tool="custom_tool_xyz" trust="untrusted">' in result[0].text
        finally:
            mcp_mod._EXPOSED_NAMES = original_exposed


# ── TestWrapResultHelper ─────────────────────────────────────────────


class TestWrapResultHelper:
    """Tests for the _wrap_result() helper function."""

    def test_wraps_result_with_trust_tag(self) -> None:
        """_wrap_result applies trust label from TOOL_TRUST_LEVELS."""
        from core.mcp.server import _wrap_result

        wrapped = _wrap_result("search_memory", "some data")
        assert '<tool_result tool="search_memory" trust="trusted">' in wrapped
        assert "some data" in wrapped
        assert "</tool_result>" in wrapped

    def test_returns_empty_unchanged(self) -> None:
        """_wrap_result returns empty strings unchanged."""
        from core.mcp.server import _wrap_result

        assert _wrap_result("search_memory", "") == ""

    def test_fallback_on_import_error(self) -> None:
        """_wrap_result returns raw result when wrap_tool_result import fails."""
        from core.mcp.server import _wrap_result

        with patch(
            "core.trust.wrap_tool_result",
            side_effect=ImportError("no module"),
        ):
            result = _wrap_result("search_memory", "raw data")

        assert result == "raw data"


# ── TestHasSubordinatesForAnima ──────────────────────────────────────


class TestHasSubordinatesForAnima:
    """Tests for _has_subordinates_for_anima() helper."""

    def setup_method(self) -> None:
        import core.mcp.server as mcp_mod

        mcp_mod._is_supervisor = None

    def teardown_method(self) -> None:
        import core.mcp.server as mcp_mod

        mcp_mod._is_supervisor = None

    def test_returns_false_when_env_not_set(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Falls back to False when ANIMAWORKS_ANIMA_DIR is not set."""
        import core.mcp.server as mcp_mod

        monkeypatch.delenv("ANIMAWORKS_ANIMA_DIR", raising=False)
        assert mcp_mod._has_subordinates_for_anima() is False

    def test_returns_true_when_has_subordinates(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Returns True when config.json shows subordinates."""
        import core.mcp.server as mcp_mod

        anima_dir = tmp_path / "animas" / "boss"
        anima_dir.mkdir(parents=True)
        monkeypatch.setenv("ANIMAWORKS_ANIMA_DIR", str(anima_dir))

        config_data = {
            "animas": {
                "boss": {"supervisor": None},
                "worker1": {"supervisor": "boss"},
            }
        }
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config_data), encoding="utf-8")

        with patch("core.paths.get_data_dir", return_value=tmp_path):
            result = mcp_mod._has_subordinates_for_anima()

        assert result is True

    def test_returns_false_when_no_subordinates(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Returns False when config.json shows no subordinates."""
        import core.mcp.server as mcp_mod

        anima_dir = tmp_path / "animas" / "leaf"
        anima_dir.mkdir(parents=True)
        monkeypatch.setenv("ANIMAWORKS_ANIMA_DIR", str(anima_dir))

        config_data = {
            "animas": {
                "boss": {"supervisor": None},
                "leaf": {"supervisor": "boss"},
            }
        }
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config_data), encoding="utf-8")

        with patch("core.paths.get_data_dir", return_value=tmp_path):
            result = mcp_mod._has_subordinates_for_anima()

        assert result is False

    def test_caches_result(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Result is cached on second call."""
        import core.mcp.server as mcp_mod

        mcp_mod._is_supervisor = False
        assert mcp_mod._has_subordinates_for_anima() is False

    def test_config_read_failure_defaults_to_false(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Falls back to False if config.json cannot be read."""
        import core.mcp.server as mcp_mod

        anima_dir = tmp_path / "animas" / "test"
        anima_dir.mkdir(parents=True)
        monkeypatch.setenv("ANIMAWORKS_ANIMA_DIR", str(anima_dir))

        with patch("core.paths.get_data_dir", side_effect=RuntimeError("no dir")):
            result = mcp_mod._has_subordinates_for_anima()

        assert result is False
