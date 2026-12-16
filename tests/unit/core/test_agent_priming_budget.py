"""Unit tests for dynamic tool overhead and budget-based fit in PrimingMixin."""
# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


def _make_agent(anima_dir: Path, model: str = "claude-sonnet-4-20250514"):
    """Create AgentCore with all external dependencies mocked."""
    from core.schemas import ModelConfig

    mc = ModelConfig(model=model, api_key="test-key")
    memory = MagicMock()
    memory.read_permissions.return_value = ""
    memory.anima_dir = anima_dir

    messenger = MagicMock()

    with (
        patch("core.agent.agent_core.ToolHandler"),
        patch("core.agent.agent_core.AgentCore._check_sdk", return_value=False),
        patch("core.agent.agent_core.AgentCore._init_tool_registry", return_value=[]),
        patch("core.agent.agent_core.AgentCore._discover_personal_tools", return_value={}),
        patch("core.agent.agent_core.AgentCore._create_executor") as mock_create,
    ):
        mock_executor = MagicMock()
        mock_create.return_value = mock_executor
        from core.agent.agent_core import AgentCore

        agent = AgentCore(anima_dir, memory, mc, messenger)
        agent._executor = mock_executor
    return agent


class TestEstimateToolOverhead:
    """Test dynamic tool overhead estimation."""

    def test_default_returns_minimum(self, tmp_path: Path):
        agent = _make_agent(tmp_path)
        overhead = agent._estimate_tool_overhead()
        assert overhead >= 5000

    def test_many_tools_increases_overhead(self, tmp_path: Path):
        agent = _make_agent(tmp_path)
        agent._tool_registry = ["tool1", "tool2", "tool3"] * 30  # 90 tools
        overhead = agent._estimate_tool_overhead()
        assert overhead > 5000

    def test_overhead_capped_at_max(self, tmp_path: Path):
        agent = _make_agent(tmp_path)
        agent._tool_registry = ["t"] * 500
        overhead = agent._estimate_tool_overhead()
        assert overhead <= 20000

    def test_mode_s_uses_higher_per_schema(self, tmp_path: Path):
        """Mode S/C uses 200 tokens/schema; Mode A uses 150."""
        agent = _make_agent(tmp_path)
        agent._tool_registry = ["t"] * 50  # 50 tools
        overhead_s = agent._estimate_tool_overhead(mode="s")
        overhead_a = agent._estimate_tool_overhead(mode="a")
        assert overhead_s > overhead_a
        assert overhead_s == min(50 * 200, 20000)
        assert overhead_a == min(50 * 150, 20000)


class TestSinglePromptBudget:
    def test_one_build_reserves_message_and_tool_space(self, tmp_path):
        from core.agent.priming import SystemPromptContext
        from core.text.tokens import estimate_tokens

        agent = _make_agent(tmp_path)
        context = SystemPromptContext(None, "a", "hello", "chat", 32000)
        with patch("core.agent.priming.build_system_prompt") as build:
            build.return_value = MagicMock(system_prompt="ok")
            agent._compose_system_prompt(context)
        build.assert_called_once()
        assert build.call_args.kwargs["system_budget"] == 25600 - estimate_tokens(
            "hello"
        ) - agent._estimate_tool_overhead("a")

    def test_real_builder_overflow_fails_instead_of_truncating_authority(self, data_dir, make_anima):
        """Exercise the final AgentCore fit, not just the section allocator."""
        from core.exceptions import ExecutionError
        from core.memory.manager import MemoryManager
        from core.prompt.builder import build_system_prompt

        anima_dir = make_anima("fit-safety")
        identity = "MANDATORY_IDENTITY_BEGIN\n" + "Always preserve human authority. " * 12_000
        identity += "\nMANDATORY_IDENTITY_END"
        (anima_dir / "IDENTITY.md").write_text(identity, encoding="utf-8")
        agent = _make_agent(anima_dir)
        agent.memory = MemoryManager(anima_dir)
        from core.memory.priming import PrimingResult

        priming = PrimingResult(pending_tasks="REQUIRES_HUMAN_APPROVAL DO_NOT_DUPLICATE_TASK")
        built = build_system_prompt(
            agent.memory,
            priming_section=priming,
            pending_human_notifications="HUMAN_SAYS_STOP",
            execution_mode="a",
            trigger="chat",
            context_window=16_000,
        ).system_prompt
        assert "MANDATORY_IDENTITY_END" in built
        assert "REQUIRES_HUMAN_APPROVAL" in built
        assert "DO_NOT_DUPLICATE_TASK" in built
        assert "HUMAN_SAYS_STOP" in built
        from core.agent.priming import SystemPromptContext

        with pytest.raises(ExecutionError):
            agent._compose_system_prompt(
                SystemPromptContext(priming, "a", "user instruction", "chat", 16000, "HUMAN_SAYS_STOP")
            )
        assert (anima_dir / "IDENTITY.md").read_text(encoding="utf-8") == identity
        agent._executor.execute.assert_not_called()
