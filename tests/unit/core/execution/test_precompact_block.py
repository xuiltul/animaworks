"""The SDK owns automatic compaction."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest


# ── Mock claude_agent_sdk before importing ───
def _sync_hook_json_output(**kwargs: Any) -> dict[str, Any]:
    """Mimic SyncHookJSONOutput as a plain dict."""
    return dict(kwargs)


try:
    import claude_agent_sdk.types  # noqa: F401
except ModuleNotFoundError:
    _mock_sdk = MagicMock()
    _mock_types = MagicMock()

    _mock_types.SyncHookJSONOutput = _sync_hook_json_output
    _mock_types.PreToolUseHookSpecificOutput = dict
    _mock_types.HookInput = dict
    _mock_types.HookContext = dict

    sys.modules["claude_agent_sdk"] = _mock_sdk
    sys.modules["claude_agent_sdk.types"] = _mock_types

from core.execution.engines.claude._sdk_hooks import _build_pre_tool_hook

# ── Fixtures ─────────────────────────────────────────────────


@pytest.fixture
def anima_dir(tmp_path: Path) -> Path:
    """Create a minimal anima directory for hook construction."""
    d = tmp_path / "animas" / "test-precompact"
    for sub in ("state", "episodes", "knowledge", "procedures", "skills", "shortterm", "activity_log"):
        (d / sub).mkdir(parents=True)
    (d / "IDENTITY.md").write_text("# Test", encoding="utf-8")
    (d / "AGENTS.md").write_text("", encoding="utf-8")
    (d / "permissions.md").write_text("", encoding="utf-8")
    return d


def _make_session_stats(**overrides: Any) -> dict[str, Any]:
    """Create default session_stats dict with optional overrides."""
    defaults: dict[str, Any] = {
        "tool_call_count": 0,
        "total_result_bytes": 0,
        "system_prompt_tokens": 1000,
        "user_prompt_tokens": 500,
        "force_chain": False,
        "start_time": time.monotonic(),
        "hb_soft_warned": False,
        "hb_soft_timeout": 300,
    }
    defaults.update(overrides)
    return defaults


# ── Task context compaction hook ────────────────────────────


class TestTaskContextCompactionHook:
    @pytest.mark.asyncio
    async def test_task_threshold_does_not_interrupt_sdk(self, anima_dir: Path):
        stats = _make_session_stats(
            trigger="task:task-123",
            task_compaction_tokens=50_000,
            task_compaction_count=1,
            task_compaction_max=6,
            last_context_tokens=50_000,
            task_compact_requested=False,
        )
        hook = _build_pre_tool_hook(anima_dir, session_stats=stats)

        result = await hook({"tool_name": "Read", "tool_input": {}}, "tool-1", {})

        assert result.get("continue_") is not False
        assert stats["task_compact_requested"] is False
