"""PostToolUse hook behavior without retrieval."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def anima_dir(tmp_path: Path) -> Path:
    """Create a minimal anima directory structure."""
    (tmp_path / "knowledge").mkdir()
    (tmp_path / "run").mkdir()
    return tmp_path


class TestPostToolUseActionAttachment:
    """Ordinary tools do not inject context. Writes still update metadata."""

    @pytest.mark.asyncio
    async def test_non_action_tool_returns_empty(self, anima_dir):
        from core.execution.engines.claude._sdk_hooks import _build_post_tool_hook

        hook = _build_post_tool_hook(anima_dir)
        result = await hook(
            {"hook_event_name": "PostToolUse", "tool_name": "Read", "tool_input": {"file_path": "/tmp/x"}},
            "t1",
            {"signal": None},
        )
        assert result == {}

    @pytest.mark.asyncio
    async def test_write_edit_still_runs(self, anima_dir):
        """The original Write/Edit frontmatter path still fires for knowledge files."""
        from core.execution.engines.claude._sdk_hooks import _build_post_tool_hook

        (anima_dir / "knowledge" / "topic.md").write_text("# H1", encoding="utf-8")
        hook = _build_post_tool_hook(anima_dir)
        result = await hook(
            {
                "hook_event_name": "PostToolUse",
                "tool_name": "Write",
                "tool_input": {"file_path": str(anima_dir / "knowledge" / "topic.md"), "content": "new"},
            },
            "t1",
            {"signal": None},
        )
        # Frontmatter update is fire-and-forget (async_ = True).
        assert result == {"async_": True}
