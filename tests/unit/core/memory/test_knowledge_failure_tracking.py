from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for knowledge failure tracking (success_count, failure_count,
version, last_used) — Issue: memory-system-symmetry-and-skill-vector-search.

Tests cover:
- Knowledge metadata creation via consolidation
- report_knowledge_outcome handler
- Knowledge protection in forgetting
- Backward compatibility with legacy knowledge files
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

# ── Fixtures ────────────────────────────────────────────────────


@pytest.fixture
def anima_dir(tmp_path: Path) -> Path:
    """Minimal anima directory with knowledge subdirectory."""
    d = tmp_path / "animas" / "test_anima"
    for sub in ("knowledge", "episodes", "skills", "procedures", "state", "shortterm", "activity_log", "archive"):
        (d / sub).mkdir(parents=True)
    return d


def _write_knowledge(
    anima_dir: Path,
    name: str,
    content: str,
    meta: dict | None = None,
) -> Path:
    """Helper: write a knowledge file with optional YAML frontmatter."""
    import yaml

    path = anima_dir / "knowledge" / name
    if meta:
        fm = yaml.dump(meta, default_flow_style=False, allow_unicode=True)
        path.write_text(f"---\n{fm}---\n\n{content}", encoding="utf-8")
    else:
        path.write_text(content, encoding="utf-8")
    return path


# ── 1. MemoryManager helpers ───────────────────────────────────


class TestMemoryManagerKnowledgeHelpers:
    def test_read_knowledge_metadata_with_tracking_fields(self, anima_dir: Path) -> None:
        from core.memory.manager import MemoryManager

        _write_knowledge(
            anima_dir,
            "topic.md",
            "body",
            {
                "confidence": 0.7,
                "success_count": 3,
                "failure_count": 1,
                "version": 2,
                "last_used": "2026-02-19T10:00:00",
            },
        )

        mm = MemoryManager(anima_dir)
        meta = mm.read_knowledge_metadata(anima_dir / "knowledge" / "topic.md")

        assert meta["success_count"] == 3
        assert meta["failure_count"] == 1
        assert meta["version"] == 2
        assert meta["last_used"] == "2026-02-19T10:00:00"

    def test_read_knowledge_metadata_defaults_for_legacy_files(self, anima_dir: Path) -> None:
        """Legacy files without tracking fields should return empty dict (no crash)."""
        from core.memory.manager import MemoryManager

        _write_knowledge(anima_dir, "legacy.md", "old content")
        mm = MemoryManager(anima_dir)
        meta = mm.read_knowledge_metadata(anima_dir / "knowledge" / "legacy.md")
        assert meta.get("success_count", 0) == 0
        assert meta.get("failure_count", 0) == 0


# ── 2. report_knowledge_outcome handler ────────────────────────


class TestReportKnowledgeOutcome:
    def _make_handler(self, anima_dir: Path):
        """Create a minimal ToolHandler for testing."""
        from core.activity.logger import ActivityLogger
        from core.memory.manager import MemoryManager
        from core.tooling.handler import ToolHandler

        mm = MemoryManager(anima_dir)
        handler = ToolHandler.__new__(ToolHandler)
        handler._anima_dir = anima_dir
        handler._memory = mm
        handler._model_config = MagicMock()
        handler._activity = ActivityLogger(anima_dir)
        return handler

    def test_success_increments_count(self, anima_dir: Path) -> None:
        _write_knowledge(
            anima_dir,
            "topic.md",
            "body",
            {
                "confidence": 0.7,
                "success_count": 0,
                "failure_count": 0,
                "version": 1,
                "last_used": "",
            },
        )
        handler = self._make_handler(anima_dir)
        result = handler._handle_report_knowledge_outcome(
            {
                "path": "knowledge/topic.md",
                "success": True,
            }
        )
        assert "成功" in result

        from core.memory.manager import MemoryManager

        meta = MemoryManager(anima_dir).read_knowledge_metadata(
            anima_dir / "knowledge" / "topic.md",
        )
        assert meta["success_count"] == 1
        assert meta["failure_count"] == 0
        assert meta["confidence"] == 1.0
        assert meta["last_used"] != ""

    def test_failure_increments_and_recalculates(self, anima_dir: Path) -> None:
        _write_knowledge(
            anima_dir,
            "topic.md",
            "body",
            {
                "confidence": 0.7,
                "success_count": 1,
                "failure_count": 0,
                "version": 1,
                "last_used": "",
            },
        )
        handler = self._make_handler(anima_dir)
        result = handler._handle_report_knowledge_outcome(
            {
                "path": "knowledge/topic.md",
                "success": False,
            }
        )
        assert "失敗" in result

        from core.memory.manager import MemoryManager

        meta = MemoryManager(anima_dir).read_knowledge_metadata(
            anima_dir / "knowledge" / "topic.md",
        )
        assert meta["success_count"] == 1
        assert meta["failure_count"] == 1
        assert meta["confidence"] == 0.5

    def test_missing_path_returns_error(self, anima_dir: Path) -> None:
        handler = self._make_handler(anima_dir)
        result = handler._handle_report_knowledge_outcome({"path": "", "success": True})
        assert "Error" in result or "error" in result.lower()

    def test_nonexistent_file_returns_error(self, anima_dir: Path) -> None:
        handler = self._make_handler(anima_dir)
        result = handler._handle_report_knowledge_outcome(
            {
                "path": "knowledge/nonexistent.md",
                "success": True,
            }
        )
        assert "FileNotFound" in result or "not found" in result.lower()


# ── 3. Forgetting protection ──────────────────────────────────


# ── 5. Contradiction failure_count increment ───────────────────
