# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for common_knowledge infrastructure.

Tests the cross-cutting changes that enable shared common_knowledge:
- MemoryIndexer with collection_prefix
- MemoryRetriever with include_shared
- ToolHandler read_memory_file with common_knowledge/ prefix
- _ensure_runtime_only_dirs creates common_knowledge directory
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ── MemoryIndexer collection_prefix ──────────────────────────


# ── MemoryRetriever include_shared ───────────────────────────


# ── _ensure_runtime_only_dirs ────────────────────────────────


class TestEnsureRuntimeOnlyDirs:
    """Test that _ensure_runtime_only_dirs creates common_knowledge."""

    def test_creates_common_knowledge_dir(self, tmp_path: Path):
        from core.infra.runtime_init import _ensure_runtime_only_dirs

        data_dir = tmp_path / "data"
        data_dir.mkdir()

        _ensure_runtime_only_dirs(data_dir)

        assert (data_dir / "common_knowledge").is_dir()

    def test_idempotent(self, tmp_path: Path):
        from core.infra.runtime_init import _ensure_runtime_only_dirs

        data_dir = tmp_path / "data"
        data_dir.mkdir()

        _ensure_runtime_only_dirs(data_dir)
        _ensure_runtime_only_dirs(data_dir)

        assert (data_dir / "common_knowledge").is_dir()

    def test_creates_all_expected_dirs(self, tmp_path: Path):
        from core.infra.runtime_init import _ensure_runtime_only_dirs

        data_dir = tmp_path / "data"
        data_dir.mkdir()

        _ensure_runtime_only_dirs(data_dir)

        assert (data_dir / "animas").is_dir()
        assert (data_dir / "shared" / "inbox").is_dir()
        assert (data_dir / "shared" / "users").is_dir()
        assert (data_dir / "tmp" / "attachments").is_dir()
        assert (data_dir / "common_skills").is_dir()
        assert (data_dir / "common_knowledge").is_dir()


# ── ToolHandler read_memory_file with common_knowledge/ ──────


class TestToolHandlerCommonKnowledgeRead:
    """Test ToolHandler._handle_read_memory_file with common_knowledge/ prefix."""

    @pytest.fixture
    def anima_dir(self, tmp_path: Path) -> Path:
        d = tmp_path / "animas" / "test-anima"
        d.mkdir(parents=True)
        return d

    @pytest.fixture
    def handler(self, anima_dir: Path):
        from core.tooling.handler import ToolHandler

        memory = MagicMock()
        memory.read_permissions.return_value = ""
        return ToolHandler(
            anima_dir=anima_dir,
            memory=memory,
            messenger=None,
            tool_registry=[],
        )

    def test_common_knowledge_prefix_resolves_to_shared_dir(
        self,
        handler,
        tmp_path: Path,
    ):
        ck_dir = tmp_path / "shared_ck"
        ck_dir.mkdir()
        (ck_dir / "info.md").write_text("shared info content", encoding="utf-8")

        with patch(
            "core.paths.get_common_knowledge_dir",
            return_value=ck_dir,
        ):
            result = handler.handle(
                "read_memory_file",
                {"path": "common_knowledge/info.md"},
            )
        assert result == "shared info content"

    def test_common_knowledge_prefix_nested_path(
        self,
        handler,
        tmp_path: Path,
    ):
        ck_dir = tmp_path / "shared_ck"
        sub = ck_dir / "subdir"
        sub.mkdir(parents=True)
        (sub / "deep.md").write_text("deep content", encoding="utf-8")

        with patch(
            "core.paths.get_common_knowledge_dir",
            return_value=ck_dir,
        ):
            result = handler.handle(
                "read_memory_file",
                {"path": "common_knowledge/subdir/deep.md"},
            )
        assert result == "deep content"

    def test_non_common_knowledge_prefix_uses_anima_dir(
        self,
        handler,
        anima_dir: Path,
    ):
        (anima_dir / "knowledge").mkdir(exist_ok=True)
        (anima_dir / "knowledge" / "local.md").write_text(
            "local content",
            encoding="utf-8",
        )
        result = handler.handle(
            "read_memory_file",
            {"path": "knowledge/local.md"},
        )
        assert result == "local content"


# ── ToolHandler write_memory_file with common_knowledge/ ──────


class TestToolHandlerCommonKnowledgeWrite:
    """Test ToolHandler._handle_write_memory_file with common_knowledge/ prefix."""

    @pytest.fixture
    def anima_dir(self, tmp_path: Path) -> Path:
        d = tmp_path / "animas" / "test-anima"
        d.mkdir(parents=True)
        return d

    @pytest.fixture
    def handler(self, anima_dir: Path):
        from core.tooling.handler import ToolHandler

        memory = MagicMock()
        memory.read_permissions.return_value = ""
        return ToolHandler(
            anima_dir=anima_dir,
            memory=memory,
            messenger=None,
            tool_registry=[],
        )

    def test_write_common_knowledge_resolves_to_shared_dir(
        self,
        handler,
        tmp_path: Path,
    ):
        ck_dir = tmp_path / "shared_ck"
        ck_dir.mkdir()

        with patch(
            "core.paths.get_common_knowledge_dir",
            return_value=ck_dir,
        ):
            handler.handle(
                "write_memory_file",
                {"path": "common_knowledge/new-guide.md", "content": "shared content"},
            )
        assert (ck_dir / "new-guide.md").read_text(encoding="utf-8") == "shared content"

    def test_write_common_knowledge_nested_creates_parents(
        self,
        handler,
        tmp_path: Path,
    ):
        ck_dir = tmp_path / "shared_ck"
        ck_dir.mkdir()

        with patch(
            "core.paths.get_common_knowledge_dir",
            return_value=ck_dir,
        ):
            handler.handle(
                "write_memory_file",
                {"path": "common_knowledge/ops/new.md", "content": "nested"},
            )
        assert (ck_dir / "ops" / "new.md").read_text(encoding="utf-8") == "nested"

    def test_write_common_knowledge_append_mode(
        self,
        handler,
        tmp_path: Path,
    ):
        ck_dir = tmp_path / "shared_ck"
        ck_dir.mkdir()
        (ck_dir / "existing.md").write_text("line1\n", encoding="utf-8")

        with patch(
            "core.paths.get_common_knowledge_dir",
            return_value=ck_dir,
        ):
            handler.handle(
                "write_memory_file",
                {"path": "common_knowledge/existing.md", "content": "line2\n", "mode": "append"},
            )
        assert (ck_dir / "existing.md").read_text(encoding="utf-8") == "line1\nline2\n"

    def test_write_non_common_knowledge_stays_in_anima_dir(
        self,
        handler,
        anima_dir: Path,
    ):
        handler.handle(
            "write_memory_file",
            {"path": "knowledge/local.md", "content": "local"},
        )
        written = (anima_dir / "knowledge" / "local.md").read_text(encoding="utf-8")
        assert "local" in written
        assert written.startswith("---")  # auto-frontmatter


# ── MemoryManager._vector_search_primary ──────────────────────
