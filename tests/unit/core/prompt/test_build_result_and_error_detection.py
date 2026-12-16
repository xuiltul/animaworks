from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.

"""Tests for error detection and double counting."""

from pathlib import Path

from core.memory.conversation.memory import (
    _ERROR_PATTERN,
    _RESOLVED_PATTERN,
    ConversationTurn,
)

# ── Error detection pattern tests ─────────────────────────


class TestErrorDetectionPatterns:
    """Test M5: Improved error detection heuristic."""

    def test_error_word_boundary_match(self) -> None:
        """'error' as a standalone word should match."""
        assert _ERROR_PATTERN.search("An error occurred")
        assert _ERROR_PATTERN.search("Error: something failed")

    def test_failed_word_boundary_match(self) -> None:
        """'failed' as a standalone word should match."""
        assert _ERROR_PATTERN.search("The operation failed")
        assert _ERROR_PATTERN.search("Build failed with exit code 1")

    def test_japanese_error_pattern(self) -> None:
        """Japanese error patterns with particles should match."""
        assert _ERROR_PATTERN.search("エラーが発生しました")
        assert _ERROR_PATTERN.search("エラーは解消されました")
        assert _ERROR_PATTERN.search("エラーを確認しました")
        assert _ERROR_PATTERN.search("エラーの原因を調査")
        assert _ERROR_PATTERN.search("処理に失敗しました")  # 失敗しま
        assert _ERROR_PATTERN.search("失敗して中断")  # 失敗して
        assert _ERROR_PATTERN.search("失敗した結果")  # 失敗した

    def test_error_substring_no_match(self) -> None:
        """'error' as a substring should NOT match (word boundary)."""
        assert not _ERROR_PATTERN.search("terrorize")
        assert not _ERROR_PATTERN.search("unerror is not a word but mirrors are")

    def test_japanese_error_without_particle_no_match(self) -> None:
        """'エラー' without a matching particle should NOT match."""
        # Standalone 'エラー' at end of string without particle
        assert not _ERROR_PATTERN.search("エラー")
        # エラー followed by non-matching character
        assert not _ERROR_PATTERN.search("エラーメッセージ")

    def test_resolved_pattern_matches(self) -> None:
        """Resolution keywords should be detected."""
        assert _RESOLVED_PATTERN.search("I've fixed the issue")
        assert _RESOLVED_PATTERN.search("The problem is resolved")
        assert _RESOLVED_PATTERN.search("問題は解決しました")
        assert _RESOLVED_PATTERN.search("修正済みです")
        assert _RESOLVED_PATTERN.search("デプロイに成功しました")

    def test_error_with_resolution_override(self) -> None:
        """Error detection + resolution detection should cancel out."""
        text = "There was an error in the config, but I've fixed it."
        has_error = bool(_ERROR_PATTERN.search(text))
        has_resolution = bool(_RESOLVED_PATTERN.search(text))
        assert has_error
        assert has_resolution
        # In the actual code, resolution overrides error

    def test_only_last_assistant_turn_matters(self) -> None:
        """Verify that error detection logic uses only the last assistant turn."""
        # First turn has error, but last turn is success.
        turns = [
            ConversationTurn(role="assistant", content="I got an error trying to connect."),
            ConversationTurn(role="human", content="Try again"),
            ConversationTurn(role="assistant", content="Successfully deployed. Everything works."),
        ]

        # Filter to last assistant turn only.
        assistant_turns = [t for t in turns if t.role == "assistant"]
        last_turn = assistant_turns[-1]
        has_error = bool(_ERROR_PATTERN.search(last_turn.content))
        if has_error and _RESOLVED_PATTERN.search(last_turn.content):
            has_error = False

        assert not has_error


# ── Double-count prevention tests ─────────────────────────


class TestDoubleCountPrevention:
    """Test M4: report_procedure_outcome sets session flag that prevents auto-tracking."""

    def test_handler_writes_session_id(self) -> None:
        """report_procedure_outcome should write _reported_session_id to metadata."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            anima_dir = Path(tmpdir) / "animas" / "test-anima"
            for sub in ("episodes", "knowledge", "procedures", "skills", "state"):
                (anima_dir / sub).mkdir(parents=True)

            # Set up environment for MemoryManager
            import os

            os.environ["ANIMAWORKS_DATA_DIR"] = str(anima_dir.parent.parent)
            data_dir = anima_dir.parent.parent
            (data_dir / "company").mkdir(parents=True, exist_ok=True)
            (data_dir / "common_skills").mkdir(parents=True, exist_ok=True)
            (data_dir / "common_knowledge").mkdir(parents=True, exist_ok=True)
            (data_dir / "shared" / "users").mkdir(parents=True, exist_ok=True)

            from core.memory.manager import MemoryManager
            from core.tooling.handler import ToolHandler

            memory = MemoryManager(anima_dir)
            memory.write_procedure_with_meta(
                Path("deploy.md"),
                "# Deploy Steps",
                {"description": "deploy", "success_count": 0, "failure_count": 0, "confidence": 0.5},
            )

            handler = ToolHandler(anima_dir, memory)
            handler.handle(
                "report_procedure_outcome",
                {
                    "path": "procedures/deploy.md",
                    "success": True,
                },
            )

            meta = memory.read_procedure_metadata(
                anima_dir / "procedures" / "deploy.md",
            )
            assert "_reported_session_id" in meta
            assert meta["_reported_session_id"] == handler.session_id

    def test_session_id_is_unique_per_handler(self) -> None:
        """Each ToolHandler instance should get a unique session_id."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            anima_dir = Path(tmpdir) / "animas" / "test-anima"
            for sub in ("episodes", "knowledge", "procedures", "skills", "state"):
                (anima_dir / sub).mkdir(parents=True)

            import os

            os.environ["ANIMAWORKS_DATA_DIR"] = str(anima_dir.parent.parent)
            data_dir = anima_dir.parent.parent
            (data_dir / "company").mkdir(parents=True, exist_ok=True)
            (data_dir / "common_skills").mkdir(parents=True, exist_ok=True)
            (data_dir / "common_knowledge").mkdir(parents=True, exist_ok=True)
            (data_dir / "shared" / "users").mkdir(parents=True, exist_ok=True)

            from core.memory.manager import MemoryManager
            from core.tooling.handler import ToolHandler

            memory = MemoryManager(anima_dir)
            h1 = ToolHandler(anima_dir, memory)
            h2 = ToolHandler(anima_dir, memory)
            assert h1.session_id != h2.session_id

    def test_reset_session_id_generates_new(self) -> None:
        """reset_session_id should produce a new value."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            anima_dir = Path(tmpdir) / "animas" / "test-anima"
            for sub in ("episodes", "knowledge", "procedures", "skills", "state"):
                (anima_dir / sub).mkdir(parents=True)

            import os

            os.environ["ANIMAWORKS_DATA_DIR"] = str(anima_dir.parent.parent)
            data_dir = anima_dir.parent.parent
            (data_dir / "company").mkdir(parents=True, exist_ok=True)
            (data_dir / "common_skills").mkdir(parents=True, exist_ok=True)
            (data_dir / "common_knowledge").mkdir(parents=True, exist_ok=True)
            (data_dir / "shared" / "users").mkdir(parents=True, exist_ok=True)

            from core.memory.manager import MemoryManager
            from core.tooling.handler import ToolHandler

            memory = MemoryManager(anima_dir)
            handler = ToolHandler(anima_dir, memory)
            old_id = handler.session_id
            handler.reset_session_id()
            assert handler.session_id != old_id
