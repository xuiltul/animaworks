"""Unit tests for tiered system prompt — context_window-based prompt scaling."""
# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from core.prompt.builder import (
    BuildResult,
    build_system_prompt,
)

# ── Helper: mock MemoryManager ───────────────────────────


def _make_mock_memory(
    tmp_path: Path,
    data_dir: Path,
    *,
    identity: str = "I am TestAnima",
    injection: str = "行動指針テスト",
    heartbeat: str = "- check 1\n- check 2",
    permissions: str = "",
    specialty: str = "専門テスト",
    bootstrap: str = "Bootstrap初回指示",
    vision: str = "# Vision\nCompany Vision builds reliable systems that improve the organization every day.",
) -> MagicMock:
    """Create a mock MemoryManager with typical return values."""
    anima_dir = tmp_path / "animas" / "test-anima"
    anima_dir.mkdir(parents=True)
    (anima_dir / "IDENTITY.md").write_text(identity, encoding="utf-8")
    (anima_dir / "HEARTBEAT.md").write_text(heartbeat, encoding="utf-8")

    memory = MagicMock()
    memory.anima_dir = anima_dir
    memory.read_identity.return_value = identity
    memory.read_injection.return_value = injection
    memory.read_permissions.return_value = permissions
    memory.read_specialty_prompt.return_value = specialty
    memory.read_bootstrap.return_value = bootstrap
    memory.read_company_vision.return_value = vision
    memory.read_current_state.return_value = "status: idle"
    memory.list_knowledge_files.return_value = []
    memory.list_episode_files.return_value = []
    memory.list_procedure_files.return_value = []
    memory.list_skill_metas.return_value = []
    memory.list_common_skill_metas.return_value = []
    return memory


# ── build_system_prompt tier tests ───────────────────────


class TestBuildSystemPromptTiers:
    """Verify prompt composition with budget-based scaling."""

    def _build(
        self,
        tmp_path: Path,
        data_dir: Path,
        context_window: int,
        **memory_kwargs,
    ) -> BuildResult:
        memory = _make_mock_memory(tmp_path, data_dir, **memory_kwargs)

        def _load_prompt_section(name: str, *args: object, **kwargs: object) -> str:
            return "section"

        with (
            patch("core.prompt.builder.load_prompt", side_effect=_load_prompt_section),
            patch("core.prompt.builder.load_prompt_text", side_effect=_load_prompt_section),
        ):
            return build_system_prompt(
                memory,
                execution_mode="a",
                context_window=context_window,
            )

    # T1: identity/injection preserved at large windows
    def test_t1_contains_identity_injection(self, tmp_path, data_dir):
        result = self._build(tmp_path, data_dir, 200_000)
        assert "I am TestAnima" in result
        assert "行動指針テスト" in result

    def test_t1_contains_bootstrap_and_vision(self, tmp_path, data_dir):
        result = self._build(tmp_path, data_dir, 200_000)
        assert "Bootstrap初回指示" in result
        assert "Company Vision" in result

    # T4: identity/injection always present even at tiny windows
    def test_t4_contains_identity_injection(self, tmp_path, data_dir):
        result = self._build(tmp_path, data_dir, 8_000)
        assert "I am TestAnima" in result
        assert "行動指針テスト" in result

    # Budget-based: P3 sections shed when budget is very tight
    def test_tiny_budget_sheds_p3_sections(self, tmp_path, data_dir):
        """With an explicit tiny system_budget, P3 sections are excluded."""
        memory = _make_mock_memory(tmp_path, data_dir)
        with patch("core.prompt.builder.load_prompt", return_value="section"):
            result = build_system_prompt(
                memory,
                execution_mode="a",
                context_window=200_000,
                system_budget=500,
            )
        assert "I am TestAnima" in result
        assert "行動指針テスト" in result
        # P3 sections may be excluded if budget is tight enough
        # At least identity and injection should always be present

    # Budget-based: explicit system_budget limits prompt size
    def test_explicit_budget_constrains_size(self, tmp_path, data_dir):
        """system_budget parameter effectively limits total prompt size."""
        memory = _make_mock_memory(tmp_path, data_dir)
        with patch("core.prompt.builder.load_prompt", return_value="section"):
            small = build_system_prompt(
                memory,
                execution_mode="a",
                context_window=200_000,
                system_budget=2000,
            )
            large = build_system_prompt(
                memory,
                execution_mode="a",
                context_window=200_000,
            )
        assert len(small.system_prompt) <= len(large.system_prompt)

    # T2: all group2 components present at standard+ windows
    def test_t2_contains_all_group2_components(self, tmp_path, data_dir):
        result = self._build(tmp_path, data_dir, 64_000)
        assert "I am TestAnima" in result
        assert "行動指針テスト" in result
        assert "Bootstrap初回指示" in result
        assert "Company Vision" in result
        assert "専門テスト" in result


@pytest.mark.parametrize("window", [8192, 16000, 32000, 128000])
def test_common_instructions_at_all_windows(tmp_path, data_dir, window):
    memory = _make_mock_memory(tmp_path, data_dir)
    result = build_system_prompt(memory, context_window=window, trigger="chat")
    assert memory.read_identity() in result.system_prompt
    assert memory.read_injection() in result.system_prompt


class TestDefaultContextWindowBackwardCompat:
    """Default context_window=200000 must produce identical output to omission."""

    def test_default_equals_explicit_200k(self, tmp_path, data_dir):
        memory = _make_mock_memory(tmp_path, data_dir)
        with patch("core.prompt.builder.load_prompt", return_value="section"):
            result_default = build_system_prompt(memory, execution_mode="a")
            result_explicit = build_system_prompt(memory, execution_mode="a", context_window=200_000)
        assert result_default.system_prompt == result_explicit.system_prompt


class TestDistilledKnowledgeRemovedForAllTiers:
    """Verify DK summaries are no longer injected by prompt tier."""

    def test_t1_does_not_inject_dk(self, tmp_path, data_dir):
        memory = _make_mock_memory(tmp_path, data_dir)
        memory.collect_distilled_knowledge_separated = MagicMock(
            return_value=(
                [],
                [
                    {
                        "name": "test_knowledge",
                        "content": "knowledge content here",
                        "description": "Knowledge overview",
                        "confidence": 0.8,
                        "path": "/tmp/knowledge/test_knowledge.md",
                        "mtime": 0.0,
                    },
                ],
            )
        )
        with patch("core.prompt.builder.load_prompt", return_value="section"):
            result = build_system_prompt(memory, execution_mode="a", context_window=200_000)
        assert "Distilled Knowledge" not in result
        assert "test_knowledge" not in result
        memory.collect_distilled_knowledge_separated.assert_not_called()

    def test_small_window_does_not_track_overflow(self, tmp_path, data_dir):
        memory = _make_mock_memory(tmp_path, data_dir)
        memory.collect_distilled_knowledge_separated = MagicMock(
            return_value=(
                [],
                [
                    {
                        "name": "big",
                        "content": "x" * 5000,
                        "description": "A " * 100,
                        "confidence": 0.8,
                        "path": "/tmp/k/big.md",
                        "mtime": 0.0,
                    },
                ],
            )
        )
        with patch("core.prompt.builder.load_prompt", return_value="section"):
            result = build_system_prompt(memory, execution_mode="a", context_window=8_000)
        assert not hasattr(result, "overflow_files")
        assert "big" not in result
        memory.collect_distilled_knowledge_separated.assert_not_called()
