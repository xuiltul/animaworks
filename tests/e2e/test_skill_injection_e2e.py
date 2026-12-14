# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
"""E2E tests for the skill catalog (after Group 6) and create_skill tool schema."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from core.prompt.builder import build_system_prompt
from core.schemas import SkillMeta
from core.tooling.policy.schemas import build_unified_tool_list

# ── Helpers ──────────────────────────────────────────────


def _make_mock_memory(anima_dir: Path, tmp_path: Path) -> MagicMock:
    """Create a MagicMock MemoryManager with standard empty returns."""
    memory = MagicMock()
    memory.anima_dir = anima_dir
    memory.common_skills_dir = tmp_path / "common_skills"
    memory.read_company_vision.return_value = ""
    memory.read_identity.return_value = "I am Alice"
    memory.read_injection.return_value = ""
    memory.read_permissions.return_value = ""
    memory.read_specialty_prompt.return_value = ""
    memory.read_current_state.return_value = ""
    memory.read_bootstrap.return_value = ""
    memory.list_knowledge_files.return_value = []
    memory.list_episode_files.return_value = []
    memory.list_procedure_files.return_value = []
    memory.load_recent_heartbeat_summary.return_value = ""
    memory.list_skill_metas.return_value = []
    memory.list_common_skill_metas.return_value = []
    return memory


def _fake_load_prompt(name: str, **kwargs) -> str:
    """Minimal load_prompt mock for builder tests."""
    return ""


# ── Test Cases ───────────────────────────────────────────


class TestSkillCatalogE2E:
    """Skills catalog follows system prompt Group 6 (``<available_skills>``)."""

    def test_create_skill_in_build_unified_tool_list(self, tmp_path: Path) -> None:
        """build_unified_tool_list adds skill creation tools."""
        tools = build_unified_tool_list()
        names = {x["name"] for x in tools}
        assert "create_skill" in names
        assert "skill" not in names
        create = next(x for x in tools if x["name"] == "create_skill")
        assert create["name"] == "create_skill"
        assert len(create.get("description", "")) > 0

    def test_no_full_skill_body_in_system_prompt(self, tmp_path: Path):
        """Skill file body text is not injected into the system prompt (use read_memory_file)."""
        anima_dir = tmp_path / "animas" / "alice"
        anima_dir.mkdir(parents=True)

        skill_path = tmp_path / "skills" / "cron-management" / "SKILL.md"
        skill_path.parent.mkdir(parents=True)
        skill_path.write_text(
            "---\nname: cron-management\ndescription: x\n---\n\n## Body\nSECRET",
            encoding="utf-8",
        )
        skill_meta = SkillMeta(
            name="cron-management",
            description="cron.mdの読み書き・更新スキル",
            path=skill_path,
            is_common=False,
        )

        memory = _make_mock_memory(anima_dir, tmp_path)
        memory.list_skill_metas.return_value = [skill_meta]

        with (
            patch("core.prompt.builder.load_prompt", side_effect=_fake_load_prompt),
            patch("core.prompt.builder._build_org_context", return_value=""),
            patch("core.prompt.builder._discover_other_animas", return_value=[]),
            patch("core.prompt.builder._build_messaging_section", return_value=""),
        ):
            result = build_system_prompt(memory, message="cron設定をして")

        prompt = result.system_prompt
        assert "SECRET" not in prompt

    def test_empty_skills_no_table(self, tmp_path: Path):
        """When there are no skills, no legacy table is injected."""
        anima_dir = tmp_path / "animas" / "alice"
        anima_dir.mkdir(parents=True)

        memory = _make_mock_memory(anima_dir, tmp_path)

        with (
            patch("core.prompt.builder.load_prompt", side_effect=_fake_load_prompt),
            patch("core.prompt.builder._build_org_context", return_value=""),
            patch("core.prompt.builder._discover_other_animas", return_value=[]),
            patch("core.prompt.builder._build_messaging_section", return_value=""),
        ):
            result = build_system_prompt(memory, message="おはよう")

        prompt = result.system_prompt
        assert "| 名前 | 種別 | 概要 |" not in prompt

    def test_build_result_has_no_injected_procedures_field(self, tmp_path: Path):
        """BuildResult no longer tracks prompt-injected procedures."""
        anima_dir = tmp_path / "animas" / "alice"
        anima_dir.mkdir(parents=True)

        skill_meta = SkillMeta(
            name="cron-management",
            description="cron.mdの読み書き・更新スキル。「cron設定」で使用。",
            path=tmp_path / "skills" / "cron-management.md",
            is_common=False,
        )
        memory = _make_mock_memory(anima_dir, tmp_path)
        memory.list_skill_metas.return_value = [skill_meta]

        with (
            patch("core.prompt.builder.load_prompt", side_effect=_fake_load_prompt),
            patch("core.prompt.builder._build_org_context", return_value=""),
            patch("core.prompt.builder._discover_other_animas", return_value=[]),
            patch("core.prompt.builder._build_messaging_section", return_value=""),
        ):
            result = build_system_prompt(memory, message="cron設定をして")

        assert not hasattr(result, "injected_procedures")
