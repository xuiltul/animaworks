from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for skill metadata."""

from pathlib import Path

from core.skills.curator import SkillCurator
from core.skills.loader import load_skill_metadata
from core.skills.models import SkillMetadata


def _skill(path: Path, text: str) -> SkillMetadata:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return load_skill_metadata(path)


def test_loads_routing_metadata_from_frontmatter(tmp_path: Path) -> None:
    meta = _skill(
        tmp_path / "skills" / "gmail-tool" / "SKILL.md",
        "---\n"
        "name: gmail-tool\n"
        "description: Gmail操作\n"
        "tags: gmail\n"
        "use_when: メール下書き\n"
        "trigger_phrases:\n"
        "  - Gmail下書き\n"
        "routing:\n"
        "  domains: [email]\n"
        "  negative_phrases: 画像生成\n"
        "  risk:\n"
        "    external_send: true\n"
        "---\n"
        "# Gmail\n",
    )

    assert meta.tags == ["gmail"]
    assert meta.use_when == ["メール下書き"]
    assert meta.trigger_phrases == ["Gmail下書き"]
    assert meta.routing.domains == ["email"]
    assert meta.routing.negative_phrases == ["画像生成"]
    assert meta.routing.risk.external_send is True


def test_metadata_gaps_report_missing_routing_hints(tmp_path: Path) -> None:
    gaps = SkillCurator(tmp_path).metadata_gaps([SkillMetadata(name="bare-skill")])

    assert gaps == {"bare-skill": ["trigger_phrases", "use_when", "domains/tags"]}
