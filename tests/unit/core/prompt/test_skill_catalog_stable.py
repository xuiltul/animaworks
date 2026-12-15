"""The skill catalog: stable trusted list, mode A routing, and its place after group 6."""

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from core.prompt.builder import build_system_prompt

_CATALOG_RE = re.compile(r'<section name="skill_catalog">\n(.*?)\n</section>', re.DOTALL)


def _write_skill(root: Path, name: str, description: str, extra: str = "") -> None:
    path = root / name / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {name}\ndescription: {description}\n{extra}---\n\nBody\n", encoding="utf-8")


@pytest.fixture
def anima(data_dir: Path) -> Path:
    anima_dir = data_dir / "animas" / "alice"
    anima_dir.mkdir(parents=True)
    (anima_dir / "status.json").write_text(json.dumps({"company": "acme"}), encoding="utf-8")
    skills = anima_dir / "skills"
    _write_skill(skills, "release-audit", "Verify the quasar release manifest", "trigger_phrases: [quasar release]\n")
    _write_skill(skills, "invoice-check", "Check the nebula invoice totals", "trigger_phrases: [nebula invoice]\n")
    _write_skill(skills, "community-helper", "Community helper", "trust_level: community\n")
    _write_skill(
        skills,
        "probation-copy",
        "Probation copy of a procedure",
        "trust_level: community\npromotion_status: probation\n",
    )
    _write_skill(
        skills,
        "auto-copy",
        "Autolearn copy",
        "promotion_status: trusted\nsource:\n  type: anima\n  origin: auto_created\n",
    )
    _write_skill(data_dir / "companies" / "acme" / "skills", "acme-policy", "Acme company policy")
    _write_skill(data_dir / "common_skills", "shared-guide", "Shared framework guide")
    procedures = anima_dir / "procedures"
    procedures.mkdir()
    (procedures / "deploy-steps.md").write_text(
        "---\ndescription: Deploy steps procedure\n---\n\n1. Deploy\n", encoding="utf-8"
    )
    return anima_dir


def _memory(anima_dir: Path) -> MagicMock:
    memory = MagicMock()
    memory.anima_dir = anima_dir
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
    memory.read_resolutions.return_value = []
    return memory


@pytest.mark.parametrize("mode", ["a", "s", "c"])
@pytest.mark.parametrize("trigger", ["message:human", "task:release", "inbox", "cron:daily", "heartbeat"])
def test_skills_are_discovered_on_demand(anima: Path, mode: str, trigger: str) -> None:
    result = build_system_prompt(
        _memory(anima), message="verify quasar release manifest", execution_mode=mode, trigger=trigger
    ).system_prompt
    assert "skills/" in result
    assert "rg" in result and "read_memory_file" in result
    assert "read_memory_file" in result
    assert "skill_catalog" not in result
    for name in ("release-audit", "probation-copy", "auto-copy", "acme-policy", "shared-guide"):
        assert name not in result
