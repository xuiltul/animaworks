"""The skill catalog: stable trusted list, mode A routing, and its place after group 6."""

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from core.prompt.builder import _skill_visible_in_prompt_context, build_system_prompt
from core.skills.models import SkillMetadata, SkillSource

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


_ROUTER_ON = SimpleNamespace(
    enabled=True,
    top_k=5,
    min_score=1.15,
    include_body=False,
    dense_enabled=False,
    dense_weight=8.0,
    max_items=3,
)


def _build(anima_dir: Path, message: str, *, mode: str = "s", trigger: str = "message:human", **kwargs) -> str:
    with (
        patch("core.prompt.builder._load_skill_catalog_router_settings", return_value=_ROUTER_ON),
        patch("core.prompt.builder.load_prompt", return_value=""),
        patch("core.prompt.builder._build_org_context", return_value=""),
        patch("core.prompt.builder._discover_other_animas", return_value=[]),
        patch("core.prompt.builder._build_messaging_section", return_value=""),
    ):
        return build_system_prompt(
            _memory(anima_dir), message=message, execution_mode=mode, trigger=trigger, **kwargs
        ).system_prompt


def _catalog(prompt: str) -> str:
    match = _CATALOG_RE.search(prompt)
    assert match is not None, "skill_catalog section missing"
    return match.group(1)


def test_stable_catalog_is_identical_across_messages(anima: Path) -> None:
    first = _build(anima, "quasar release を確認して")
    second = _build(anima, "nebula invoice を見て")

    assert _catalog(first) == _catalog(second)
    assert "match=" not in first
    catalog = _catalog(first)
    assert "skills/release-audit/SKILL.md" in catalog
    assert "skills/invoice-check/SKILL.md" in catalog
    assert "companies/acme/skills/acme-policy/SKILL.md" in catalog
    # Common skills and procedures are found with search_memory; community skills are not trusted.
    assert "common_skills/shared-guide" not in catalog
    assert "procedures/deploy-steps.md" not in catalog
    assert "community-helper" not in catalog


def test_stable_catalog_never_scores_the_message(anima: Path) -> None:
    with (
        patch("core.skills.dense.skill_dense_scores", side_effect=AssertionError("dense scoring ran")),
        patch("core.skills.router.SkillRouter.route", side_effect=AssertionError("router ran")),
    ):
        prompt = _build(anima, "quasar release を確認して", mode="c")

    assert "skills/release-audit/SKILL.md" in _catalog(prompt)


def test_catalog_follows_group6_and_precedes_current_state(anima: Path) -> None:
    first = _build(anima, "quasar release を確認して", shortterm_text="SHORTTERM_ONE")
    second = _build(anima, "nebula invoice を見て", shortterm_text="SHORTTERM_TWO")

    catalog_at = first.index('<section name="skill_catalog">')
    assert first.index("<group_6") < catalog_at < first.index("<group_3")
    assert first.index("</group_6>") > catalog_at
    # Everything up to the end of the catalog is byte-identical across turns.
    end = first.index("</group_6>")
    assert first[:end] == second[:end]
    assert "SHORTTERM_ONE" in first[end:]


def test_probation_and_auto_created_skills_are_absent(anima: Path) -> None:
    for mode, message in (("s", "probation copy"), ("a", "Probation copy of a procedure, autolearn copy")):
        prompt = _build(anima, message, mode=mode)
        assert "probation-copy" not in prompt
        assert "auto-copy" not in prompt


def test_mode_a_routes_the_catalog_per_message_without_match_labels(anima: Path) -> None:
    release = _catalog(_build(anima, "Please verify the quasar release manifest.", mode="a"))
    invoice = _catalog(_build(anima, "Please check the nebula invoice totals.", mode="a"))

    assert "skills/release-audit/SKILL.md" in release
    assert "skills/invoice-check/SKILL.md" not in release
    assert "skills/invoice-check/SKILL.md" in invoice
    assert "skills/release-audit/SKILL.md" not in invoice
    assert "match=" not in release + invoice


def test_mode_a_without_a_match_falls_back_to_the_stable_list(anima: Path) -> None:
    stable = _catalog(_build(anima, "おはよう"))
    assert _catalog(_build(anima, "おはよう", mode="a")) == stable


def test_mode_a_router_prefers_the_live_procedure_over_a_stale_probation_copy(anima: Path) -> None:
    _write_skill(
        anima / "skills",
        "deploy-steps",
        "Deploy steps procedure",
        "trust_level: community\npromotion_status: probation\nsource:\n  origin: auto_created\n",
    )

    catalog = _catalog(_build(anima, "Deploy steps procedure", mode="a"))

    assert "procedures/deploy-steps.md" in catalog
    assert "skills/deploy-steps/SKILL.md" not in catalog


def test_heartbeat_and_empty_catalogs_render_no_section(anima: Path, data_dir: Path) -> None:
    assert '<section name="skill_catalog">' not in _build(anima, "", trigger="heartbeat")

    empty = data_dir / "animas" / "bob"
    empty.mkdir()
    assert '<section name="skill_catalog">' not in _build(empty, "anything")


@pytest.mark.parametrize(
    ("meta", "visible"),
    [
        (SkillMetadata(name="plain"), True),
        (SkillMetadata(name="probation", promotion_status="probation"), False),
        (SkillMetadata(name="auto", source=SkillSource(origin="auto_created")), False),
        (SimpleNamespace(name="legacy", source={"origin": "auto_created"}), False),
    ],
)
def test_prompt_visibility_hides_unreviewed_copies(meta, visible: bool) -> None:
    assert _skill_visible_in_prompt_context(meta, is_background_auto=False) is visible
