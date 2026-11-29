from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for promotion config wiring and deprecated flag handling."""

import json
import logging
from pathlib import Path

from core.config.schemas import AnimaWorksConfig, SkillPromotionConfig
from core.skills.promotion import ProcedureToSkillConverter, PromotionPolicy
from core.time_utils import now_iso


def _write_procedure(anima_dir: Path, name: str, *, success_count: int) -> Path:
    procedures = anima_dir / "procedures"
    procedures.mkdir(parents=True, exist_ok=True)
    path = procedures / f"{name}.md"
    path.write_text(
        "---\n"
        f"name: {name}\n"
        f"description: Procedure for {name}\n"
        f"success_count: {success_count}\n"
        "failure_count: 0\n"
        "confidence: 0.95\n"
        f"last_used: {now_iso()}\n"
        "domains: [operations]\n"
        "trigger_phrases: [run deploy]\n"
        "---\n\n"
        f"# {name}\n\nStep 1: Do the safe thing.\n",
        encoding="utf-8",
    )
    return path


def _config_with_threshold(threshold: int) -> AnimaWorksConfig:
    config = AnimaWorksConfig()
    config.skills.promotion = SkillPromotionConfig(success_count_threshold=threshold)
    return config


def test_from_config_maps_threshold_fields() -> None:
    pcfg = SkillPromotionConfig(
        success_count_threshold=7,
        confidence_threshold=0.6,
        failure_count_max=2,
        last_used_within_days=30,
    )
    policy = PromotionPolicy.from_config(pcfg)
    assert policy.success_count_threshold == 7
    assert policy.confidence_threshold == 0.6
    assert policy.failure_count_max == 2
    assert policy.last_used_within_days == 30


def test_config_threshold_reflected_in_converter(tmp_path: Path) -> None:
    """A procedure with success_count=4 is eligible at threshold 3 but not 5."""
    anima_dir = tmp_path / "alice"
    _write_procedure(anima_dir, "deploy-flow", success_count=4)

    lenient = ProcedureToSkillConverter(
        anima_dir, policy=PromotionPolicy.from_config(_config_with_threshold(3).skills.promotion)
    )
    assert any(c.name == "deploy-flow" for c in lenient.find_candidates(eligible_only=True))

    strict = ProcedureToSkillConverter(
        anima_dir, policy=PromotionPolicy.from_config(_config_with_threshold(5).skills.promotion)
    )
    assert not any(c.name == "deploy-flow" for c in strict.find_candidates(eligible_only=True))


def test_removed_deprecated_flags_are_ignored(tmp_path: Path, caplog) -> None:
    """Legacy config files with removed no-op flags still load (keys dropped)."""
    import core.config.io as io

    config_path = tmp_path / "config.json"
    data = AnimaWorksConfig().model_dump(mode="json")
    data["skills"]["promotion"]["auto_activate"] = True
    data["skills"]["promotion"]["require_approval_on_warn"] = False
    config_path.write_text(json.dumps(data), encoding="utf-8")

    io.invalidate_cache()
    with caplog.at_level(logging.WARNING, logger="animaworks.config"):
        config = io.load_config(config_path)
    # Removed keys are no longer modeled; loading still succeeds and no warning.
    assert not hasattr(config.skills.promotion, "auto_activate")
    assert not hasattr(config.skills.promotion, "require_approval_on_warn")
    io.invalidate_cache()
