from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Configs written before the nightly memory rewriters were removed still load."""

import json
from pathlib import Path

import pytest

from core.config.helper_models import HELPER_MODEL_ROLES, resolve_helper_model, validate_helper_model_credentials
from core.config.schemas import AnimaWorksConfig

_RETIRED_CONSOLIDATION_KEYS = {
    "knowledge_self_correction_enabled": False,
    "knowledge_self_correction_max_reconsolidation_files": 5,
    "knowledge_self_correction_timeout_seconds": 300,
    "skill_autolearn_enabled": False,
    "weekly_distillation_enabled": False,
}
_RETIRED_HELPER_ROLES = ("distillation", "reconsolidation")


def _legacy_config() -> dict:
    data = AnimaWorksConfig().model_dump(mode="json")
    data["consolidation"].update(_RETIRED_CONSOLIDATION_KEYS)
    data["helper_models"]["distillation"] = {"model": "openai/distill", "credential": "openai"}
    data["helper_models"]["reconsolidation"] = {"model": "openai/recon", "credential": "openai"}
    return data


def test_config_with_retired_rewriter_keys_loads(tmp_path: Path) -> None:
    import core.config.io as io

    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(_legacy_config()), encoding="utf-8")

    io.invalidate_cache()
    try:
        config = io.load_config(config_path)
    finally:
        io.invalidate_cache()

    for key in _RETIRED_CONSOLIDATION_KEYS:
        assert not hasattr(config.consolidation, key)
    for role in _RETIRED_HELPER_ROLES:
        assert not hasattr(config.helper_models, role)
        assert role not in HELPER_MODEL_ROLES
    assert not hasattr(config.consolidation, "daily_enabled")


def test_retired_helper_roles_do_not_break_resolution(tmp_path: Path) -> None:
    config = AnimaWorksConfig.model_validate(_legacy_config())
    anima_dir = tmp_path / "animas" / "mei"
    anima_dir.mkdir(parents=True)
    (anima_dir / "status.json").write_text(
        json.dumps(
            {
                "model": "claude-opus-5-5",
                "credential": "anthropic",
                "helper_models": {"reconsolidation": {"model": "openai/old-status-recon"}},
            }
        ),
        encoding="utf-8",
    )

    for role in HELPER_MODEL_ROLES:
        resolve_helper_model(role, anima_dir, config=config)
    validate_helper_model_credentials(anima_dir.parent, config=config)

    for role in _RETIRED_HELPER_ROLES:
        with pytest.raises(ValueError, match="Unknown helper-model role"):
            resolve_helper_model(role, anima_dir, config=config)
