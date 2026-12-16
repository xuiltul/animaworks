from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.config.helper_models import (
    HELPER_MODEL_ROLES,
    resolve_helper_model,
    validate_helper_model_credentials,
)
from core.config.schemas import DEFAULT_CONSOLIDATION_MODEL, AnimaWorksConfig


def _write_status(anima_dir: Path, payload: dict) -> None:
    anima_dir.mkdir(parents=True, exist_ok=True)
    (anima_dir / "status.json").write_text(json.dumps(payload), encoding="utf-8")


def test_status_role_override_has_highest_priority_and_resolves_policy(tmp_path: Path) -> None:
    anima_dir = tmp_path / "mei"
    _write_status(
        anima_dir,
        {
            "extraction_model": "status/legacy",
            "helper_models": {
                "episode_summary": {
                    "model": "status/role",
                    "credential": "status-credential",
                    "fallbacks": [{"model": "status/fallback", "credential": "fallback-credential"}],
                    "allow_agent_sdk_fallback": True,
                    "max_output_tokens": 1234,
                }
            },
        },
    )
    config = AnimaWorksConfig.model_validate(
        {
            "helper_models": {
                "episode_summary": {"model": "config/role"},
                "default": {"model": "config/default"},
            },
            "consolidation": {"llm_model": "legacy/config"},
        }
    )

    resolved = resolve_helper_model("episode_summary", anima_dir, config=config)

    assert resolved.model == "status/role"
    assert resolved.credential == "status-credential"
    assert [(item.model, item.credential) for item in resolved.fallbacks] == [
        ("status/fallback", "fallback-credential")
    ]
    assert resolved.allow_agent_sdk_fallback is True
    assert resolved.max_output_tokens == 1234
    assert resolved.source == "status.helper_models.episode_summary"


def test_config_role_precedes_legacy_keys_and_ignores_default_credential() -> None:
    config = AnimaWorksConfig.model_validate(
        {
            "helper_models": {
                "episode_summary": {"model": "codex/role-summary"},
                "default": {"credential": "shared-helper-credential"},
            },
            "consolidation": {"llm_model": "openai/legacy-summary", "llm_credential": "openai"},
        }
    )

    resolved = resolve_helper_model("episode_summary", config=config)

    assert resolved.model == "codex/role-summary"
    assert resolved.credential != "shared-helper-credential"
    assert resolved.source == "config.helper_models.episode_summary"


def test_code_default_is_used_when_no_explicit_helper_or_legacy_model_exists() -> None:
    resolved = resolve_helper_model("episode_summary", config=AnimaWorksConfig())

    assert resolved.model == DEFAULT_CONSOLIDATION_MODEL
    assert resolved.credential == "anthropic"
    assert resolved.source == "code.DEFAULT_CONSOLIDATION_MODEL"


def test_background_model_and_main_lane_fallbacks_never_select_helper_models(tmp_path: Path) -> None:
    anima_dir = tmp_path / "alice"
    _write_status(
        anima_dir,
        {
            "model": "claude-opus-5-5",
            "credential": "anthropic",
            "background_model": "openai/background-only",
            "background_credential": "anthropic",
            "fallback_model": "anthropic/claude-fallback-only",
            "fallback_models": ["openai/deepseek-v4-flash-0731"],
        },
    )
    config = AnimaWorksConfig.model_validate(
        {
            "anima_defaults": {
                "model": "claude-opus-5-5",
                "background_model": "openai/background-only",
                "fallback_models": ["openai/deepseek-v4-flash-0731"],
            }
        }
    )

    resolved = [resolve_helper_model(role, anima_dir, config=config) for role in HELPER_MODEL_ROLES]

    # "Own model" is the main model only, never the background model or main-lane fallbacks.
    assert {(item.model, item.credential) for item in resolved} == {("claude-opus-5-5", "anthropic")}
    assert all(item.is_self for item in resolved)
    for item in resolved:
        used = [item.model, *(fallback.model for fallback in item.fallbacks)]
        assert not any(model in {"openai/background-only", "anthropic/claude-fallback-only"} for model in used)
        assert not any("deepseek-v4-flash-0731" in model for model in used)


def test_resolver_rejects_unknown_roles() -> None:
    with pytest.raises(ValueError, match="Unknown helper-model role"):
        resolve_helper_model("background_model", config=AnimaWorksConfig())


def test_startup_validation_warns_for_missing_and_incompatible_credentials(caplog: pytest.LogCaptureFixture) -> None:
    config = AnimaWorksConfig.model_validate(
        {
            "credentials": {"openai": {"api_key": "do-not-log-this-secret"}},
            "helper_models": {
                "episode_summary": {"model": "openai/gpt-test", "credential": "missing-credential"},
                "asset_reconcile": {"model": "claude-sonnet-4-6", "credential": "openai"},
            },
        }
    )

    diagnostics = validate_helper_model_credentials(config=config)

    assert any("role=episode_summary" in item and "credential_missing" in item for item in diagnostics)
    assert any("role=asset_reconcile" in item and "provider_mismatch" in item for item in diagnostics)
    assert "do-not-log-this-secret" not in caplog.text
    assert "Helper model credential validation" in caplog.text
