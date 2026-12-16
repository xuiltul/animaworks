from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Self roles run on the Anima's own model; unconfigured helper roles fall back to it."""

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from core.config.helper_models import (
    HELPER_MODEL_ROLES,
    SELF_SOURCE,
    resolve_helper_model,
    validate_helper_model_credentials,
)
from core.config.schemas import DEFAULT_CONSOLIDATION_MODEL, AnimaWorksConfig, HelperModelFallback

SELF_ROLES = sorted(HELPER_MODEL_ROLES)

_CREDENTIALS = {
    "anthropic": {"type": "claude_code_login"},
    "openai": {"type": "codex_login"},
}


def _write_status(anima_dir: Path, payload: dict) -> Path:
    anima_dir.mkdir(parents=True, exist_ok=True)
    (anima_dir / "status.json").write_text(json.dumps(payload), encoding="utf-8")
    return anima_dir


def _config(**overrides: object) -> AnimaWorksConfig:
    return AnimaWorksConfig.model_validate({"credentials": _CREDENTIALS, **overrides})


def _pairs(fallbacks: list[HelperModelFallback]) -> list[tuple[str, str | None]]:
    return [(item.model, item.credential) for item in fallbacks]


@pytest.fixture
def anima_dir(tmp_path: Path) -> Path:
    return _write_status(tmp_path / "animas" / "mei", {"model": "claude-opus-5-5", "credential": "anthropic"})


# ── Self roles ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("role", SELF_ROLES)
def test_self_roles_use_the_animas_own_model_by_default(anima_dir: Path, role: str) -> None:
    resolved = resolve_helper_model(role, anima_dir, config=_config())

    assert (resolved.model, resolved.credential) == ("claude-opus-5-5", "anthropic")
    assert resolved.source == SELF_SOURCE
    assert resolved.is_self
    assert resolved.allow_agent_sdk_fallback is True
    assert resolved.fallbacks == []


def test_legacy_keys_and_helper_default_never_become_fallbacks_for_self_roles(anima_dir: Path) -> None:
    config = _config(
        consolidation={
            "llm_model": "codex/gpt-6-luna",
            "llm_credential": "openai",
            "weekly_llm_model": "openai/weekly",
            "weekly_llm_credential": "openai",
            "llm_fallback_model": "ollama/fallback",
            "llm_fallback_credential": "local",
        },
        helper_models={"default": {"model": "openai/default", "credential": "openai"}},
    )

    for role in ("episode_summary",):
        resolved = resolve_helper_model(role, anima_dir, config=config)
        assert (resolved.model, resolved.source) == ("claude-opus-5-5", SELF_SOURCE)
        assert not resolved.fallbacks
        assert resolved.allow_agent_sdk_fallback is True


def test_helper_default_alone_is_ignored(anima_dir: Path) -> None:
    config = _config(helper_models={"default": {"model": "openai/default", "credential": "openai"}})

    resolved = resolve_helper_model("episode_summary", anima_dir, config=config)

    assert resolved.model == "claude-opus-5-5"
    assert not resolved.fallbacks


def test_explicit_role_model_opts_a_self_role_out(anima_dir: Path) -> None:
    _write_status(
        anima_dir,
        {
            "model": "claude-opus-5-5",
            "credential": "anthropic",
            "helper_models": {"episode_summary": {"model": "openai/status-summary", "credential": "openai"}},
        },
    )
    config = _config(helper_models={"episode_summary": {"model": "codex/config-project", "credential": "openai"}})

    summary = resolve_helper_model("episode_summary", anima_dir, config=config)

    assert (summary.model, summary.source) == ("openai/status-summary", "status.helper_models.episode_summary")
    assert not summary.is_self
    assert summary.allow_agent_sdk_fallback is False


def test_role_policy_without_a_model_applies_to_the_self_resolution(anima_dir: Path) -> None:
    config = _config(
        helper_models={
            "episode_summary": {
                "fallbacks": [{"model": "openai/role-fallback", "credential": "openai"}],
                "allow_agent_sdk_fallback": False,
                "max_output_tokens": 999,
            }
        }
    )

    resolved = resolve_helper_model("episode_summary", anima_dir, config=config)

    assert (resolved.model, resolved.source) == ("claude-opus-5-5", SELF_SOURCE)
    assert _pairs(resolved.fallbacks) == [("openai/role-fallback", "openai")]
    assert resolved.allow_agent_sdk_fallback is False
    assert resolved.max_output_tokens == 999


def test_saved_helper_default_does_not_disable_the_sdk_for_self(anima_dir: Path) -> None:
    saved = AnimaWorksConfig.model_validate({"credentials": _CREDENTIALS}).model_dump(mode="json")
    config = AnimaWorksConfig.model_validate(saved)
    assert not hasattr(config.helper_models, "default")

    for role in HELPER_MODEL_ROLES:
        resolved = resolve_helper_model(role, anima_dir, config=config)
        assert resolved.model == "claude-opus-5-5"
        assert resolved.is_self
        assert resolved.allow_agent_sdk_fallback is True


def test_without_anima_dir_roles_ignore_legacy_helper() -> None:
    legacy = _config(consolidation={"llm_model": "codex/gpt-6-luna", "llm_credential": "openai"})

    for role in SELF_ROLES:
        resolved = resolve_helper_model(role, config=legacy)
        assert (resolved.model, resolved.source) == (DEFAULT_CONSOLIDATION_MODEL, "code.DEFAULT_CONSOLIDATION_MODEL")
        assert resolved.allow_agent_sdk_fallback is False


@pytest.mark.parametrize(
    "status",
    [
        {"model": "claude-opus-5-5", "credential": "anthropic", "execution_mode": "D"},
        {"model": "gemini/gemini-3-pro", "credential": "anthropic"},
        {"model": "grok/grok-5", "credential": "anthropic"},
    ],
)
def test_modes_without_a_one_shot_backend_ignore_legacy_helper(tmp_path: Path, status: dict) -> None:
    anima_dir = _write_status(tmp_path / "animas" / "kai", status)
    legacy = _config(consolidation={"llm_model": "codex/gpt-6-luna", "llm_credential": "openai"})

    for role in SELF_ROLES:
        resolved = resolve_helper_model(role, anima_dir, config=legacy)
        assert (resolved.model, resolved.is_self) == (DEFAULT_CONSOLIDATION_MODEL, False)


def test_unconfigured_anima_credential_means_no_own_model(tmp_path: Path) -> None:
    anima_dir = _write_status(tmp_path / "animas" / "kai", {"model": "claude-opus-5-5", "credential": "missing"})

    resolved = resolve_helper_model("episode_summary", anima_dir, config=_config())

    assert (resolved.model, resolved.source) == (DEFAULT_CONSOLIDATION_MODEL, "code.DEFAULT_CONSOLIDATION_MODEL")


@pytest.mark.parametrize(
    ("model", "credential"),
    [
        ("claude-opus-5-5", "openai"),  # Mode S with a codex_login credential name
        ("codex/gpt-6-luna", "openai"),  # Mode C
        ("openai/gpt-test", "openai"),  # Mode A
    ],
)
def test_one_shot_modes_self_resolve_with_the_animas_credential(tmp_path: Path, model: str, credential: str) -> None:
    anima_dir = _write_status(tmp_path / "animas" / "kai", {"model": model, "credential": credential})

    resolved = resolve_helper_model("episode_summary", anima_dir, config=_config())

    assert (resolved.model, resolved.credential, resolved.is_self) == (model, credential, True)


def test_validation_does_not_flag_self_resolutions(tmp_path: Path) -> None:
    animas_dir = tmp_path / "animas"
    _write_status(animas_dir / "rin", {"model": "claude-opus-5-5", "credential": "openai"})

    diagnostics = validate_helper_model_credentials(animas_dir, config=_config())

    assert not any("anima=rin" in item for item in diagnostics)


# ── Call sites ───────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_helper_one_shot_does_not_retry_with_legacy_helper(anima_dir: Path) -> None:
    from core.llm.helper_completion import one_shot_helper_completion

    config = _config(consolidation={"llm_model": "codex/gpt-6-luna", "llm_credential": "openai"})
    resolved = resolve_helper_model("episode_summary", anima_dir, config=config)
    completion = AsyncMock(side_effect=[None, "helper response"])
    with patch("core.llm.oneshot.one_shot_completion", completion):
        result = await one_shot_helper_completion("prompt", role="episode_summary", resolved=resolved)

    assert result is None
    assert [(call.kwargs["model"], call.kwargs["credential"]) for call in completion.await_args_list] == [
        ("claude-opus-5-5", "anthropic"),
    ]
    assert all(call.kwargs["allow_agent_sdk_fallback"] is True for call in completion.await_args_list)
