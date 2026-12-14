from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Memory and explicit asset jobs use their owner unless the role names a model.

Only fallbacks listed on that role are attempted. Generic one-shot settings
and the main execution lane do not participate in retry selection.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.anima.workspace_files import IDENTITY_FILE
from core.config.schemas import (
    DEFAULT_CONSOLIDATION_MODEL,
    AnimaWorksConfig,
    HelperModelFallback,
    HelperModelRole,
)

logger = logging.getLogger("animaworks.config")

HELPER_MODEL_ROLES = ("episode_summary", "weekly_consolidation", "project_consolidation", "asset_reconcile")

# Execution modes with a one-shot backend (LiteLLM, Agent SDK, Codex SDK).
# An Anima in any other mode cannot serve its own helper calls.
ONE_SHOT_EXECUTION_MODES: frozenset[str] = frozenset({"A", "S", "C"})

# ``source`` values of a resolution that runs on the Anima's own model.
SELF_SOURCE = "anima.self"


@dataclass(frozen=True)
class ResolvedHelperModel:
    """Effective model and policy for one helper role."""

    model: str
    credential: str | None
    fallbacks: list[HelperModelFallback]
    allow_agent_sdk_fallback: bool
    max_output_tokens: int | None
    source: str

    @property
    def is_self(self) -> bool:
        """True when the primary model is the Anima's own main model."""
        return self.source == SELF_SOURCE


@dataclass(frozen=True)
class _ModelCandidate:
    model: str
    credential: str | None
    source: str


def _get(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _nonempty_string(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _role_config(value: Any, *, source: str) -> HelperModelRole | None:
    if isinstance(value, HelperModelRole):
        return value
    if isinstance(value, Mapping):
        try:
            return HelperModelRole.model_validate(value)
        except Exception:
            logger.debug("Ignoring malformed %s helper-model override", source, exc_info=True)
    return None


def _configured_credential_for_model(model: str, config: Any) -> str | None:
    """Infer only from model-owned credential settings, never anima background settings."""
    try:
        from core.config.model_mode import _match_models_json

        entry = _match_models_json(model)
        if entry is not None:
            credential = _nonempty_string(entry.get("credential"))
            if credential:
                return credential
    except Exception:
        logger.debug("Unable to inspect models.json credential mapping", exc_info=True)

    from core.config.model_config import _FAMILY_CREDENTIAL_MAP, _model_family

    family = _model_family(model)
    return _FAMILY_CREDENTIAL_MAP.get(family)


def _coerce_fallbacks(value: Any, config: Any) -> list[HelperModelFallback]:
    if not isinstance(value, list):
        return []
    resolved: list[HelperModelFallback] = []
    seen: set[tuple[str, str | None]] = set()
    for item in value:
        if isinstance(item, HelperModelFallback):
            model = _nonempty_string(item.model)
            credential = _nonempty_string(item.credential)
        elif isinstance(item, Mapping):
            model = _nonempty_string(item.get("model"))
            credential = _nonempty_string(item.get("credential"))
        elif isinstance(item, str):
            model = _nonempty_string(item)
            credential = None
        else:
            continue
        if model is None:
            continue
        credential = credential or _configured_credential_for_model(model, config)
        key = (model, credential)
        if key in seen:
            continue
        seen.add(key)
        resolved.append(HelperModelFallback(model=model, credential=credential))
    return resolved


def _anima_self_candidate(anima_dir: Path | None, config: Any) -> _ModelCandidate | None:
    """Return the Anima's own main model when it can serve one-shot helper calls.

    This mirrors ``load_model_config`` (status.json merged over
    ``anima_defaults``) against *config*, and takes only the main model and
    credential, never ``background_model`` or main-lane fallbacks.
    """
    if anima_dir is None:
        return None
    try:
        from core.config.model_mode import resolve_execution_mode
        from core.config.resolver import resolve_anima_config

        anima_path = Path(anima_dir)
        resolved, _credential = resolve_anima_config(config, anima_path.name, anima_dir=anima_path)
        model = _nonempty_string(resolved.model)
        if model is None:
            return None
        mode = resolve_execution_mode(config, model, resolved.execution_mode)
    except Exception:
        logger.debug("Anima %s has no usable own model for helper roles", anima_dir, exc_info=True)
        return None
    if str(mode).upper() not in ONE_SHOT_EXECUTION_MODES:
        return None
    return _ModelCandidate(model, _nonempty_string(resolved.credential), SELF_SOURCE)


def resolve_helper_model(
    role: str,
    anima_dir: Path | None = None,
    *,
    config: Any | None = None,
) -> ResolvedHelperModel:
    """Resolve a role override, the owning Anima, or the standalone default."""
    if role not in HELPER_MODEL_ROLES:
        raise ValueError(f"Unknown helper-model role: {role!r}")

    if config is None:
        try:
            from core.config.io import load_config

            config = load_config()
        except Exception:
            logger.debug("Failed to load config while resolving helper role %s", role, exc_info=True)
            config = AnimaWorksConfig()

    from core.platform.status_store import read_status

    status = read_status(Path(anima_dir)) if anima_dir is not None else {}
    status_models = status.get("helper_models")
    status_role = _role_config(
        status_models.get(role) if isinstance(status_models, Mapping) else None,
        source=f"status.helper_models.{role}",
    )

    helper_models = _get(config, "helper_models")
    config_role = _role_config(_get(helper_models, role), source=f"config.helper_models.{role}")
    layers = [item for item in (status_role, config_role) if item is not None]

    def setting(key: str, default: Any = None) -> Any:
        for layer in layers:
            if key in layer.model_fields_set:
                return getattr(layer, key)
        return default

    selected = None
    for layer, source in ((status_role, "status"), (config_role, "config")):
        if layer and (model := _nonempty_string(layer.model)):
            credential = _nonempty_string(layer.credential) or _configured_credential_for_model(model, config)
            selected = _ModelCandidate(model, credential, f"{source}.helper_models.{role}")
            break
    if selected is None:
        selected = _anima_self_candidate(anima_dir, config)
    if selected is None:
        selected = _ModelCandidate(
            DEFAULT_CONSOLIDATION_MODEL,
            _configured_credential_for_model(DEFAULT_CONSOLIDATION_MODEL, config),
            "code.DEFAULT_CONSOLIDATION_MODEL",
        )

    fallbacks = _coerce_fallbacks(setting("fallbacks", []), config)
    return ResolvedHelperModel(
        model=selected.model,
        credential=selected.credential,
        fallbacks=[f for f in fallbacks if (f.model, f.credential) != (selected.model, selected.credential)],
        allow_agent_sdk_fallback=setting("allow_agent_sdk_fallback", selected.source == SELF_SOURCE),
        max_output_tokens=setting("max_output_tokens"),
        source=selected.source,
    )


def _model_family(model: str) -> str:
    from core.config.model_config import _model_family as model_family

    return model_family(model)


def _credential_family(credential_name: str, credential: Any) -> str | None:
    name_family = {
        "anthropic": "anthropic",
        "openai": "openai",
        "ollama": "ollama",
        "google": "google",
        "vertex_ai": "vertex_ai",
        "gemini": "google",
        "azure": "azure",
        "grok": "grok",
        "xai": "grok",
        "agy": "google",
        "bedrock": "bedrock",
        "codex": "openai",
    }
    by_type = {
        "openai": "openai",
        "codex_login": "openai",
        "codex_azure": "openai",
        "claude_code_login": "anthropic",
        "anthropic": "anthropic",
        "ollama": "ollama",
        "google": "google",
        "gemini": "google",
        "vertex_ai": "vertex_ai",
        "azure": "azure",
        "grok": "grok",
        "bedrock": "bedrock",
    }
    credential_type = _get(credential, "type")
    if isinstance(credential_type, str) and credential_type.lower() in by_type:
        return by_type[credential_type.lower()]
    return name_family.get(credential_name.lower())


def validate_helper_model_credentials(
    animas_dir: Path | None = None,
    *,
    config: Any | None = None,
) -> list[str]:
    """Log one-line warnings for unresolved or contradictory helper credentials."""
    if config is None:
        try:
            from core.config.io import load_config

            config = load_config()
        except Exception:
            logger.warning("Helper model credential validation skipped: config could not be loaded")
            return []

    anima_dirs: list[Path | None] = [None]
    if animas_dir is not None:
        root = Path(animas_dir)
        if (root / "status.json").is_file():
            anima_dirs.append(root)
        elif root.is_dir():
            anima_dirs.extend(
                child
                for child in sorted(root.iterdir())
                if child.is_dir() and ((child / "status.json").is_file() or (child / IDENTITY_FILE).is_file())
            )

    credentials = _get(config, "credentials", {})
    if not isinstance(credentials, Mapping):
        credentials = {}
    diagnostics: list[str] = []
    emitted: set[tuple[str, str, str, str]] = set()

    for anima_dir in anima_dirs:
        anima_name = anima_dir.name if anima_dir is not None else "*"
        for role in HELPER_MODEL_ROLES:
            try:
                resolved = resolve_helper_model(role, anima_dir, config=config)
            except Exception as exc:
                diagnostics.append(f"role={role} anima={anima_name} resolution={type(exc).__name__}")
                continue
            if resolved.is_self:
                # The Anima's own model and credential are what its own turns
                # already run on (Mode S ignores a non-Anthropic credential name).
                continue
            credential_name = resolved.credential
            issue = ""
            if credential_name and credential_name not in credentials:
                issue = "credential_missing"
            elif credential_name:
                from core.config.model_config import _FAMILY_CREDENTIAL_MAP

                model_family = _model_family(resolved.model)
                expected_name = _FAMILY_CREDENTIAL_MAP.get(model_family)
                if expected_name and credential_name != expected_name:
                    credential = credentials.get(credential_name)
                    has_custom_endpoint = bool(_get(credential, "base_url"))
                    actual_family = _credential_family(credential_name, credential)
                    expected_family = _credential_family(expected_name, credentials.get(expected_name))
                    if (
                        not has_custom_endpoint
                        and actual_family
                        and expected_family
                        and actual_family != expected_family
                    ):
                        issue = "provider_mismatch"
            if not issue:
                continue
            key = (role, resolved.model, credential_name or "", issue)
            if key in emitted:
                continue
            emitted.add(key)
            detail = f"role={role} anima={anima_name} model={resolved.model} credential={credential_name} issue={issue}"
            diagnostics.append(detail)
            logger.warning("Helper model credential validation: %s", detail)

    return diagnostics


__all__ = [
    "HELPER_MODEL_ROLES",
    "ONE_SHOT_EXECUTION_MODES",
    "SELF_SOURCE",
    "ResolvedHelperModel",
    "resolve_helper_model",
    "validate_helper_model_credentials",
]
