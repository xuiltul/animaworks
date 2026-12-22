# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.

"""Model configuration resolution: load_model_config, penalties, max_tokens."""

from __future__ import annotations

import fnmatch
import importlib.util
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.config import model_mode
from core.config.model_mode import _match_models_json, _pattern_specificity
from core.config.schemas import AnimaWorksConfig
from core.i18n import t
from core.platform.status_store import update_status

if TYPE_CHECKING:
    from core.schemas import ModelConfig

logger = logging.getLogger("animaworks.config")

EFFECTIVE_MODEL_FIELDS = ("model", "execution_mode", "resolved_mode", "credential")


def effective_model_key(cfg: Any) -> tuple[Any, ...]:
    """Return the fields that determine effective executor/model routing."""
    return tuple(getattr(cfg, field, None) for field in EFFECTIVE_MODEL_FIELDS)


def same_effective_model(left: Any, right: Any) -> bool:
    """Compare configs by the fields that determine executor/model routing."""
    return effective_model_key(left) == effective_model_key(right)


# ---------------------------------------------------------------------------
# load_model_config
# ---------------------------------------------------------------------------

_SENTINEL = object()


def load_model_config(anima_dir: Path) -> ModelConfig:
    """The sole function that builds a ``ModelConfig`` for *anima_dir* from config.json."""
    from core.config.models import get_config_path, load_config, resolve_anima_config, resolve_execution_mode
    from core.schemas import ModelConfig

    config_path = get_config_path()
    if not config_path.exists():
        return ModelConfig()

    config = load_config(config_path)
    anima_name = anima_dir.name
    resolved, credential = resolve_anima_config(config, anima_name, anima_dir=anima_dir)

    cred_name = resolved.credential
    api_key_env = f"{cred_name.upper()}_API_KEY"
    cred_type = getattr(credential, "type", None)
    if not isinstance(cred_type, str):
        cred_type = None
    mode = resolve_execution_mode(
        config,
        resolved.model,
        resolved.execution_mode,
    )
    return ModelConfig(
        model=resolved.model,
        fallback_model=resolved.fallback_model,
        fallback_models=resolved.fallback_models,
        background_model=resolved.background_model,
        background_credential=resolved.background_credential,
        max_tokens=resolved.max_tokens,
        credential=cred_name,
        credential_type=cred_type,
        api_key=credential.api_key or None,
        api_key_env=api_key_env,
        api_base_url=credential.base_url,
        context_threshold=resolved.context_threshold,
        context_absolute_ceiling=resolved.context_absolute_ceiling,
        task_compaction_tokens=resolved.task_compaction_tokens,
        task_compaction_max=resolved.task_compaction_max,
        max_session_age_hours=resolved.max_session_age_hours,
        conversation_history_threshold=resolved.conversation_history_threshold,
        execution_mode=resolved.execution_mode,
        supervisor=resolved.supervisor,
        speciality=resolved.speciality,
        resolved_mode=mode,
        thinking=resolved.thinking,
        thinking_effort=resolved.thinking_effort,
        model_thinking_efforts=resolved.model_thinking_efforts,
        background_thinking_effort=resolved.background_thinking_effort,
        voice_thinking_effort=resolved.voice_thinking_effort,
        heartbeat_enabled=resolved.heartbeat_enabled,
        token_budget_monthly=resolved.token_budget_monthly,
        extra_keys=credential.keys or {},
        mode_s_auth=resolved.mode_s_auth,
        extra_mcp_servers=resolved.extra_mcp_servers,
    )


# ---------------------------------------------------------------------------
# Thinking effort per model
# ---------------------------------------------------------------------------


def configured_model_effort(model_config: ModelConfig) -> str | None:
    """Return the effort set for this model specifically, or ``None``.

    The Anima's own ``model_thinking_efforts`` (status.json) wins over the
    fleet-wide ``reasoning_effort`` of the matching models.json entry.
    """
    efforts = model_config.model_thinking_efforts
    model = model_config.model
    if model in efforts:
        return efforts[model]
    for pattern in sorted(efforts, key=_pattern_specificity):
        if fnmatch.fnmatchcase(model, pattern):
            return efforts[pattern]
    value = (model_mode._match_models_json(model) or {}).get("reasoning_effort")
    return value if isinstance(value, str) and value else None


def effort_for_model(model_config: ModelConfig) -> str | None:
    """Return the effort for the model that actually runs, fallbacks included.

    A fallback inherits the Anima's ``thinking_effort``, which its provider may
    reject, so a setting for the model itself always comes first.
    """
    return configured_model_effort(model_config) or model_config.thinking_effort


EFFORT_LEVELS = ("minimal", "low", "medium", "high", "xhigh", "max", "ultra")


def update_status_model_effort(anima_dir: Path, model: str, effort: str | None) -> dict[str, str]:
    """Set (or with ``None`` remove) one model's effort in status.json."""
    if effort is not None and effort not in EFFORT_LEVELS:
        raise ValueError(f"effort must be one of {', '.join(EFFORT_LEVELS)}")

    def apply(status: dict[str, Any]) -> dict[str, Any]:
        efforts = dict(status.get("model_thinking_efforts") or {})
        efforts.pop(model, None)
        if effort is not None:
            efforts[model] = effort
        status["model_thinking_efforts"] = efforts
        return status

    return update_status(anima_dir, apply)["model_thinking_efforts"]


def with_fixed_effort(model_config: ModelConfig, effort: str) -> ModelConfig:
    """Copy *model_config* so *effort* applies to whichever model runs."""
    return model_config.model_copy(update={"thinking_effort": effort, "model_thinking_efforts": {"*": effort}})


# ---------------------------------------------------------------------------
# Runtime fallback resolution
# ---------------------------------------------------------------------------


def _resolved_mode_for_config(model_config: ModelConfig, config: AnimaWorksConfig) -> str:
    """Return the canonical execution mode for a runtime ``ModelConfig``."""
    from core.config.model_mode import resolve_execution_mode

    mode = model_config.resolved_mode or model_config.execution_mode
    if mode:
        return resolve_execution_mode(config, model_config.model, mode)
    return resolve_execution_mode(config, model_config.model)


def _guard_key_for_model_config(model_config: ModelConfig, config: AnimaWorksConfig) -> str:
    """Build the realm-qualified rate-guard key used by an execution mode."""
    from core.execution.engine_base import engine_guard_key

    return engine_guard_key(
        _resolved_mode_for_config(model_config, config),
        model_config.model,
        mode_s_auth=model_config.mode_s_auth,
    )


def _fallback_credential_name(model: str, config: AnimaWorksConfig | None = None) -> str | None:
    """Resolve the configured credential name for a fallback model family.

    DeepSeek GPT-format models (``openai/deepseek-*``) are served behind an
    OpenAI-compatible gateway (e.g. a vLLM host), not the ``openai`` cloud
    endpoint.  Route them to the DeepSeek gateway credential instead: a
    dedicated ``deepseek`` credential when present, else the configured
    ``background_credential`` gateway that hosts these models.
    """
    from core.llm.guard.error_classifier import provider_family_of

    entry = _match_models_json(model)
    if entry and isinstance(entry.get("credential"), str):
        return entry["credential"]
    model_family = _model_family(model)
    if model_family == "openai" and model.split("/", 1)[-1].startswith("deepseek-"):
        dedicated = _FAMILY_CREDENTIAL_MAP.get("deepseek")
        if dedicated:
            return dedicated
        from core.config.io import load_config

        cfg = config if config is not None else load_config()
        bg_cred = getattr(getattr(cfg, "anima_defaults", None), "background_credential", None)
        if isinstance(bg_cred, str) and bg_cred:
            return bg_cred
        return None
    return _FAMILY_CREDENTIAL_MAP.get(model_family) or _FAMILY_CREDENTIAL_MAP.get(provider_family_of(model))


# Engines that authenticate through their own CLI credential store and so
# need no entry in ``config.credentials``.
_CLI_AUTH_MODES = frozenset({"C", "D", "G", "X", "Y"})


def _credential_supports_mode(credential: Any, mode: str) -> bool:
    """Reject explicitly foreign provider credentials, not opaque API keys.

    Legacy ``api_key`` credentials can describe a deliberate Anthropic proxy.
    An OpenAI gateway or Codex login, however, cannot authenticate Claude SDK
    requests. Inherited background defaults must not cross that boundary.
    """
    return not (mode.upper() == "S" and getattr(credential, "type", None) in {"openai", "codex_login"})


def _mode_s_default_credential(resolved_mode: str) -> str | None:
    """Credential for a Mode S model whose family cannot be read off the name.

    The model picker offers the Claude CLI's own aliases (``opus``,
    ``sonnet``, ``fable`` — whatever ``claude --help`` lists), which carry
    no ``provider/`` prefix and do not start with ``claude-``, so family
    detection finds nothing and the override used to be dropped for the
    entire Claude group.  Mode S *is* the Claude CLI / Agent SDK, so
    Anthropic is the right credential for any name it accepts.
    """
    if resolved_mode != "S":
        return None
    return _FAMILY_CREDENTIAL_MAP.get("claude")


def can_build_model_override(mode: str, model: str, config: AnimaWorksConfig) -> bool:
    """Whether an override for *mode*/*model* would resolve to a credential.

    The same decision :func:`build_model_override_config` makes, without a
    base config, so a request carrying an unusable override can be rejected
    at the wall instead of being dropped deep inside the anima where only a
    log line records it.
    """
    resolved_mode = mode.upper()
    if resolved_mode in _CLI_AUTH_MODES:
        return True
    name = _fallback_credential_name(model, config) or _mode_s_default_credential(resolved_mode)
    credential = config.credentials.get(name) if name else None
    return credential is not None and _credential_supports_mode(credential, resolved_mode)


def build_model_override_config(
    base: ModelConfig,
    mode: str,
    model: str,
    config: AnimaWorksConfig,
    *,
    credential_name: str | None = None,
) -> ModelConfig | None:
    """Build a ModelConfig for a requested model, resolving credential by mode.

    Shared candidate construction for fallback selection and per-task model
    overrides.  CLI-auth engines (C/D/G/X) authenticate via their own CLI
    credential stores, so the base credential fields are explicitly cleared
    (only ``model`` / ``execution_mode`` / ``resolved_mode`` are replaced and
    any inherited credential fields are reset to keep stale keys from leaking
    across providers).  Other modes (S/A/etc.) resolve a family credential via
    :func:`_fallback_credential_name` and replace the credential fields;
    returns ``None`` when no credential can be resolved (caller should fall
    back to the base config rather than risk an auth error).
    """
    resolved_mode = mode.upper()
    if resolved_mode in _CLI_AUTH_MODES and credential_name is None:
        # CLI-auth engines (codex/cursor/gemini/grok/agy) authenticate via their own
        # CLI credential stores, so the base credential fields are stale here.
        # Clear them explicitly: e.g. an Anthropic-credential anima using a
        # ``g:gemini/...`` override would otherwise leak the Anthropic API key
        # to Google (gemini_cli._resolve_api_key prefers model_config.api_key).
        # Gemini falls back to the OS env var GEMINI_API_KEY, which is correct.
        return base.model_copy(
            update={
                "model": model,
                "execution_mode": resolved_mode,
                "resolved_mode": resolved_mode,
                "credential": None,
                "credential_type": None,
                "api_key": None,
                # "" (not None): schema declares str, and readers pass this to
                # os.environ.get(), which raises TypeError on None.
                "api_key_env": "",
                "api_base_url": None,
                "extra_keys": {},
                "mode_s_auth": None,
            },
        )
    credential_name = (
        credential_name or _fallback_credential_name(model, config) or _mode_s_default_credential(resolved_mode)
    )
    credential = config.credentials.get(credential_name) if credential_name else None
    if credential is None:
        logger.warning(
            "build_model_override_config: no credential configured for model %r (family=%r)",
            model,
            credential_name,
        )
        return None
    if not _credential_supports_mode(credential, resolved_mode):
        logger.warning(
            "Credential %s (type=%s) is incompatible with execution mode %s",
            credential_name,
            credential.type,
            resolved_mode,
        )
        return None
    credential_type = getattr(credential, "type", None)
    if not isinstance(credential_type, str):
        credential_type = None
    mode_s_auth = (
        infer_mode_s_auth(
            mode=resolved_mode,
            credential_name=credential_name,
            config=config,
        )
        if resolved_mode == "S"
        else None
    )
    return base.model_copy(
        update={
            "model": model,
            "execution_mode": resolved_mode,
            "resolved_mode": resolved_mode,
            "credential": credential_name,
            "credential_type": credential_type,
            "api_key": credential.api_key or None,
            "api_key_env": f"{credential_name.upper()}_API_KEY",
            "api_base_url": credential.base_url,
            "extra_keys": dict(credential.keys or {}),
            "mode_s_auth": mode_s_auth,
        },
    )


def resolve_effective_model_config(
    model_config: ModelConfig,
    *,
    config: AnimaWorksConfig | None = None,
    unavailable_modes: frozenset[str] = frozenset(),
) -> ModelConfig:
    """Select the first usable fallback while the primary realm is blocked.

    The returned copy is ephemeral and never writes ``status.json``.  The
    original object is returned unchanged when the primary is available, no
    fallback is configured, or every fallback is unusable (fail-open).
    """
    from core.schemas import ModelConfig as RuntimeModelConfig

    if not isinstance(model_config, RuntimeModelConfig):
        return model_config
    if not model_config.fallback_models:
        return model_config

    from core.config.io import load_config
    from core.config.model_mode import parse_fallback_entry
    from core.llm.guard.rate_guard import get_rate_guard

    config = config if config is not None else load_config()
    guard = get_rate_guard()
    primary_key = _guard_key_for_model_config(model_config, config)
    primary_remaining = guard.blocked_remaining(primary_key)
    if primary_remaining <= 0:
        return model_config
    earliest_config = model_config
    earliest_until = guard.blocked_until(primary_key)
    earliest_remaining = primary_remaining
    busy_candidate: ModelConfig | None = None

    for entry in model_config.fallback_models:
        parsed = parse_fallback_entry(entry, config)
        if parsed is None:
            continue
        mode, model = parsed
        resolved_mode = mode.upper()
        if resolved_mode in unavailable_modes:
            continue

        if resolved_mode == "X" and shutil.which("grok") is None:
            logger.debug("Skipping fallback %s:%s: grok CLI is unavailable", mode, model)
            continue
        if resolved_mode == "Y" and shutil.which("agy") is None:
            logger.debug("Skipping fallback %s:%s: agy CLI is unavailable", mode, model)
            continue
        if resolved_mode == "C":
            try:
                codex_available = importlib.util.find_spec("openai_codex") is not None
            except (ImportError, ValueError):
                codex_available = False
            if not codex_available:
                logger.debug("Skipping fallback %s:%s: openai_codex is unavailable", mode, model)
                continue

        candidate = build_model_override_config(model_config, mode, model, config)
        if candidate is None:
            logger.warning(
                "Skipping fallback %s:%s: no credential configured for model family",
                mode,
                model,
            )
            continue
        candidate_key = _guard_key_for_model_config(candidate, config)
        candidate_remaining = guard.blocked_remaining(candidate_key)
        if candidate_remaining > 0:
            candidate_until = guard.blocked_until(candidate_key)
            if candidate_until < earliest_until:
                earliest_config = candidate
                earliest_until = candidate_until
                earliest_remaining = candidate_remaining
            continue

        from core.execution.busy_probe import is_model_busy

        if is_model_busy(_match_models_json(model)):
            # Congested self-hosted model: prefer a later free candidate, but
            # keep it as the choice of last resort over a blocked one.
            logger.info("Skipping busy fallback %s:%s", mode, model)
            if busy_candidate is None:
                busy_candidate = candidate
            continue

        logger.warning(
            "primary %s blocked (%.0fs) \u2192 fallback %s:%s",
            model_config.model,
            primary_remaining,
            mode,
            model,
        )
        return candidate

    if busy_candidate is not None:
        logger.warning(
            "primary %s blocked (%.0fs) → busy fallback %s (no free candidate)",
            model_config.model,
            primary_remaining,
            busy_candidate.model,
        )
        return busy_candidate

    if earliest_config is not model_config:
        logger.warning(
            "all usable fallback candidates blocked; selecting earliest release %s (%.0fs)",
            earliest_config.model,
            earliest_remaining,
        )
    return earliest_config


@dataclass(frozen=True)
class ModelSelection:
    """Ephemeral route decision; contains no engine-native session identity."""

    primary: ModelConfig
    effective: ModelConfig
    mode: str
    credential: str | None
    reason: str
    guard_key: str


def resolve_model_selection(
    base: ModelConfig,
    *,
    lane: str = "chat",
    requested_model: str | None = None,
    config: AnimaWorksConfig | None = None,
    apply_fallback: bool = True,
) -> ModelSelection:
    """Resolve explicit request, lane default, then permitted fallback.

    Credential ownership changes with the route, never with the shape of an
    API key. A same-provider background model preserves custom credentials;
    an explicit background credential takes precedence over that inheritance.
    Explicit requests are rejected when unusable instead of silently answered
    by the default model. All copies are request-local.
    """
    from core.config.io import load_config
    from core.config.model_mode import parse_fallback_entry

    config = config if config is not None else load_config()
    primary = base
    reason = "anima_default"
    if lane in {"background", "heartbeat", "cron"}:
        background = base.background_model or config.heartbeat.default_model
        credential_name = base.background_credential
        background_mode = _resolved_mode_for_config(base, config)
        if background:
            parsed_background = parse_fallback_entry(background, config)
            if parsed_background is None:
                raise ValueError(f"Invalid background model: {background!r}")
            background_mode = parsed_background[0]
        background_credential = config.credentials.get(credential_name) if credential_name else None
        if background_credential is not None and not _credential_supports_mode(background_credential, background_mode):
            logger.warning(
                "Ignoring incompatible background credential %s (type=%s) for mode %s; keeping provider auth",
                credential_name,
                background_credential.type,
                background_mode,
            )
            credential_name = None
        if background and background != base.model:
            parsed = parse_fallback_entry(background, config)
            if parsed is None:
                raise ValueError(f"Invalid background model: {background!r}")
            mode, model = parsed
            if (
                not credential_name
                and mode.upper() == _resolved_mode_for_config(base, config)
                and _model_family(model) == _model_family(base.model)
            ):
                primary = base.model_copy(
                    update={"model": model, "execution_mode": mode.upper(), "resolved_mode": mode.upper()}
                )
            else:
                primary = build_model_override_config(base, mode, model, config, credential_name=credential_name)
                if primary is None:
                    raise ValueError(f"No credential configured for background model: {background!r}")
                if primary.credential:
                    primary = primary.model_copy(update={"background_credential": primary.credential})
            reason = "background_model" if base.background_model else "heartbeat_default"
        elif credential_name:
            primary = build_model_override_config(
                base,
                _resolved_mode_for_config(base, config),
                base.model,
                config,
                credential_name=credential_name,
            )
            if primary is None:
                raise ValueError(f"Unknown background credential: {base.background_credential!r}")
            reason = "background_credential"
        if base.background_thinking_effort and base.background_thinking_effort != primary.thinking_effort:
            primary = primary.model_copy(update={"thinking_effort": base.background_thinking_effort})
    if requested_model:
        parsed = parse_fallback_entry(requested_model, config)
        if parsed is None:
            raise ValueError(f"Invalid model override: {requested_model!r}")
        mode, model = parsed
        # An explicit request for the current route must keep its configured
        # auth realm, including custom gateways and CLI API authentication.
        if model != primary.model or mode.upper() != _resolved_mode_for_config(primary, config):
            candidate = build_model_override_config(primary, mode, model, config)
            if candidate is None:
                raise ValueError(f"No credential configured for model override: {requested_model!r}")
            primary = candidate
        reason = "explicit_override"
    if lane == "voice":
        primary = with_fixed_effort(primary, base.voice_thinking_effort or "low")
    effective = resolve_effective_model_config(primary, config=config) if apply_fallback else primary
    if effective is not primary:
        reason = "rate_guard_fallback"
    mode = _resolved_mode_for_config(effective, config)
    key = _guard_key_for_model_config(effective, config)
    logger.info(
        "model_selected lane=%s requested=%s primary=%s effective=%s mode=%s credential=%s realm=%s reason=%s",
        lane,
        requested_model or "",
        primary.model,
        effective.model,
        mode,
        effective.credential,
        key,
        reason,
    )
    return ModelSelection(primary, effective, mode, effective.credential, reason, key)


def resolve_unavailable_model_config(
    base: ModelConfig,
    *,
    unavailable_modes: frozenset[str],
) -> ModelConfig | None:
    """Select only explicitly configured alternatives to a missing engine."""
    from core.config.io import load_config
    from core.llm.guard.rate_guard import get_rate_guard

    config = load_config()
    guard = get_rate_guard()
    guard.report_block(
        _guard_key_for_model_config(base, config), guard.config.default_block_seconds, "executor_unavailable"
    )
    entries = list(base.fallback_models)
    # Legacy singular fallback remains an explicit choice, behind the ordered
    # list; it is never synthesized from a provider prefix or an API key.
    if base.fallback_model and base.fallback_model not in entries:
        entries.append(base.fallback_model)
    if not entries:
        return None
    primary = base.model_copy(update={"fallback_models": entries})
    effective = resolve_effective_model_config(primary, config=config, unavailable_modes=unavailable_modes)
    if _resolved_mode_for_config(effective, config) in unavailable_modes:
        return None
    return effective


def fallback_event_meta(
    primary: ModelConfig,
    effective: ModelConfig,
) -> dict[str, str | float] | None:
    """Describe a selected fallback for activity-log callers.

    ``None`` means the effective config is the primary config.  Remaining
    seconds are re-read from the primary guard key so all execution paths can
    share the same metadata construction without retaining mutable state.
    """
    primary_mode = (primary.resolved_mode or primary.execution_mode or "").upper()
    effective_mode = (effective.resolved_mode or effective.execution_mode or "").upper()
    if primary.model == effective.model and primary_mode == effective_mode:
        return None

    from core.config.io import load_config
    from core.llm.guard.rate_guard import get_rate_guard

    config = load_config()
    guard = get_rate_guard()
    primary_key = _guard_key_for_model_config(primary, config)
    remaining = guard.blocked_remaining(primary_key)
    reason = guard.block_reason(primary_key)
    if not isinstance(reason, str) or not reason:
        reason = "unknown"
    return {
        "primary": primary.model,
        "fallback": f"{effective_mode.lower()}:{effective.model}",
        "reason": f"rate_guard_blocked:{reason}",
        "remaining": remaining,
    }


# ---------------------------------------------------------------------------
# resolve_penalties
# ---------------------------------------------------------------------------


def resolve_penalties(model_name: str) -> dict[str, float]:
    """Resolve frequency_penalty and presence_penalty from models.json.

    Returns a dict with only the keys that have non-None values.
    An empty dict means no penalties configured (backward-compatible).
    Values are clamped to [-2.0, 2.0] per the OpenAI API specification.
    """
    entry = _match_models_json(model_name)
    result: dict[str, float] = {}
    if entry is not None:
        for key in ("frequency_penalty", "presence_penalty"):
            val = entry.get(key)
            if val is not None:
                try:
                    result[key] = max(-2.0, min(2.0, float(val)))
                except (ValueError, TypeError):
                    pass
    return result


# ---------------------------------------------------------------------------
# max_tokens resolution
# ---------------------------------------------------------------------------

DEFAULT_MAX_TOKENS: int = 8192
_THINKING_MIN_MAX_TOKENS: int = 16384


def _match_model_max_tokens(
    model_name: str,
    config: AnimaWorksConfig | None = None,
) -> int | None:
    """Match *model_name* against ``config.model_max_tokens`` pattern table."""
    if config is None:
        try:
            from core.config.models import load_config

            config = load_config()
        except Exception:
            return None
    table = config.model_max_tokens or {}
    if not table:
        return None
    bare = model_name.split("/", 1)[-1] if "/" in model_name else model_name
    for pattern, value in table.items():
        if fnmatch.fnmatch(model_name, pattern) or fnmatch.fnmatch(bare, pattern):
            return value
    return None


def resolve_max_tokens(
    model_name: str,
    explicit: int | None,
    thinking: bool | None,
    config: AnimaWorksConfig | None = None,
) -> int:
    """Resolve effective max_tokens.

    Priority:
      1. ``config.model_max_tokens`` pattern match (overrides all)
      2. Thinking minimum floor (16384 when thinking enabled, raises low values)
      3. Explicit value (status.json ``max_tokens``)
      4. DEFAULT_MAX_TOKENS (8192)
    """
    matched = _match_model_max_tokens(model_name, config)
    if matched is not None:
        return matched
    base = explicit if (explicit is not None and explicit != DEFAULT_MAX_TOKENS) else DEFAULT_MAX_TOKENS
    if thinking:
        return max(_THINKING_MIN_MAX_TOKENS, base)
    return base


# ---------------------------------------------------------------------------
# update_status_model
# ---------------------------------------------------------------------------


def update_status_model(
    anima_dir: Path,
    *,
    model: str | None = None,
    credential: str | None = None,
    background_model: str | None | object = _SENTINEL,
    background_credential: str | None | object = _SENTINEL,
) -> None:
    """Update model/credential in an anima's status.json (atomic write).

    For background_model/background_credential, pass empty string ``""`` to
    clear (remove the field).  The default sentinel leaves the field unchanged.
    """
    status_path = anima_dir / "status.json"
    if not status_path.is_file():
        raise FileNotFoundError(f"status.json not found: {status_path}")

    def apply_update(data: dict[str, Any]) -> None:
        if model is not None:
            data["model"] = model
        if credential is not None:
            data["credential"] = credential
        if background_model is not _SENTINEL:
            if background_model:
                data["background_model"] = background_model
            else:
                data.pop("background_model", None)
        if background_credential is not _SENTINEL:
            if background_credential:
                data["background_credential"] = background_credential
            else:
                data.pop("background_credential", None)

    update_status(anima_dir, apply_update)


# ── ModelFamily ──────────────────────────────────────────────────────


def _model_family(model: str) -> str:
    """Extract model family prefix.

    ``claude-*`` → ``"claude"``, ``prefix/rest`` → ``prefix``,
    anything else → the model string itself.
    """
    if model.startswith("claude-") or model == "claude":
        return "claude"
    if "/" in model:
        return model.split("/", 1)[0]
    return model


_FAMILY_CREDENTIAL_MAP: dict[str, str] = {
    "anthropic": "anthropic",
    "claude": "anthropic",
    "openai": "openai",
    "ollama": "ollama",
    "google": "google",
    "vertex_ai": "vertex_ai",
    "gemini": "gemini",
    "codex": "openai",
    "bedrock": "anthropic",
    "cursor": "anthropic",
    "grok": "grok",
    "xai": "grok",
    # Mode Y authenticates through the agy CLI itself, so this mapping only
    # labels the provider family for catalog/UI purposes.
    "agy": "google",
    "azure": "azure",
}


# ── infer_mode_s_auth ────────────────────────────────────────────────


def infer_mode_s_auth(
    *,
    mode: str,
    credential_name: str,
    config: AnimaWorksConfig,
) -> str | None:
    """Infer ``mode_s_auth`` value from credential type.

    Returns ``None`` when *mode* is not ``"S"`` or no inference is possible.
    """
    if mode != "S":
        return None
    credential = config.credentials.get(credential_name)
    cred_type = getattr(credential, "type", "") if credential is not None else ""
    if cred_type == "claude_code_login":
        return "max"
    if cred_type == "api_key":
        return "api"
    return getattr(config.anima_defaults, "mode_s_auth", None)


# ── smart_update_model ───────────────────────────────────────────────


def smart_update_model(
    anima_dir: Path,
    *,
    model: str,
    credential: str | None = None,
    config: AnimaWorksConfig | None = None,
) -> dict[str, Any]:
    """Update model with automatic resolution of execution_mode, credential, and related fields.

    When the model family changes (e.g. ``ollama/*`` → ``claude-*``), credential,
    thinking, and max_tokens are auto-adjusted.  ``execution_mode`` and
    ``mode_s_auth`` are always resolved.

    Args:
        anima_dir: Path to the anima directory.
        model: New model name.
        credential: Explicit credential override (skips auto-inference).
        config: AppConfig instance (lazy-loaded if None).

    Returns:
        Dict summarizing applied changes.
    """
    status_path = anima_dir / "status.json"
    if not status_path.is_file():
        raise FileNotFoundError(f"status.json not found: {status_path}")

    if config is None:
        from core.config.io import load_config

        config = load_config()

    from core.config.model_mode import resolve_execution_mode

    new_family = _model_family(model)
    next_mode = resolve_execution_mode(config, model)
    result: dict[str, Any] = {}

    def apply_update(data: dict[str, Any]) -> None:
        old_model = data.get("model", "")
        family_changed = _model_family(old_model) != new_family
        data["model"] = model
        data["execution_mode"] = next_mode

        # -- credential resolution --
        if credential is not None:
            old_cred = data.get("credential", "")
            data["credential"] = credential
        elif family_changed:
            old_cred = data.get("credential", "")
            mapped = _FAMILY_CREDENTIAL_MAP.get(new_family)
            if mapped and mapped in config.credentials:
                data["credential"] = mapped
                logger.info(t("model_config.credential_auto_switch", old=old_cred, new=mapped))
            else:
                default_cred = getattr(config.anima_defaults, "credential", None)
                if default_cred:
                    data["credential"] = default_cred
                    logger.info(t("model_config.credential_fallback_defaults", family=new_family, default=default_cred))
                else:
                    logger.warning(t("model_config.credential_keep_current", current=old_cred))

        # -- mode_s_auth resolution --
        next_credential = data.get("credential", "")
        if next_mode == "S" and next_credential:
            inferred_auth = infer_mode_s_auth(mode=next_mode, credential_name=next_credential, config=config)
            if inferred_auth:
                data["mode_s_auth"] = inferred_auth
            else:
                data.pop("mode_s_auth", None)
        else:
            data.pop("mode_s_auth", None)

        # -- clear stale overrides on family change --
        cleared: list[str] = []
        if family_changed and credential is None:
            for field in ("thinking", "max_tokens"):
                if field in data:
                    data.pop(field)
                    cleared.append(field)
        result.update(
            model=model,
            credential=data.get("credential", ""),
            execution_mode=next_mode,
            mode_s_auth=data.get("mode_s_auth"),
            family_changed=family_changed,
            cleared_fields=cleared,
        )

    update_status(anima_dir, apply_update)
    return result


__all__ = [
    "EFFECTIVE_MODEL_FIELDS",
    "effective_model_key",
    "same_effective_model",
    "ModelSelection",
    "resolve_model_selection",
    "resolve_unavailable_model_config",
    "load_model_config",
    "resolve_effective_model_config",
    "fallback_event_meta",
    "resolve_penalties",
    "resolve_max_tokens",
    "DEFAULT_MAX_TOKENS",
    "_THINKING_MIN_MAX_TOKENS",
    "_match_model_max_tokens",
    "update_status_model",
    "_model_family",
    "infer_mode_s_auth",
    "smart_update_model",
]
