from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.


"""Unit tests for model-name consolidation (hardcoded defaults → config fallback).

Verifies that all functions changed in the model-name consolidation refactor:
  - Fall back to ``get_consolidation_llm_kwargs()["model"]`` when called with the
    default empty-string model parameter.
  - Honour an explicit model string when one is provided.
  - ``ContextTracker`` falls back to ``AnimaDefaults().model``.

These are *unit* tests — all external dependencies (litellm, ChromaDB,
sentence-transformers, NLI models) are mocked.
"""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

# ── Expected config defaults ─────────────────────────────────────
from core.config import load_config as _load_config
from core.config.schemas import DEFAULT_CONSOLIDATION_MODEL

_cfg = _load_config()
EXPECTED_CONSOLIDATION_MODEL = _cfg.consolidation.llm_model
EXPECTED_ANIMA_DEFAULT_MODEL = "claude-sonnet-5-5"
_CODE_DEFAULT_CONSOLIDATION_MODEL = DEFAULT_CONSOLIDATION_MODEL
_LITELLM_TEST_CONSOLIDATION_MODEL = "google/gemini-2.5-pro"


# ── Fixtures ─────────────────────────────────────────────────────


@pytest.fixture
def temp_anima_dir(tmp_path: Path) -> Path:
    """Create a minimal anima directory structure for unit tests."""
    anima_dir = tmp_path / "test_anima"
    for subdir in (
        "episodes",
        "knowledge",
        "procedures",
        "activity_log",
        "state",
        "shortterm",
    ):
        (anima_dir / subdir).mkdir(parents=True)
    return anima_dir


def _make_mock_llm_response(text: str = "mock response") -> MagicMock:
    """Build a minimal mock for ``litellm.acompletion`` return value."""
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = text
    return mock_response


# ── Helper: assert model passed to litellm.acompletion ───────────


def _assert_model_in_acompletion(mock_llm: AsyncMock, expected_model: str) -> None:
    """Assert that the *first* call to acompletion used ``expected_model``."""
    assert mock_llm.await_count >= 1, "litellm.acompletion was never called"
    call_kwargs = mock_llm.call_args_list[0].kwargs
    assert call_kwargs["model"] == expected_model, f"Expected model={expected_model!r}, got {call_kwargs['model']!r}"


def _current_consolidation_helper_model() -> str:
    from core.llm.oneshot import get_consolidation_llm_kwargs

    return str(get_consolidation_llm_kwargs()["model"])


# ══════════════════════════════════════════════════════════════════
# Phase 1: Memory subsystem — 12 function defaults
# ══════════════════════════════════════════════════════════════════


# ── 1. consolidation.py ──────────────────────────────────────────
# NOTE: TestConsolidationEngineModelDefault was removed.
# The methods it tested (daily_consolidate, weekly_integrate, _compress_old_episodes)
# were deleted in the consolidation refactor. Consolidation is now Anima-driven
# via run_consolidation() with tool-call loops.


# ══════════════════════════════════════════════════════════════════
# Phase 2: ContextTracker default model
# ══════════════════════════════════════════════════════════════════


class TestContextTrackerModelDefault:
    """ContextTracker.__post_init__ falls back to AnimaDefaults().model."""

    def test_context_tracker_default_model(self):
        """ContextTracker() with no args has model == AnimaDefaults().model."""
        from core.prompt.context import ContextTracker

        tracker = ContextTracker()
        assert tracker.model == EXPECTED_ANIMA_DEFAULT_MODEL

    def test_context_tracker_explicit_model(self):
        """ContextTracker(model='gpt-4o') uses that model."""
        from core.prompt.context import ContextTracker

        tracker = ContextTracker(model="gpt-4o")
        assert tracker.model == "gpt-4o"

    def test_context_tracker_empty_string_resolves(self):
        """ContextTracker(model='') resolves via __post_init__ to default."""
        from core.prompt.context import ContextTracker

        tracker = ContextTracker(model="")
        assert tracker.model == EXPECTED_ANIMA_DEFAULT_MODEL

    def test_context_tracker_context_window_after_default(self):
        """Default model should resolve to a known context window size."""
        from core.prompt.context import ContextTracker, resolve_context_window

        tracker = ContextTracker()
        assert tracker.context_window == resolve_context_window(tracker.model)


# ══════════════════════════════════════════════════════════════════
# Config defaults sanity checks
# ══════════════════════════════════════════════════════════════════


class TestConfigDefaults:
    """Verify that config model defaults are the expected values."""

    def test_consolidation_config_llm_model(self):
        """ConsolidationConfig().llm_model is the expected code default."""
        from core.config.models import ConsolidationConfig

        cfg = ConsolidationConfig()
        assert cfg.llm_model == _CODE_DEFAULT_CONSOLIDATION_MODEL

    def test_anima_defaults_model(self):
        """AnimaDefaults().model is the expected default."""
        from core.config.models import AnimaDefaults

        defaults = AnimaDefaults()
        assert defaults.model == EXPECTED_ANIMA_DEFAULT_MODEL

    def test_consolidation_model_no_provider_prefix(self):
        """ConsolidationConfig().llm_model must NOT include a provider prefix.

        The 'anthropic/' prefix routes through LiteLLM directly (Mode A),
        which fails in Max-plan environments where ANTHROPIC_API_KEY is absent.
        The bare model name routes through models.json → Mode S / Agent SDK.
        """
        from core.config.models import ConsolidationConfig

        cfg = ConsolidationConfig()
        assert "/" not in cfg.llm_model, (
            "llm_model must not include a provider prefix ('anthropic/'). "
            "Use bare model name (e.g. 'claude-sonnet-5-5') so resolve_execution_mode() "
            "routes via models.json → Mode S / Agent SDK in Max-plan environments."
        )

    def test_anima_defaults_model_no_provider_prefix(self):
        """AnimaDefaults().model does NOT include a provider prefix."""
        from core.config.models import AnimaDefaults

        defaults = AnimaDefaults()
        assert "/" not in defaults.model, "AnimaDefaults.model should not include a provider prefix"
