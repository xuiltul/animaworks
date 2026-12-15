"""E2E-specific fixtures for constructing AgentCore and DigitalAnima instances."""

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from core.agent.agent_core import AgentCore
from core.anima.digital_anima import DigitalAnima
from core.memory import MemoryManager
from core.messaging.messenger import Messenger


@pytest.fixture(autouse=True)
def _isolate_runtime_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Keep E2E tests that bypass ``data_dir`` away from the host runtime."""
    from core.config import invalidate_cache
    from core.paths import _prompt_cache

    monkeypatch.setenv("ANIMAWORKS_DATA_DIR", str(tmp_path / "_e2e_runtime"))
    invalidate_cache()
    _prompt_cache.clear()
    yield
    invalidate_cache()
    _prompt_cache.clear()


@pytest.fixture(autouse=True)
def _reset_llm_rate_guard_singleton(tmp_path: Path) -> None:
    """Point the process-wide LLM rate guard at a per-test temp file."""
    from core.config.schemas import LlmRateGuardConfig
    from core.llm.guard import rate_guard

    rate_guard._shared_guard = rate_guard.LlmRateGuard(
        config=LlmRateGuardConfig(),
        path=tmp_path / "_llm_rate_guard.json",
    )
    yield
    rate_guard._shared_guard = None


@pytest.fixture
def make_agent_core(data_dir: Path, make_anima):
    """Factory to create an AgentCore instance with isolated filesystem.

    Bypasses DigitalAnima to test AgentCore directly.
    """

    def _make(name: str = "test-agent", **kwargs: Any) -> AgentCore:
        anima_dir = make_anima(name, **kwargs)
        memory = MemoryManager(anima_dir)
        model_config = memory.read_model_config()
        messenger = Messenger(data_dir / "shared", name)
        return AgentCore(anima_dir, memory, model_config, messenger)

    return _make


@pytest.fixture
def make_digital_anima(data_dir: Path, make_anima):
    """Factory to create a DigitalAnima instance with isolated filesystem."""

    def _make(name: str = "test-anima", **kwargs: Any) -> DigitalAnima:
        anima_dir = make_anima(name, **kwargs)
        shared_dir = data_dir / "shared"
        return DigitalAnima(anima_dir, shared_dir)

    return _make
