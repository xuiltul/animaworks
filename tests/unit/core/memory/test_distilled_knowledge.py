"""Unit tests for DK cleanup."""
# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
from pathlib import Path

import pytest


@pytest.fixture
def anima_dir(tmp_path):
    """Create a minimal anima directory with knowledge and procedures."""
    ad = tmp_path / "animas" / "test-anima"
    for sub in ("knowledge", "procedures", "skills", "episodes", "state"):
        (ad / sub).mkdir(parents=True)
    (ad / "state" / "current_state.md").write_text("status: idle\n")
    (ad / "IDENTITY.md").write_text("# Test\n")
    return ad


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Set up isolated data dir."""
    from core.config import invalidate_cache
    from core.paths import _prompt_cache

    d = tmp_path / ".animaworks"
    d.mkdir()
    (d / "animas").mkdir()
    (d / "company").mkdir()
    (d / "company" / "vision.md").write_text("# Vision\n")
    (d / "common_skills").mkdir()
    (d / "common_knowledge").mkdir()
    (d / "shared" / "users").mkdir(parents=True)

    import json

    config = {
        "version": 1,
        "system": {"mode": "server", "log_level": "DEBUG"},
        "credentials": {"anthropic": {"api_key": "", "base_url": None}},
        "anima_defaults": {
            "model": "claude-sonnet-4-6",
            "max_tokens": 1024,
            "credential": "anthropic",
            "context_threshold": 0.50,
            "conversation_history_threshold": 0.30,
        },
        "animas": {
            "test-anima": {"model": "claude-sonnet-4-6"},
        },
    }
    (d / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False),
    )

    monkeypatch.setenv("ANIMAWORKS_DATA_DIR", str(d))

    invalidate_cache()
    _prompt_cache.clear()
    yield d
    invalidate_cache()
    _prompt_cache.clear()


def _write_procedure(anima_dir: Path, name: str, body: str, confidence: float = 0.5):
    """Write a procedure file with frontmatter."""
    content = f"---\ndescription: {name}\nconfidence: {confidence}\n---\n\n{body}"
    (anima_dir / "procedures" / f"{name}.md").write_text(content, encoding="utf-8")


class TestDistilledKnowledgeApisRemoved:
    def test_memory_manager_no_longer_exposes_dk_collectors(self, anima_dir, data_dir):
        from core.memory.manager import MemoryManager

        memory = MemoryManager(anima_dir)

        assert not hasattr(memory, "collect_distilled_knowledge")
        assert not hasattr(memory, "collect_distilled_knowledge_separated")


class TestPrimingSignature:
    def test_prime_memories_signature_has_no_overflow_files(self) -> None:
        from core.memory.priming import collect_event_context

        params = inspect.signature(collect_event_context).parameters
        assert "overflow_files" not in params
