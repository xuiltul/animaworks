from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.config.schemas import (
    ConsolidationConfig,
    PrimingConfig,
    RAGConfig,
)
from core.memory.maintenance.consolidation import ConsolidationEngine
from core.memory.priming.policy import resolve_priming_policy


def test_priming_policy_uses_global_token_budget_only():
    config = SimpleNamespace(priming=PrimingConfig(max_tokens=1500))
    with patch("core.config.load_config", return_value=config):
        policy = resolve_priming_policy()
    assert policy.max_tokens == 1500
    assert not hasattr(policy, "profile")


def test_priming_config_has_no_automatic_recall_settings():
    config = PrimingConfig()
    assert not hasattr(config, "compact_background_recall")
    assert not hasattr(config, "recent_facts_enabled")


def test_defaults_keep_storage_without_nightly_rewriters():
    config = ConsolidationConfig()
    assert config.daily_enabled and config.indexing_enabled
    assert not hasattr(config, "knowledge_mutation_enabled")
    assert not config.weekly_enabled
    for removed in (
        "knowledge_self_correction_enabled",
        "weekly_distillation_enabled",
        "skill_autolearn_enabled",
    ):
        assert not hasattr(config, removed)
    assert RAGConfig().enabled and RAGConfig().repair_enabled
    assert RAGConfig().rerank_enabled
    assert not hasattr(RAGConfig(), "facts_extraction_enabled")


def test_episode_checkpoint_processes_only_new_inputs_and_preserves_source(tmp_path: Path):
    engine = ConsolidationEngine(tmp_path, "fixture")
    day = date(2026, 9, 7)
    raw = tmp_path / "activity_log" / "2026-09-07.jsonl"
    raw.parent.mkdir()
    raw.write_text("original evidence")
    assert engine.unprocessed_activity_chunks(day, ["a", "b"]) == ["a", "b"]
    engine.write_consolidated_episode(day, "episode for a")
    engine.record_consolidated_chunks(day, ["a"])
    restarted = ConsolidationEngine(tmp_path, "fixture")
    assert restarted.unprocessed_activity_chunks(day, ["a", "b"]) == ["b"]
    assert restarted.unprocessed_activity_chunks(date(2026, 9, 8), ["a"]) == ["a"]
    assert raw.read_text() == "original evidence"


@pytest.mark.asyncio
async def test_daily_default_finishes_after_episode_without_tool_loop(tmp_path: Path):
    from core.anima.lifecycle import LifecycleMixin
    from core.config.models import AnimaWorksConfig

    anima = SimpleNamespace(name="fixture", anima_dir=tmp_path)
    engine = ConsolidationEngine(tmp_path, "fixture")
    engine.collect_activity_chunks = MagicMock(return_value=[])
    engine._collect_recent_episodes = MagicMock(side_effect=AssertionError("No whole-library mutation scan"))
    with patch("core.config.load_config", return_value=AnimaWorksConfig()):
        result = await LifecycleMixin._run_daily_consolidation(anima, engine)
    assert result.action == "skipped"
    engine._collect_recent_episodes.assert_not_called()


def test_curator_proposal_cannot_change_access_or_remove_vectors(tmp_path: Path):
    from core.skills.curator import SkillCurator
    from core.skills.models import SkillLifecycleState

    curator = SkillCurator(tmp_path)
    with patch.object(curator, "_purge_personal_skill_vectors") as purge:
        event = curator.propose_state_change("policy", "archived", reason="review suggestion")
    assert event.event_type == "state_change_proposed"
    assert curator.replay_state().state_for("policy") == SkillLifecycleState.active
    purge.assert_not_called()
    assert curator.generate_report([])["pending_proposals"][0]["skill_name"] == "policy"


@pytest.mark.asyncio
async def test_daily_repeat_has_zero_generation_calls(tmp_path: Path):
    from core.anima.lifecycle import LifecycleMixin
    from core.config.models import AnimaWorksConfig, ConsolidationConfig
    from core.schemas import ModelConfig

    anima = SimpleNamespace(name="fixture", anima_dir=tmp_path, memory=MagicMock())
    anima.memory.read_model_config.return_value = ModelConfig(model="chat-model")
    engine = ConsolidationEngine(tmp_path, "fixture")
    engine.collect_activity_chunks = MagicMock(return_value=["new activity"])

    async def fake_one_shot(_prompt: str, **kwargs) -> str:
        if kwargs.get("structured_output"):
            return '{"entities": []}'
        return "## 12:00 — Work\nEvidence"

    with (
        patch(
            "core.config.load_config",
            return_value=AnimaWorksConfig(
                consolidation=ConsolidationConfig(episode_summary_backfill_days=1),
            ),
        ),
        patch(
            "core.llm.oneshot.one_shot_completion",
            new_callable=AsyncMock,
            side_effect=fake_one_shot,
        ) as llm,
    ):
        first = await LifecycleMixin._run_daily_consolidation(anima, engine)
        second = await LifecycleMixin._run_daily_consolidation(anima, engine)
    assert first.action == "completed"
    assert second.action == "skipped"
    generation_calls = [call for call in llm.await_args_list if not call.kwargs.get("structured_output")]
    assert len(generation_calls) == 1
