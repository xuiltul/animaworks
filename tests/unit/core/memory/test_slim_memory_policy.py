from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


from core.config.schemas import (
    ConsolidationConfig,
    PrimingConfig,
)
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
    assert not hasattr(config, "daily_enabled")
    assert not hasattr(config, "knowledge_mutation_enabled")
    assert not hasattr(config, "weekly_enabled")
    for removed in (
        "knowledge_self_correction_enabled",
        "weekly_distillation_enabled",
        "skill_autolearn_enabled",
    ):
        assert not hasattr(config, removed)


def test_curator_proposal_cannot_change_access(tmp_path: Path):
    from core.skills.curator import SkillCurator
    from core.skills.models import SkillLifecycleState

    curator = SkillCurator(tmp_path)
    event = curator.propose_state_change("policy", "archived", reason="review suggestion")
    assert event.event_type == "state_change_proposed"
    assert curator.replay_state().state_for("policy") == SkillLifecycleState.active
    assert curator.generate_report([])["pending_proposals"][0]["skill_name"] == "policy"


async def test_legacy_background_job_cannot_restart_memory_rewriting():
    import pytest
    from core.runtime.task_runner import execute_background_contract

    with pytest.raises(ValueError, match="unknown background kind"):
        await execute_background_contract(SimpleNamespace(), kind="consolidation", payload={"project": "old"})


def test_old_config_keeps_shared_model_but_drops_episode_job_options():
    old = ConsolidationConfig.model_validate({"llm_model": "custom", "episode_summary_backfill_days": 7})
    assert old.llm_model == "custom"
    assert not any(key.startswith("episode_summary_") for key in old.model_dump())
