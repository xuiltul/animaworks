"""harness_profile: per-model lean/full switch resolved from models.json."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.agent.priming import SystemPromptContext
from core.config.model_mode import resolve_harness_profile
from core.execution.base import BaseExecutor, ExecutionResult
from core.prompt.builder import BuildResult
from core.schemas import ModelConfig
from tests.unit.core.test_agent import _make_agent

_TEMPLATE_MODELS = Path(__file__).resolve().parents[4] / "templates" / "_shared" / "config_defaults" / "models.json"


def _template_table() -> dict[str, dict]:
    return json.loads(_TEMPLATE_MODELS.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-opus-5-5", "lean"),
        ("claude-sonnet-5-5", "lean"),
        ("claude-opus-9-9", "lean"),
        ("codex/gpt-6.1-sol", "lean"),
        ("codex/gpt-6-luna", "lean"),
        ("c:codex/gpt-6.1-sol", "lean"),
        ("codex/gpt-5.4", "full"),
        ("openai/deepseek-v4.1-flash-1017", "full"),
        ("grok/grok-4.7", "full"),
        ("gemini/gemini-3-pro", "full"),
        ("", "full"),
        (None, "full"),
    ],
)
def test_template_models_json_profiles(model: str | None, expected: str) -> None:
    with patch("core.config.model_mode._load_models_json", return_value=_template_table()):
        assert resolve_harness_profile(model) == expected


def test_absent_or_unknown_value_is_full() -> None:
    table = {"x/*": {"mode": "A"}, "y/*": {"mode": "A", "harness_profile": "tiny"}}
    with patch("core.config.model_mode._load_models_json", return_value=table):
        assert resolve_harness_profile("x/model") == "full"
        assert resolve_harness_profile("y/model") == "full"
        assert resolve_harness_profile("z/model") == "full"


def test_resolver_never_raises() -> None:
    with patch("core.config.model_mode._match_models_json", side_effect=RuntimeError("boom")):
        assert resolve_harness_profile("claude-opus-5-5") == "full"


def test_compose_system_prompt_passes_profile() -> None:
    from core.agent.priming import PrimingMixin

    host = PrimingMixin()
    host.memory = MagicMock()
    host._tool_registry = []
    host._personal_tools = {}
    host._get_retriever = MagicMock(return_value=None)
    context = SystemPromptContext(
        priming_section="",
        execution_mode="s",
        message="m",
        trigger="heartbeat",
        context_window=200_000,
        harness_profile="lean",
    )
    with patch("core.agent.priming.build_system_prompt", return_value=BuildResult("p", "lean")) as build:
        result = host._compose_system_prompt(context)
    assert build.call_args.kwargs["harness_profile"] == "lean"
    assert result.harness_profile == "lean"


class _SequenceExecutor(BaseExecutor):
    def __init__(self, anima_dir: Path, config: ModelConfig, result: ExecutionResult) -> None:
        self._anima_dir = anima_dir
        self._model_config = config
        self.result = result

    def _load_hb_soft_timeout(self) -> int:
        return 0

    async def execute(self, **kwargs) -> ExecutionResult:
        return self.result


async def test_fallback_cycle_rebuilds_with_fallback_profile(tmp_path: Path) -> None:
    """A lean primary that falls back to a full model rebuilds the prompt as full."""
    anima_dir = tmp_path / "anima"
    anima_dir.mkdir()
    primary_config = ModelConfig(
        model="claude-opus-5-5",
        resolved_mode="D",
        fallback_models=["a:openai/deepseek-v4.1-flash-1017"],
    )
    agent = _make_agent(anima_dir, model=primary_config.model, resolved_mode="D")
    agent.model_config = primary_config
    agent._run_priming = AsyncMock(return_value=("", ""))
    agent._preflight_size_check = AsyncMock(return_value=("system", "prompt"))
    agent._load_context_window_overrides = lambda: {}
    agent._fit_prompt_to_context_window = lambda system_prompt, prompt, *_args, **_kwargs: system_prompt
    agent._executor = _SequenceExecutor(
        anima_dir,
        primary_config,
        ExecutionResult(text="rate limited", error=True, reason="rate_limit"),
    )
    fallback_config = ModelConfig(model="openai/deepseek-v4.1-flash-1017", resolved_mode="A")
    agent._create_executor = MagicMock(
        return_value=_SequenceExecutor(anima_dir, fallback_config, ExecutionResult(text="fallback worked"))
    )
    profiles: list[str] = []

    def _build(*_args, **kwargs):
        profiles.append(kwargs.get("harness_profile", "missing"))
        return BuildResult(system_prompt="system", harness_profile=kwargs.get("harness_profile", "full"))

    with (
        patch("core.config.model_mode._load_models_json", return_value=_template_table()),
        patch("core.agent.priming.build_system_prompt", side_effect=_build),
        patch("core.agent.cycle._save_prompt_log"),
        patch("core.agent.cycle._save_prompt_log_end"),
        patch("core.agent.cycle._log_session_token_usage"),
        patch("core.execution.fallback_activity.preflight_fallback_config", return_value=primary_config),
        patch("core.execution.fallback_activity.runtime_fallback_config", return_value=fallback_config),
    ):
        result = await agent.run_cycle("prompt", trigger="heartbeat")

    assert result.summary == "fallback worked"
    assert profiles[0] == "lean"
    assert profiles[-1] == "full"
