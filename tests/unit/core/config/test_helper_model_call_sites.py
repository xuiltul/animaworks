from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from core.config.helper_models import ResolvedHelperModel
from core.config.schemas import HelperModelFallback


def _resolved(role: str, model: str = "openai/helper") -> ResolvedHelperModel:
    return ResolvedHelperModel(
        model=model,
        credential="openai",
        fallbacks=[HelperModelFallback(model="openai/fallback", credential="gpu40-direct")],
        allow_agent_sdk_fallback=False,
        max_output_tokens=321,
        source=f"config.helper_models.{role}",
    )


@pytest.mark.asyncio
async def test_helper_one_shot_uses_resolved_fallbacks_and_policy() -> None:
    from core.llm.helper_completion import one_shot_helper_completion

    helper = _resolved("episode_summary")
    completion = AsyncMock(side_effect=[None, "fallback response"])
    with (
        patch("core.llm.helper_completion.resolve_helper_model", return_value=helper) as resolver,
        patch("core.llm.oneshot.one_shot_completion", completion),
    ):
        result = await one_shot_helper_completion("prompt", role="episode_summary", max_tokens=2048)

    assert result == "fallback response"
    resolver.assert_called_once_with("episode_summary", None)
    assert [call.kwargs["model"] for call in completion.await_args_list] == [helper.model, "openai/fallback"]
    assert all(call.kwargs["max_tokens"] == 321 for call in completion.await_args_list)
    assert all(call.kwargs["allow_agent_sdk_fallback"] is False for call in completion.await_args_list)
    assert completion.await_args_list[1].kwargs["credential"] == "gpu40-direct"


@pytest.mark.asyncio
async def test_conversation_helpers_share_the_episode_role(tmp_path: Path) -> None:
    from core.memory.conversation.compression import _call_compression_llm, _call_llm

    completion = AsyncMock(return_value="summary")
    with patch("core.llm.helper_completion.one_shot_helper_completion", completion):
        assert await _call_llm("system", "session", anima_dir=tmp_path / "mei") == "summary"
        assert await _call_compression_llm("old", "new", anima_dir=tmp_path / "mei") == "summary"

    assert completion.await_args_list[0].kwargs["role"] == "episode_summary"
    assert completion.await_args_list[1].kwargs["role"] == "episode_summary"
    assert all(call.kwargs["anima_dir"] == tmp_path / "mei" for call in completion.await_args_list)


@pytest.mark.asyncio
async def test_asset_summary_uses_helper_registry(tmp_path: Path) -> None:
    from core.anima.asset_reconciler import _synthesize_prompt_via_llm

    helper = _resolved("asset_reconcile")
    completion = AsyncMock(return_value="asset prompt")
    with (
        patch("core.config.helper_models.resolve_helper_model", return_value=helper) as resolver,
        patch("core.llm.helper_completion.one_shot_helper_completion", completion),
        patch("core.anima.asset_reconciler.load_prompt", return_value="system prompt"),
    ):
        assert await _synthesize_prompt_via_llm(tmp_path / "mei", "identity") == "asset prompt"

    resolver.assert_called_once_with("asset_reconcile", tmp_path / "mei")
    assert completion.await_args.kwargs["role"] == "asset_reconcile"
