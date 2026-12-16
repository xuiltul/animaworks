from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest


# ── T4: allow_agent_sdk_fallback=False skips Agent SDK ──────────────────────


@pytest.mark.asyncio
async def test_one_shot_agent_sdk_fallback_skipped_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    from core import llm

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")  # LiteLLM runs only with a key
    calls: dict = {}

    async def fake_litellm_stage(prompt, **kwargs):
        calls["litellm"] = True
        return ("fallback", None)

    with (
        patch("core.llm.oneshot._litellm_stage_with_guard", side_effect=fake_litellm_stage),
        patch("core.llm.oneshot._try_agent_sdk", new_callable=AsyncMock) as mock_sdk,
        patch("core.llm.oneshot._is_codex_model", return_value=False),
        patch(
            "core.llm.oneshot._is_anthropic_model",
            return_value=True,
        ),
    ):
        result = await llm.oneshot.one_shot_completion(
            "hello",
            model="anthropic/claude-sonnet-4-6",
            allow_agent_sdk_fallback=False,
        )

    assert result is None
    assert calls.get("litellm") is True
    mock_sdk.assert_not_called()


@pytest.mark.asyncio
async def test_anthropic_temperature_zero_dropped_for_litellm(monkeypatch: pytest.MonkeyPatch) -> None:
    from core import llm

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")  # LiteLLM runs only with a key
    captured: dict = {}

    async def fake_litellm_stage(prompt, *, resolved_model, llm_kwargs, **kwargs):
        captured.update(llm_kwargs)
        return ("success", "ok")

    with (
        patch("core.llm.oneshot._litellm_stage_with_guard", side_effect=fake_litellm_stage),
        patch("core.llm.oneshot._is_codex_model", return_value=False),
    ):
        result = await llm.oneshot.one_shot_completion(
            "hello",
            model="anthropic/claude-opus-5-5",
            temperature=0.0,
            structured_output=False,
        )

    assert result == "ok"
    # temperature must be dropped so LiteLLM does not raise UnsupportedParamsError.
    assert "temperature" not in captured
    assert captured.get("drop_params") is True
