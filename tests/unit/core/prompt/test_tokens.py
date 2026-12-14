from __future__ import annotations

from pathlib import Path

import pytest

from core.memory.priming.constants import (
    _DEFAULT_MAX_PRIMING_TOKENS,
)
from core.memory.priming.engine import PrimingEngine
from core.text.tokens import estimate_tokens, truncate_to_tokens


def test_estimate_ascii_calibration() -> None:
    assert estimate_tokens("a" * 1000) == pytest.approx(310, rel=0.05)


def test_estimate_japanese_calibration() -> None:
    assert estimate_tokens("あ漢" * 500) == pytest.approx(1140, rel=0.05)


def test_truncate_mixed_text_keeps_complete_head_lines() -> None:
    first = "日本語の一行目です。\n"
    second = "ASCII second line.\n"
    third = "混在 third line です。\n"
    fourth = "末尾の行"
    budget = estimate_tokens(first + second + "...")

    result = truncate_to_tokens(first + second + third + fourth, budget)

    assert result == first + second + "..."
    assert estimate_tokens(result) <= budget


def test_truncate_tail_preserves_last_lines() -> None:
    first = "先頭の行\n"
    second = "middle line\n"
    third = "末尾から二行目\n"
    fourth = "最後の行"
    budget = estimate_tokens("..." + third + fourth)

    result = truncate_to_tokens(first + second + third + fourth, budget, keep="tail")

    assert result == "..." + third + fourth
    assert result.endswith(fourth)
    assert estimate_tokens(result) <= budget


def test_single_line_is_cut_by_character() -> None:
    result = truncate_to_tokens("日本語" * 100, 20)

    assert result.endswith("...")
    assert estimate_tokens(result) <= 20


def test_empty_text_estimates_zero() -> None:
    assert estimate_tokens("") == 0
    assert truncate_to_tokens("", 100) == ""


@pytest.mark.asyncio
async def test_prime_memories_keeps_japanese_channels_within_token_budgets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    anima_dir = tmp_path / "animas" / "mei"
    (anima_dir / "state").mkdir(parents=True)
    engine = PrimingEngine(anima_dir)

    async def empty(*args, **kwargs):
        return ""

    async def tasks(*args, **kwargs):
        return "タスクの説明です。\n" * 400

    monkeypatch.setattr(engine, "_channel_e_pending_tasks", tasks)
    monkeypatch.setattr(engine, "_collect_recent_outbound", empty)
    monkeypatch.setattr(engine, "_collect_pending_human_notifications", empty)

    result = await engine.prime_memories(channel="heartbeat")

    assert result.pending_tasks
    assert estimate_tokens(result.pending_tasks) <= _DEFAULT_MAX_PRIMING_TOKENS
