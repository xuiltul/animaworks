# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
"""E2E tests for the S-mode memory encoding gap fix.

Verifies the complete pipelines:
1. S mode conversation -> compression -> compressed_summary
3. B mode regression (conversation still works)

"""

from __future__ import annotations

import json

import pytest

from core.memory.conversation.memory import ConversationMemory, ConversationTurn
from core.schemas import ModelConfig
from tests.helpers.mocks import (
    make_litellm_response,
    patch_anthropic_compression,
    patch_litellm,
)

pytestmark = pytest.mark.e2e


# ── Test 1: S mode conversation -> compression -> summary ──────────


@pytest.mark.asyncio
class TestSModeConversationToCompressionPipeline:
    """Full pipeline: S mode message -> conversation.json turns ->
    compression -> compressed_summary updated.
    """

    async def test_s_mode_conversation_to_compression_pipeline(
        self,
        make_anima,
        data_dir,
    ):
        """S mode (claude-sonnet-*) conversation turns accumulate, trigger
        compression, and produce a compressed_summary in conversation.json.

        Pipeline:
        1. Create anima with S-mode model
        2. Populate conversation.json with 20+ turns (simulating Fix 1)
        3. Trigger compression via ConversationMemory
        4. Verify compressed_summary is populated and turns are reduced
        """
        anima_dir = make_anima(
            name="s-conv-compress",
            model="claude-sonnet-4-6",
            conversation_history_threshold=0.001,  # Very low to trigger compression
        )

        model_config = ModelConfig(
            model="claude-sonnet-4-6",
            conversation_history_threshold=0.001,
        )
        conv_mem = ConversationMemory(anima_dir, model_config)

        # Simulate Fix 1: S mode now saves turns to conversation.json.
        # Pre-populate with realistic conversation turns.
        state = conv_mem.load()
        for i in range(25):
            role = "human" if i % 2 == 0 else "assistant"
            if role == "human":
                content = f"Turn {i}: ユーザーからの質問 — Slack連携の設定方法を教えてください。返信不要の場合は省略してOKです。"
            else:
                content = (
                    f"Turn {i}: Slack連携の設定手順を説明します。"
                    f"config.jsonのexternal_messaging.slackセクションを編集し、"
                    f"Bot tokenを設定してください。" + "詳細は..." * 50
                )
            state.turns.append(ConversationTurn(role=role, content=content))
        conv_mem.save()

        # Verify the turns were saved to disk
        conv_path = anima_dir / "state" / "conversation.json"
        assert conv_path.exists(), "conversation.json should exist after save"
        raw = json.loads(conv_path.read_text(encoding="utf-8"))
        assert len(raw["turns"]) == 25, "All 25 turns should be persisted"

        # Verify compression is needed
        assert conv_mem.needs_compression(), "With 25 turns and threshold=0.001, compression should be triggered"

        # Mock the LLM compression call and trigger compression
        summary_text = (
            "### Slack連携設定\n\n"
            "ユーザーがSlack連携の設定方法を質問。config.jsonの"
            "external_messaging.slackセクションの編集手順を説明。"
            "Bot tokenの設定が必要。返信不要の場合は省略可。\n\n"
            "### 追加情報\n\n"
            "25ターンにわたる会話で、設定の詳細を段階的に説明した。"
        )
        with patch_anthropic_compression(summary_text=summary_text):
            compressed = await conv_mem.compress_if_needed()

        assert compressed is True, "Compression should have been performed"

        # Reload from disk to verify persistence
        fresh_conv = ConversationMemory(anima_dir, model_config)
        fresh_state = fresh_conv.load()

        assert fresh_state.compressed_summary, "compressed_summary should be populated after compression"
        assert "Slack連携" in fresh_state.compressed_summary, "Summary should contain key topics from the conversation"
        assert fresh_state.compressed_turn_count > 0, (
            "compressed_turn_count should reflect the number of compressed turns"
        )
        assert len(fresh_state.turns) < 25, "Remaining turns should be fewer than original 25"

    async def test_incremental_compression_preserves_summary(
        self,
        make_anima,
        data_dir,
    ):
        """When compression runs again on new turns, the existing
        compressed_summary is passed to the LLM for merging.
        """
        anima_dir = make_anima(
            name="s-incr-compress",
            model="claude-sonnet-4-6",
            conversation_history_threshold=0.001,
        )

        model_config = ModelConfig(
            model="claude-sonnet-4-6",
            conversation_history_threshold=0.001,
        )
        conv_mem = ConversationMemory(anima_dir, model_config)

        # Set up initial compressed state
        state = conv_mem.load()
        state.compressed_summary = "前回の要約: Slack設定について議論。"
        state.compressed_turn_count = 10

        # Add new turns to trigger another compression
        for i in range(20):
            role = "human" if i % 2 == 0 else "assistant"
            state.turns.append(
                ConversationTurn(
                    role=role,
                    content=f"Turn {i}: 追加の会話内容。" + "x" * 300,
                )
            )
        conv_mem.save()

        merged_summary = "前回の要約を含む統合サマリー: Slack設定と追加の議論を統合しました。"
        with patch_anthropic_compression(summary_text=merged_summary):
            compressed = await conv_mem.compress_if_needed()

        assert compressed is True
        fresh = ConversationMemory(anima_dir, model_config)
        state = fresh.load()
        assert "統合" in state.compressed_summary, "Summary should reflect merged content"
        assert state.compressed_turn_count > 10, "Turn count should include both old and new compressed turns"


@pytest.mark.asyncio
class TestBModeConversationRegression:
    """Regression test: B mode conversation still saves turns correctly."""

    async def test_b_mode_conversation_turns_saved(self, make_digital_anima):
        """B mode (ollama/*) process_message saves conversation turns.

        This verifies no regression: Mode B always saved turns,
        and it should continue to do so after the S-mode fix.
        """
        dp = make_digital_anima(
            name="b-regression",
            model="ollama/gemma3:27b",
            execution_mode="assisted",
        )

        main_resp = make_litellm_response(
            content="B mode response: 了解しました。タスクを実行します。",
        )

        # Multiple components may call litellm; provide enough main responses
        with patch_litellm(main_resp, main_resp, main_resp, main_resp, main_resp):
            await dp.process_message(
                "テストメッセージ",
                from_person="human",
            )

        # Verify conversation.json has turns
        conv_path = dp.anima_dir / "state" / "conversation.json"
        assert conv_path.exists(), "conversation.json should exist after B mode message"

        data = json.loads(conv_path.read_text(encoding="utf-8"))
        turns = data.get("turns", [])

        assert len(turns) >= 2, "Should have at least 2 turns (human + assistant)"
        assert turns[0]["role"] == "human", "First turn should be human"
        assert turns[1]["role"] == "assistant", "Second turn should be assistant"
        assert "テストメッセージ" in turns[0]["content"], "Human turn should contain the original message"
        assert "B mode response" in turns[1]["content"], "Assistant turn should contain the LLM response"

    async def test_b_mode_multiple_messages_accumulate(self, make_digital_anima):
        """Multiple B mode messages accumulate turns in conversation.json."""
        dp = make_digital_anima(
            name="b-multi-msg",
            model="ollama/gemma3:27b",
            execution_mode="assisted",
        )

        for i in range(3):
            main_resp = make_litellm_response(
                content=f"Response {i}: 回答します。",
            )

            with patch_litellm(main_resp):
                await dp.process_message(
                    f"Message {i}",
                    from_person="human",
                )

        conv_path = dp.anima_dir / "state" / "conversation.json"
        data = json.loads(conv_path.read_text(encoding="utf-8"))
        turns = data.get("turns", [])

        # 3 messages * 2 turns each = 6 turns
        assert len(turns) == 6, f"Expected 6 turns (3 human + 3 assistant), got {len(turns)}"
