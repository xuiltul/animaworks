from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Test for priming layer (Phase 1)."""

import tempfile
from pathlib import Path

import pytest

from core.memory.priming import PrimingEngine, format_priming_section
from core.time_utils import today_local


@pytest.fixture
def temp_anima_dir():
    """Create a temporary anima directory with sample memory files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        anima_dir = Path(tmpdir) / "animas" / "test_anima"
        anima_dir.mkdir(parents=True)

        # Create memory directories
        (anima_dir / "episodes").mkdir()
        (anima_dir / "knowledge").mkdir()
        (anima_dir / "skills").mkdir()

        # Create sample episode file (today)
        today_episode = anima_dir / "episodes" / f"{today_local().isoformat()}.md"
        today_episode.write_text(
            f"# {today_local().isoformat()} 行動ログ\n\n"
            "## 09:00 — 朝のタスク確認\n\n"
            "**相手**: システム\n"
            "**トピック**: タスク管理\n"
            "**要点**:\n"
            "- 今日のタスクを確認した\n"
            "- 3件の未完了タスクがある\n\n"
            "## 10:30 — 山田さんとのミーティング\n\n"
            "**相手**: 山田\n"
            "**トピック**: プロジェクト進捗\n"
            "**要点**:\n"
            "- プライミングレイヤーの実装について議論\n"
            "- Phase 1を優先することで合意\n",
            encoding="utf-8",
        )

        # Create sample knowledge file
        knowledge_file = anima_dir / "knowledge" / "priming-layer.md"
        knowledge_file.write_text(
            "# プライミングレイヤー\n\n"
            "自動想起メカニズムを実装する。\n"
            "Dense Vectorベースの意味検索を使用する。\n"
            "ChromaDBとmultilingual-e5-smallで実装。\n",
            encoding="utf-8",
        )

        # Create sample skill file with YAML frontmatter (directory structure)
        (anima_dir / "skills" / "web_search").mkdir(parents=True, exist_ok=True)
        skill_file = anima_dir / "skills" / "web_search" / "SKILL.md"
        skill_file.write_text(
            "---\n"
            'description: "「web search」「web検索」を実行して情報を収集する"\n'
            "---\n\n"
            "# Web検索スキル\n\n"
            "## 概要\n"
            "Web検索を実行して情報を収集する\n",
            encoding="utf-8",
        )

        yield anima_dir


@pytest.fixture
def temp_shared_dir():
    """Create a temporary shared directory with user profiles."""
    with tempfile.TemporaryDirectory() as tmpdir:
        shared_dir = Path(tmpdir) / "shared"
        users_dir = shared_dir / "users"
        users_dir.mkdir(parents=True)

        # Create sample user profile
        yamada_dir = users_dir / "山田"
        yamada_dir.mkdir()
        (yamada_dir / "index.md").write_text(
            "# 山田さんのプロファイル\n\n"
            "## 基本情報\n"
            "- プロジェクトマネージャー\n"
            "- 技術的な詳細を好む\n\n"
            "## 重要な好み・傾向\n"
            "- 簡潔な報告を好む\n"
            "- Slack での連絡を希望\n",
            encoding="utf-8",
        )

        yield shared_dir


@pytest.mark.asyncio
async def test_priming_chat_loads_sender_profile(temp_anima_dir, temp_shared_dir):
    """Human chat loads the sender profile; no semantic recall is attached."""
    engine = PrimingEngine(temp_anima_dir)

    from unittest.mock import patch

    with patch("core.paths.get_shared_dir", return_value=temp_shared_dir):
        result = await engine.prime_memories(sender_name="山田", channel="chat")

    assert "山田さんのプロファイル" in result.sender_profile
    assert "Slack" in result.sender_profile
    assert 0 < result.estimated_tokens() < 2500
    assert not hasattr(result, "recent_activity")
    assert not hasattr(result, "related_knowledge")


@pytest.mark.asyncio
async def test_priming_background_triggers_skip_sender_profile(temp_anima_dir, temp_shared_dir):
    engine = PrimingEngine(temp_anima_dir)

    from unittest.mock import patch

    with patch("core.paths.get_shared_dir", return_value=temp_shared_dir):
        for channel in ("heartbeat", "inbox", "cron", "task"):
            result = await engine.prime_memories(sender_name="山田", channel=channel)
            assert not result.sender_profile


@pytest.mark.asyncio
async def test_priming_empty_result(temp_anima_dir, temp_shared_dir):
    """Unknown sender with nothing pending primes nothing."""
    engine = PrimingEngine(temp_anima_dir)

    result = await engine.prime_memories(sender_name="unknown_user", channel="heartbeat")

    assert not result.sender_profile
    assert result.is_empty()


def test_format_priming_section():
    """Test priming result formatting."""
    from core.memory.priming import PrimingResult

    result = PrimingResult(sender_profile="テストユーザーのプロファイル", pending_tasks="- [t1] task")

    formatted = format_priming_section(result, sender_name="テストユーザー")

    assert "あなたが思い出していること" in formatted
    assert "テストユーザー について" in formatted
    assert "テストユーザーのプロファイル" in formatted
    assert "task" in formatted
