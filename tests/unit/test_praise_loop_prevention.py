from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for praise-loop prevention behavior.

Acknowledgements and thanks should not elicit another reply, while the
one-message-per-recipient run guard remains as a final safety net.
"""

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

if TYPE_CHECKING:
    from core.tooling.handler import ToolHandler


# ── Test 1: praise-loop safeguards ──────────────────────────────


@pytest.mark.unit
class TestPraiseLoopPrevention:
    def test_reply_rule_lives_once_in_behavior_rules(self) -> None:
        """The always-injected behavior rules carry the one reply rule, in positive form."""
        prompts = Path(__file__).resolve().parents[2] / "templates/ja/prompts"
        rule = "返信は新しい情報か依頼があるときに送る。"
        assert rule in (prompts / "behavior_rules.md").read_text(encoding="utf-8")
        for name in ("inbox_message.md", "communication_rules.md"):
            text = (prompts / name).read_text(encoding="utf-8")
            assert rule not in text
            assert "感謝" not in text

    def test_depth_observation_never_discards_a_message(self, tmp_path: Path, caplog) -> None:
        from core.activity.logger import ActivityLogger
        from core.messaging.messenger import Messenger

        shared_dir = tmp_path / "shared"
        sender_dir = tmp_path / "animas" / "alice"
        (tmp_path / "animas" / "bob").mkdir(parents=True)
        (sender_dir / "activity_log").mkdir(parents=True)
        activity = ActivityLogger(sender_dir)
        for _ in range(6):
            activity.log("message_sent", content="Earlier update", to_person="bob", meta={"from_type": "anima"})

        messenger = Messenger(shared_dir, "alice")
        with caplog.at_level(logging.INFO, logger="animaworks.messenger"):
            message = messenger.send("bob", "Thanks for the update", msg_type="board_mention")

        assert message.type == "board_mention"
        inbox_files = list((shared_dir / "inbox" / "bob").glob("*.json"))
        assert len(inbox_files) == 1
        assert json.loads(inbox_files[0].read_text(encoding="utf-8"))["content"] == "Thanks for the update"
        assert "MESSAGE DEPTH OBSERVED" in caplog.text

    def test_second_dm_to_same_recipient_in_one_run_is_rejected(self, tmp_path: Path) -> None:
        from core.config.models import AnimaModelConfig, AnimaWorksConfig
        from core.memory import MemoryManager
        from core.messaging.messenger import Messenger
        from core.tooling.handler import ToolHandler

        animas_dir = tmp_path / "animas"
        sender_dir = animas_dir / "alice"
        target_dir = animas_dir / "bob"
        for anima_dir in (sender_dir, target_dir):
            anima_dir.mkdir(parents=True)
            (anima_dir / "status.json").write_text("{}", encoding="utf-8")
        (sender_dir / "permissions.json").write_text(
            '{"version":1,"file_roots":["/"],"commands":{"allow_all":true,"allow":[],"deny":[]},'
            '"external_tools":{"allow_all":true},"tool_creation":{"personal":true,"shared":false}}',
            encoding="utf-8",
        )
        shared_dir = tmp_path / "shared"
        memory = MagicMock(spec=MemoryManager)
        memory.read_permissions.return_value = ""
        config = AnimaWorksConfig(
            animas={"alice": AnimaModelConfig(), "bob": AnimaModelConfig()},
        )

        with (
            patch("core.paths.get_animas_dir", return_value=animas_dir),
            patch("core.config.models.load_config", return_value=config),
        ):
            handler = ToolHandler(
                anima_dir=sender_dir,
                memory=memory,
                messenger=Messenger(shared_dir, "alice"),
                tool_registry=[],
            )
            first = handler.handle("send_message", {"to": "bob", "content": "Thanks!", "intent": "report"})
            second = handler.handle("send_message", {"to": "bob", "content": "You're welcome!", "intent": "report"})

        assert "Message sent to bob" in first
        assert "Error" in second
        inbox_files = list((shared_dir / "inbox" / "bob").glob("*.json"))
        assert len(inbox_files) == 1


# ── Test 2: centralized Board notification suppression ────────────


@pytest.mark.unit
class TestSuppressBoardFanout:
    """Verify that the handler passes notification suppression to the writer."""

    @pytest.fixture
    def anima_dir(self, tmp_path: Path) -> Path:
        d = tmp_path / "animas" / "test-anima"
        d.mkdir(parents=True)
        (d / "permissions.md").write_text("", encoding="utf-8")
        (d / "status.json").write_text("{}", encoding="utf-8")
        return d

    @pytest.fixture
    def memory(self) -> MagicMock:
        m = MagicMock()
        m.read_permissions.return_value = ""
        m.search_memory_text.return_value = []
        return m

    @pytest.fixture
    def messenger(self, tmp_path: Path) -> MagicMock:
        m = MagicMock()
        m.anima_name = "test-anima"
        m.shared_dir = tmp_path / "shared"
        (m.shared_dir / "channels").mkdir(parents=True)
        msg = MagicMock()
        msg.id = "msg_001"
        msg.thread_id = "thread_001"
        m.send.return_value = msg
        return m

    @pytest.fixture
    def post_api(self, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
        api = MagicMock(
            return_value={
                "post": {
                    "committed": True,
                    "duplicate": False,
                    "id": "post-1",
                    "notified": [],
                    "not_notified": {},
                }
            }
        )
        monkeypatch.setattr("core.messaging.board_client.post_via_server", api)
        return api

    @pytest.fixture
    def handler(
        self,
        anima_dir: Path,
        memory: MagicMock,
        messenger: MagicMock,
    ) -> ToolHandler:
        from core.tooling.handler import ToolHandler

        return ToolHandler(
            anima_dir=anima_dir,
            memory=memory,
            messenger=messenger,
            tool_registry=[],
        )

    def test_post_channel_calls_fanout_when_flag_not_set(
        self,
        handler: ToolHandler,
        post_api: MagicMock,
    ) -> None:
        handler._handle_post_channel({"channel": "general", "text": "@all hello"})
        assert post_api.call_args.kwargs["suppress_mentions"] is False

    def test_post_channel_calls_fanout_when_flag_explicitly_false(
        self,
        handler: ToolHandler,
        post_api: MagicMock,
    ) -> None:
        """An empty suppression set keeps notifications enabled."""
        from core.tooling.handler import suppress_board_fanout_channels

        token = suppress_board_fanout_channels.set(frozenset())
        try:
            handler._handle_post_channel({"channel": "dev", "text": "@bob check"})
        finally:
            suppress_board_fanout_channels.reset(token)
        assert post_api.call_args.kwargs["suppress_mentions"] is False

    def test_post_channel_suppresses_fanout_when_flag_true(
        self,
        handler: ToolHandler,
        post_api: MagicMock,
    ) -> None:
        """A channel in the suppression set disables server-side mention delivery."""
        from core.tooling.handler import suppress_board_fanout_channels

        token = suppress_board_fanout_channels.set(frozenset({"general"}))
        try:
            handler._handle_post_channel({"channel": "general", "text": "@all thanks"})
        finally:
            suppress_board_fanout_channels.reset(token)
        assert post_api.call_args.kwargs["suppress_mentions"] is True

    def test_post_channel_still_posts_when_fanout_suppressed(
        self,
        handler: ToolHandler,
        post_api: MagicMock,
    ) -> None:
        """Even with fanout suppressed, the channel post itself should still succeed."""
        from core.tooling.handler import suppress_board_fanout_channels

        token = suppress_board_fanout_channels.set(frozenset({"general"}))
        try:
            result = handler._handle_post_channel({"channel": "general", "text": "hello"})

            from core.i18n import t

            assert result == t("handler.channel_post_success", channel="general")
        finally:
            suppress_board_fanout_channels.reset(token)
        post_api.assert_called_once()
        assert post_api.call_args.kwargs["suppress_mentions"] is True

    def test_suppress_flag_defaults_to_false_via_contextvar(
        self,
        handler: ToolHandler,
    ) -> None:
        """suppress_board_fanout_channels ContextVar should default to empty."""
        from core.tooling.handler import suppress_board_fanout_channels

        assert suppress_board_fanout_channels.get() == frozenset()
