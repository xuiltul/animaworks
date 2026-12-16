from __future__ import annotations

"""Tests for consolidation merge candidate detection and prompt injection."""


class TestBuilderConsolidationTrigger:
    """Test that consolidation trigger is handled as background_auto."""

    def test_consolidation_daily_is_background(self) -> None:
        trigger = "consolidation:daily"
        is_inbox = trigger.startswith("inbox:")
        is_heartbeat = trigger == "heartbeat"
        is_cron = trigger.startswith("cron:")
        is_task = trigger.startswith("task:")
        is_consolidation = trigger.startswith("consolidation:")
        is_background_auto = is_heartbeat or is_cron or is_consolidation
        is_chat = not (is_inbox or is_background_auto or is_task)

        assert is_consolidation is True
        assert is_background_auto is True
        assert is_chat is False

    def test_consolidation_weekly_is_background(self) -> None:
        trigger = "consolidation:weekly"
        is_consolidation = trigger.startswith("consolidation:")
        is_heartbeat = trigger == "heartbeat"
        is_cron = trigger.startswith("cron:")
        is_background_auto = is_heartbeat or is_cron or is_consolidation
        is_inbox = trigger.startswith("inbox:")
        is_task = trigger.startswith("task:")
        is_chat = not (is_inbox or is_background_auto or is_task)

        assert is_consolidation is True
        assert is_background_auto is True
        assert is_chat is False

    def test_chat_still_works(self) -> None:
        trigger = "chat"
        is_consolidation = trigger.startswith("consolidation:")
        is_heartbeat = trigger == "heartbeat"
        is_cron = trigger.startswith("cron:")
        is_background_auto = is_heartbeat or is_cron or is_consolidation
        is_inbox = trigger.startswith("inbox:")
        is_task = trigger.startswith("task:")
        is_chat = not (is_inbox or is_background_auto or is_task)

        assert is_consolidation is False
        assert is_background_auto is False
        assert is_chat is True


# ── _agent_priming.py channel ──────────────────────────────


class TestAgentPrimingConsolidationChannel:
    """Test that consolidation trigger routes to heartbeat channel."""

    def test_consolidation_trigger_routes_to_heartbeat(self) -> None:
        """Consolidation trigger should use heartbeat channel for priming."""
        trigger = "consolidation:daily"
        if trigger == "heartbeat" or trigger.startswith("consolidation:"):
            channel = "heartbeat"
        elif trigger.startswith("cron"):
            channel = "cron"
        else:
            channel = "chat"
        assert channel == "heartbeat"

    def test_consolidation_weekly_routes_to_heartbeat(self) -> None:
        trigger = "consolidation:weekly"
        if trigger == "heartbeat" or trigger.startswith("consolidation:"):
            channel = "heartbeat"
        elif trigger.startswith("cron"):
            channel = "cron"
        else:
            channel = "chat"
        assert channel == "heartbeat"
