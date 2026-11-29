# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
"""Wording of the injected organization and messaging prompts.

These prompts are injected into every run that has other Animas, so each
rule is stated once and in positive form, and every tool they name has a
route in every execution mode.
"""

from __future__ import annotations

from pathlib import Path

import pytest

_TEMPLATES_DIR = Path(__file__).resolve().parents[2] / "templates"
_LOCALES = ("ja", "en", "ko", "zh")


def _prompt(locale: str, name: str) -> str:
    return (_TEMPLATES_DIR / locale / "prompts" / name).read_text(encoding="utf-8")


class TestCommunicationRules:
    def test_ja_report_and_received_report_lines(self) -> None:
        text = _prompt("ja", "communication_rules.md")
        assert "**報告**: 結論を先に書き、根拠を添える" in text
        assert "報告は根拠のリンクつきで受け、リンク先で確かめる" in text
        assert "仕事は相手の台帳に残る形で渡す" in text
        assert "鵜呑み" not in text
        assert "【報告】" not in text

    @pytest.mark.parametrize("locale", _LOCALES)
    def test_points_at_existing_guides(self, locale: str) -> None:
        text = _prompt(locale, "communication_rules.md")
        assert 'read_memory_file(path="reference/communication/messaging-guide.md")' in text
        assert "common_knowledge/communication/message-quality-protocol.md" in text
        assert "MUST" not in text


class TestOrgContext:
    @pytest.mark.parametrize("locale", _LOCALES)
    @pytest.mark.parametrize("name", ["org_context.md", "builder/org_context_toplevel.md"])
    def test_ping_has_a_route_in_every_mode(self, locale: str, name: str) -> None:
        text = _prompt(locale, name)
        assert "ping_subordinate(" in text
        assert "animaworks-tool supervisor ping --name" in text
        assert "delegate_task(" in text

    @pytest.mark.parametrize("name", ["org_context.md", "builder/org_context_toplevel.md"])
    def test_ja_quick_reference_is_positive(self, name: str) -> None:
        text = _prompt("ja", name)
        assert "禁止" not in text
        assert "使わないこと" not in text

    @pytest.mark.parametrize("locale", _LOCALES)
    def test_toplevel_names_task_tools_that_exist(self, locale: str) -> None:
        text = _prompt(locale, "builder/org_context_toplevel.md")
        assert "backlog_task" not in text
        assert "`submit_tasks`" in text
        assert "`update_task`" in text


class TestInboxMessage:
    def test_ja_returns_results_and_keeps_open_work_as_tasks(self) -> None:
        text = _prompt("ja", "inbox_message.md")
        assert (
            "その回で終わるものは結果を返し、終わらないものは submit_tasks でタスクに残して結果が出たときに1通返す"
            in text
        )
        assert "current_state" not in text

    @pytest.mark.parametrize("locale", _LOCALES)
    def test_keeps_messages_placeholder_and_thread(self, locale: str) -> None:
        text = _prompt(locale, "inbox_message.md")
        assert "{messages}" in text
        assert "thread_id" in text
        assert "current_state" not in text


class TestMessageQualityProtocol:
    @pytest.mark.parametrize("locale", _LOCALES)
    def test_keeps_only_the_delegation_items(self, locale: str) -> None:
        path = _TEMPLATES_DIR / locale / "common_knowledge" / "communication" / "message-quality-protocol.md"
        text = path.read_text(encoding="utf-8")
        assert "delegate_task" in text
        assert "list_tasks" in text
        assert text.count("\n## ") == 1
        assert "| 4 |" in text
