# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""animaworks-tool meeting: the board, the chat and leaving go to the server's internal API as the Anima."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core.integrations import meeting


class _Response:
    def __init__(self, status: int, body: Any) -> None:
        self.status_code = status
        self._body = body

    def json(self) -> Any:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class _Calls(list):
    """The (path, json) of each call; ``answers`` are returned in order (then 200 ok)."""

    def __init__(self) -> None:
        super().__init__()
        self.answers: list[_Response] = []


@pytest.fixture
def posted(monkeypatch: pytest.MonkeyPatch) -> _Calls:
    calls = _Calls()
    answers = calls.answers

    class _Client:
        def post(self, path: str, **kwargs: Any) -> _Response:
            calls.append((path, kwargs.get("json")))
            return answers.pop(0) if answers else _Response(200, {"ok": True, "shared": True})

    import core.host_api

    monkeypatch.setattr(core.host_api, "host_api", _Client())
    return calls


def test_the_board_is_sent_from_a_file_in_the_anima_directory(
    posted: _Calls, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANIMAWORKS_ANIMA_DIR", str(tmp_path))
    (tmp_path / "scratch").mkdir()
    (tmp_path / "scratch/meeting-board.md").write_text("# 予定\n\n| 月 | 内容 |\n|---|---|\n", encoding="utf-8")
    assert meeting.dispatch("meeting_board", {"file": "scratch/meeting-board.md"}) == {"ok": True, "shared": True}
    assert posted == [("/api/internal/voice/meeting-board", {"text": "# 予定\n\n| 月 | 内容 |\n|---|---|\n"})]


def test_an_empty_text_ends_the_share_and_a_missing_board_says_why(posted: _Calls, tmp_path: Path) -> None:
    meeting.dispatch("meeting_board", {"text": ""})
    assert posted[-1] == ("/api/internal/voice/meeting-board", {"text": ""})
    missing = meeting.dispatch("meeting_board", {"file": str(tmp_path / "none.md")})
    assert missing["ok"] is False and "cannot read" in missing["error"]
    assert meeting.dispatch("meeting_board", {})["ok"] is False
    assert len(posted) == 1


def test_chat_and_leave_reach_their_routes(posted: _Calls) -> None:
    posted.answers.extend(
        [_Response(200, {"posted": True}), _Response(409, {"leaving": False, "error": "not in a meeting"})]
    )
    assert meeting.dispatch("meeting_chat", {"text": "https://example.com"}) == {"posted": True}
    assert meeting.dispatch("meeting_leave", {}) == {"leaving": False, "error": "not in a meeting"}
    assert posted == [
        ("/api/internal/voice/meeting-chat", {"text": "https://example.com"}),
        ("/api/internal/voice/meeting-leave", None),
    ]


def test_an_answer_that_is_not_json_still_says_what_happened(posted: _Calls) -> None:
    posted.answers.append(_Response(502, ValueError("not json")))
    assert meeting.dispatch("meeting_chat", {"text": "x"}) == {"error": "HTTP 502"}


def test_the_command_line_prints_the_answer(posted: _Calls, capsys: pytest.CaptureFixture[str]) -> None:
    meeting.cli_main(["meeting_board", "--text", ""])
    assert json.loads(capsys.readouterr().out) == {"ok": True, "shared": True}
    assert posted == [("/api/internal/voice/meeting-board", {"text": ""})]
