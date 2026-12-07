# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.

"""Tools for an Anima attending a meeting through its bridge page: the board, the chat, leaving.

The meeting lives in the server process (core.voice.meeting), so these call its internal API as the
calling Anima. From the shell, one command line each, for example:

    animaworks-tool meeting meeting_board --file scratch/meeting-board.md
    animaworks-tool meeting meeting_board --text ""        (ends the share)
    animaworks-tool meeting meeting_chat --text "https://…"
    animaworks-tool meeting meeting_leave
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core.i18n import t
from core.integrations._base import dispatch_by_table

BOARD_TIMEOUT_SEC = 60.0  # the server waits up to 40 s for the screen share to start
CHAT_TIMEOUT_SEC = 30.0


def _post(path: str, payload: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
    from core.internal_api import host_api

    try:
        response = host_api.post(path, json=payload, timeout=timeout)
    except Exception as exc:  # the server is down or restarting
        return {"ok": False, "error": f"the AnimaWorks server did not answer ({type(exc).__name__})"}
    try:
        data = response.json()
    except ValueError:
        data = None
    if not isinstance(data, dict):
        data = {"error": f"HTTP {response.status_code}"}
    return data


def _read_file(file: str) -> str:
    """The Markdown in ``file``; a relative path is taken from the Anima's own directory."""
    from core.platform.env import anima_dir_env

    path = Path(file).expanduser()
    if not path.is_absolute():
        base = anima_dir_env()
        path = (Path(base) if base else Path.cwd()) / path
    return path.read_text(encoding="utf-8")


def meeting_board(text: str | None = None, file: str | None = None) -> dict[str, Any]:
    """Show Markdown on the board shared in the meeting (the whole board; "" ends the share)."""
    if file:
        try:
            text = _read_file(file)
        except OSError as exc:
            return {"ok": False, "shared": False, "error": f"cannot read {file}: {exc.strerror or exc}"}
    if text is None:
        return {"ok": False, "shared": False, "error": "give --file <Markdown file> or --text <Markdown>"}
    return _post("/api/internal/voice/meeting-board", {"text": text}, BOARD_TIMEOUT_SEC)


def meeting_chat(text: str) -> dict[str, Any]:
    """Write ``text`` in the meeting chat."""
    return _post("/api/internal/voice/meeting-chat", {"text": text}, CHAT_TIMEOUT_SEC)


def meeting_leave() -> dict[str, Any]:
    """Leave the meeting once the Anima's voice has finished."""
    return _post("/api/internal/voice/meeting-leave", None, CHAT_TIMEOUT_SEC)


_DISPATCH_HANDLERS = {
    "meeting_board": lambda args: meeting_board(text=args.get("text"), file=args.get("file")),
    "meeting_chat": lambda args: meeting_chat(str(args.get("text") or "")),
    "meeting_leave": lambda args: meeting_leave(),
}


def dispatch(name: str, args: dict[str, Any]) -> Any:
    """Dispatch a meeting tool call by its schema name."""
    return dispatch_by_table(_DISPATCH_HANDLERS, name, args)


def get_tool_schemas() -> list[dict[str, Any]]:
    """Return the meeting tool schemas."""
    return [
        {
            "name": "meeting_board",
            "description": t("meeting_tool.board"),
            "input_schema": {
                "type": "object",
                "properties": {
                    "file": {"type": "string", "description": t("meeting_tool.board_file")},
                    "text": {"type": "string", "description": t("meeting_tool.board_text")},
                },
            },
        },
        {
            "name": "meeting_chat",
            "description": t("meeting_tool.chat"),
            "input_schema": {
                "type": "object",
                "properties": {"text": {"type": "string", "description": t("meeting_tool.chat_text")}},
                "required": ["text"],
            },
        },
        {
            "name": "meeting_leave",
            "description": t("meeting_tool.leave"),
            "input_schema": {"type": "object", "properties": {}},
        },
    ]


def cli_main(argv: list[str] | None = None) -> None:
    """Run ``animaworks-tool meeting <meeting_board|meeting_chat|meeting_leave> ...``."""
    from core.integrations._base import schema_cli_main

    schema_cli_main("animaworks-tool meeting", get_tool_schemas(), dispatch, argv)


__all__ = ["cli_main", "dispatch", "get_tool_schemas", "meeting_board", "meeting_chat", "meeting_leave"]
