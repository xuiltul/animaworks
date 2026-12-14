from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
import logging
import re
from pathlib import Path

from core.schemas import Message

logger = logging.getLogger(__name__)


def is_deferrable_inbox_message(msg: Message) -> bool:
    """Return whether an inbox message may wait for the quiet window."""
    if msg.source not in ("system", "anima") or msg.intent == "question":
        return False
    if msg.meta.get("event") or msg.meta.get("urgent") or msg.meta.get("deadline"):
        return False
    if re.search(
        r"緊急|至急|障害|失敗|期限|要対応|ブロック|\b(urgent|blocked|failed|deadline|incident)\b", msg.content, re.I
    ):
        return False
    return msg.source == "system" or msg.intent == "report"


def report_key(msg: Message) -> tuple[str, str] | None:
    """Only combine routine progress from the same sender and task/thread."""
    if msg.source != "anima" or msg.intent != "report":
        return None
    ref = msg.meta.get("report_task") or msg.meta.get("task_id") or msg.thread_id
    if ref and not msg.attachments and is_deferrable_inbox_message(msg):
        return msg.from_person, str(ref)
    return None


def classify_unread_messages(inbox_dir: Path) -> tuple[int, bool]:
    """Return unread count and whether every unread file is safely deferrable.

    Invalid or unreadable inbox files are classified as immediate so the normal
    inbox processing path can quarantine them without waiting for the timer.
    """
    files = sorted(inbox_dir.glob("*.json"))
    if not files:
        return 0, False

    for path in files:
        try:
            msg = Message.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            logger.debug("Unread inbox file cannot be classified for quiet window: %s", path, exc_info=True)
            return len(files), False
        if not is_deferrable_inbox_message(msg):
            return len(files), False

    return len(files), True
