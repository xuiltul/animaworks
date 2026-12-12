# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.

"""Mask shared-device certificate passwords in Chatwork message bodies.

Support sends a clinic its certificate password as a second Chatwork message
("パスワード: abcd12345").  Every later read of that room -- the API, the
message cache, the webhook -- copied the value into the reader's tool output
and activity log.  Mask the value where messages enter AnimaWorks; keep the
rest of the body, the message id and the time.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

MASK = "********"

# Same shape as the support procedure's check (four lowercase letters and five
# digits within 15 non-alphanumeric characters after "パスワード").
_CERT_PASSWORD = re.compile(r"(パスワード[^a-z0-9]{0,15})[a-z]{4}[0-9]{5}")


def redact_body(text: str | None) -> str:
    """Return *text* with certificate passwords replaced by ``MASK``."""
    if not text:
        return text or ""
    return _CERT_PASSWORD.sub(lambda m: m.group(1) + MASK, text)


def redact_message(message: Any) -> Any:
    """Return a copy of one API/cache message dict with its ``body`` masked."""
    if not isinstance(message, dict) or not isinstance(message.get("body"), str):
        return message
    body = redact_body(message["body"])
    if body == message["body"]:
        return message
    return {**message, "body": body}


def redact_messages(messages: Iterable[Any] | None) -> list[Any] | None:
    """Mask every message in a list; ``None`` (no new messages) stays ``None``."""
    if messages is None:
        return None
    return [redact_message(m) for m in messages]
