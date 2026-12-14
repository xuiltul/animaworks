from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.

"""Priming utilities: token-based truncation helpers."""

from core.text.tokens import truncate_to_tokens


def truncate_head(text: str, max_tokens: int) -> str:
    """Truncate text keeping the head (front), cutting from the tail."""
    return truncate_to_tokens(text, max_tokens, keep="head")


def truncate_tail(text: str, max_tokens: int) -> str:
    """Truncate text keeping the tail (end), cutting from the head."""
    return truncate_to_tokens(text, max_tokens, keep="tail")
