from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared priming result container."""

from dataclasses import dataclass

from core.text.tokens import estimate_tokens


@dataclass
class PrimingResult:
    """Result of priming memory retrieval."""

    sender_profile: str = ""
    pending_tasks: str = ""
    recent_outbound: str = ""
    pending_human_notifications: str = ""

    def is_empty(self) -> bool:
        """Return True if no memories were primed."""
        return (
            not self.sender_profile
            and not self.pending_tasks
            and not self.recent_outbound
            and not self.pending_human_notifications
        )

    def total_chars(self) -> int:
        """Estimate total character count."""
        return (
            len(self.sender_profile)
            + len(self.pending_tasks)
            + len(self.recent_outbound)
            + len(self.pending_human_notifications)
        )

    def estimated_tokens(self) -> int:
        """Estimate token count."""
        return estimate_tokens(
            "".join(
                (
                    self.sender_profile,
                    self.pending_tasks,
                    self.recent_outbound,
                    self.pending_human_notifications,
                )
            )
        )
