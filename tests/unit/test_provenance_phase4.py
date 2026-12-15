from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for provenance Phase 4: Channel C trust separation."""


import pytest

from core.memory.priming import PrimingResult, format_priming_section
from core.trust import (
    ORIGIN_ANIMA,
    ORIGIN_CONSOLIDATION,
    ORIGIN_EXTERNAL_PLATFORM,
    ORIGIN_EXTERNAL_WEB,
    ORIGIN_HUMAN,
    ORIGIN_SYSTEM,
    ORIGIN_UNKNOWN,
    resolve_trust,
)

# ── MemoryIndexer._extract_metadata with origin ───────────────


# ── MemoryManager.append_episode with origin ──────────────────


# ── format_priming_section output ─────────────────────────────


class TestFormatPrimingSection:
    def test_no_knowledge_section(self) -> None:
        output = format_priming_section(PrimingResult(sender_profile="profile"))
        assert "related_knowledge" not in output

    def test_empty_result(self) -> None:
        assert format_priming_section(PrimingResult()) == ""


# ── resolve_trust integration with origin values ──────────────


class TestResolveTrustOrigins:
    """Verify resolve_trust() returns expected trust for all origin categories."""

    @pytest.mark.parametrize(
        "origin,expected_trust",
        [
            (ORIGIN_SYSTEM, "trusted"),
            (ORIGIN_HUMAN, "medium"),
            (ORIGIN_ANIMA, "trusted"),
            (ORIGIN_EXTERNAL_PLATFORM, "untrusted"),
            (ORIGIN_EXTERNAL_WEB, "untrusted"),
            (ORIGIN_CONSOLIDATION, "medium"),
            ("consolidation_external", "untrusted"),
            (ORIGIN_UNKNOWN, "untrusted"),
            ("", "untrusted"),
            (None, "untrusted"),
        ],
    )
    def test_origin_trust_mapping(self, origin: str | None, expected_trust: str) -> None:
        assert resolve_trust(origin) == expected_trust

    def test_unknown_origin_string_is_untrusted(self) -> None:
        assert resolve_trust("some_future_origin") == "untrusted"


# ── Inbox episode origin propagation ──────────────────────────


class TestInboxEpisodeOrigin:
    """_anima_inbox passes origin to append_episode."""

    def test_source_to_origin_mapping_exists(self) -> None:
        from core.anima.inbox import _SOURCE_TO_ORIGIN

        assert _SOURCE_TO_ORIGIN["slack"] == ORIGIN_EXTERNAL_PLATFORM
        assert _SOURCE_TO_ORIGIN["chatwork"] == ORIGIN_EXTERNAL_PLATFORM
        assert _SOURCE_TO_ORIGIN["human"] == ORIGIN_HUMAN
        assert _SOURCE_TO_ORIGIN["anima"] == ORIGIN_ANIMA
