from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.

"""Tests for config-thread-safety-cleanup issue fixes.

Covers:
- resolution_tracker.read_resolutions() uses tail-only parsing
"""

import json
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.mark.unit
class TestReadResolutionsTailOnly:
    """resolution_tracker.read_resolutions() uses tail-only parsing."""

    def test_reads_only_recent_entries(self, tmp_path: Path):
        """Only entries within the specified days are returned."""
        from datetime import timedelta

        from core.memory.maintenance.resolution_tracker import ResolutionTracker
        from core.time_utils import now_jst

        shared_dir = tmp_path / "shared"
        shared_dir.mkdir()
        path = shared_dir / "resolutions.jsonl"

        now = now_jst()
        old_ts = (now - timedelta(days=10)).isoformat()
        recent_ts = (now - timedelta(days=1)).isoformat()

        entries = [
            {"ts": old_ts, "issue": "old issue", "resolver": "a"},
            {"ts": recent_ts, "issue": "recent issue", "resolver": "b"},
        ]
        with path.open("w", encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(e) + "\n")

        with patch("core.memory.maintenance.resolution_tracker.get_shared_dir", return_value=shared_dir):
            tracker = ResolutionTracker()
            results = tracker.read_resolutions(days=7)

        assert len(results) == 1
        assert results[0]["issue"] == "recent issue"

    def test_handles_large_file_with_deque_limit(self, tmp_path: Path):
        """Files larger than _MAX_LINES_TO_PARSE only parse the tail."""
        from core.memory.maintenance.resolution_tracker import ResolutionTracker
        from core.time_utils import now_jst

        shared_dir = tmp_path / "shared"
        shared_dir.mkdir()
        path = shared_dir / "resolutions.jsonl"

        now = now_jst()

        with path.open("w", encoding="utf-8") as f:
            for i in range(3000):
                entry = {"ts": now.isoformat(), "issue": f"issue-{i}", "resolver": "x"}
                f.write(json.dumps(entry) + "\n")

        with patch("core.memory.maintenance.resolution_tracker.get_shared_dir", return_value=shared_dir):
            tracker = ResolutionTracker()
            results = tracker.read_resolutions(days=7)

        assert len(results) <= 2000

    def test_empty_file_returns_empty(self, tmp_path: Path):
        """Empty file returns empty list."""
        from core.memory.maintenance.resolution_tracker import ResolutionTracker

        shared_dir = tmp_path / "shared"
        shared_dir.mkdir()
        path = shared_dir / "resolutions.jsonl"
        path.write_text("", encoding="utf-8")

        with patch("core.memory.maintenance.resolution_tracker.get_shared_dir", return_value=shared_dir):
            tracker = ResolutionTracker()
            results = tracker.read_resolutions(days=7)

        assert results == []

    def test_nonexistent_file_returns_empty(self, tmp_path: Path):
        """Missing file returns empty list."""
        from core.memory.maintenance.resolution_tracker import ResolutionTracker

        shared_dir = tmp_path / "shared"
        shared_dir.mkdir()

        with patch("core.memory.maintenance.resolution_tracker.get_shared_dir", return_value=shared_dir):
            tracker = ResolutionTracker()
            results = tracker.read_resolutions(days=7)

        assert results == []
