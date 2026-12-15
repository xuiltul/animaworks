# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for catch-up logic in SchedulerMixin.

Verifies that missed daily/weekly jobs are detected on startup
and that marker files are read/written correctly.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from server.supervisor._mgr_scheduler import (
    _marker_dir,
    _read_marker,
    _write_marker,
)

# Fixed TZ for deterministic tests (production uses get_app_timezone())
_TEST_TZ = ZoneInfo("Asia/Tokyo")

# ── Marker helpers ──────────────────────────────────────────────────


class TestMarkerHelpers:
    def test_write_and_read_marker(self, tmp_path: Path) -> None:
        marker = tmp_path / "test_marker"
        ts = datetime(2026, 3, 4, 2, 0, tzinfo=_TEST_TZ)
        _write_marker(marker, ts)

        result = _read_marker(marker)
        assert result == ts

    def test_read_marker_missing_file(self, tmp_path: Path) -> None:
        result = _read_marker(tmp_path / "nonexistent")
        assert result is None

    def test_read_marker_corrupt_file(self, tmp_path: Path) -> None:
        marker = tmp_path / "bad"
        marker.write_text("not-a-date")
        result = _read_marker(marker)
        assert result is None

    def test_write_marker_default_timestamp(self, tmp_path: Path) -> None:
        marker = tmp_path / "default_ts"
        _write_marker(marker)
        result = _read_marker(marker)
        assert result is not None
        assert (datetime.now(_TEST_TZ) - result).total_seconds() < 5

    def test_marker_dir_creates_directory(self, tmp_path: Path) -> None:
        d = _marker_dir(tmp_path / "data")
        assert d.exists()
        assert d.name == "run"
