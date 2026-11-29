from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Heartbeat self-pacing: the next wake a heartbeat asked for.

``heartbeat_done`` stores its report in ``state/heartbeat_done.json``. After
the cycle, the heartbeat clamps the requested next wake to
``[min_next_wake_minutes, current effective interval]`` and persists the due
time in ``state/heartbeat_next.json``. The scheduler fires at that due time
when it is sooner than the regular interval. A next wake can only come sooner
than today's schedule. A missing, stale, or corrupt file means the regular
interval applies.
"""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from core.time_utils import ensure_aware

logger = logging.getLogger(__name__)

HEARTBEAT_DONE_FILE = Path("state") / "heartbeat_done.json"
HEARTBEAT_NEXT_FILE = Path("state") / "heartbeat_next.json"
MIN_EFFECTIVE_INTERVAL_MINUTES = 5


def effective_interval_minutes(base_interval: int, activity_level: int) -> int:
    """Return the activity-scaled heartbeat interval (same rule as the scheduler)."""
    activity_pct = max(10, min(400, int(activity_level)))
    return round(max(float(MIN_EFFECTIVE_INTERVAL_MINUTES), base_interval / (activity_pct / 100.0)))


def read_base_interval(anima_dir: Path, app_config: Any) -> int:
    """Read heartbeat_interval_minutes from the anima status, falling back to global config.

    Only int/float values in [1, 1440] are accepted; anything else (missing,
    malformed, or out of range) falls back to ``app_config.heartbeat.interval_minutes``.
    """
    from core.platform.status_store import read_status

    val = read_status(Path(anima_dir)).get("heartbeat_interval_minutes")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and 1 <= val <= 1440:
        return int(val)
    return app_config.heartbeat.interval_minutes


def current_effective_interval(anima_dir: Path, app_config: Any | None = None) -> int:
    """Return the current effective interval for one anima (never raises)."""
    try:
        if app_config is None:
            from core.config.models import load_config

            app_config = load_config()
        base = read_base_interval(anima_dir, app_config)
        return effective_interval_minutes(base, app_config.activity_level)
    except Exception:
        logger.debug("Failed to resolve effective heartbeat interval for %s", anima_dir, exc_info=True)
        return 30


def clamp_next_wake_minutes(requested: int, *, interval: int, min_minutes: int) -> int:
    """Clamp a requested next wake to ``[min_minutes, interval]``.

    When the interval itself is shorter than the minimum, the interval wins:
    the heartbeat never comes later than today's schedule.
    """
    upper = max(1, int(interval))
    lower = min(max(1, int(min_minutes)), upper)
    return max(lower, min(int(requested), upper))


def _parse_ts(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return ensure_aware(datetime.fromisoformat(value))
    except (TypeError, ValueError):
        return None


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        logger.debug("Ignoring unreadable heartbeat pacing file %s", path, exc_info=True)
        return None
    return data if isinstance(data, dict) else None


def read_heartbeat_done(anima_dir: Path, *, since: datetime | None = None) -> dict[str, Any] | None:
    """Return the latest heartbeat_done report, only if it was written at/after *since*."""
    data = _read_json(Path(anima_dir) / HEARTBEAT_DONE_FILE)
    if data is None:
        return None
    ts = _parse_ts(data.get("ts"))
    if ts is None:
        return None
    if since is not None and ts < ensure_aware(since):
        return None
    return data


def build_next_wake(
    done: dict[str, Any],
    *,
    cycle_started_at: datetime,
    interval: int,
    min_minutes: int,
) -> dict[str, Any] | None:
    """Turn a heartbeat_done report into a clamped next-wake record, or ``None``."""
    requested = done.get("next_wake_minutes")
    if isinstance(requested, bool) or not isinstance(requested, int):
        return None
    done_at = _parse_ts(done.get("ts"))
    if done_at is None:
        return None
    minutes = clamp_next_wake_minutes(requested, interval=interval, min_minutes=min_minutes)
    due_at = done_at + timedelta(minutes=minutes)
    latest = ensure_aware(cycle_started_at) + timedelta(minutes=interval)
    due_at = min(due_at, latest)
    return {
        "set_at": done_at.isoformat(),
        "due_at": due_at.isoformat(),
        "minutes": minutes,
        "requested_minutes": requested,
        "interval_minutes": interval,
        "reason": str(done.get("wake_reason") or "")[:300],
    }


def read_next_wake(anima_dir: Path) -> dict[str, Any] | None:
    """Return a validated next-wake record (``due_at``/``set_at`` parsed) or ``None``."""
    data = _read_json(Path(anima_dir) / HEARTBEAT_NEXT_FILE)
    if data is None:
        return None
    due_at = _parse_ts(data.get("due_at"))
    set_at = _parse_ts(data.get("set_at"))
    if due_at is None or set_at is None or due_at < set_at:
        return None
    return {**data, "due_at": due_at, "set_at": set_at}


def self_scheduled_due(
    anima_dir: Path,
    *,
    last_heartbeat_start: datetime | None,
    interval: int,
    min_minutes: int,
) -> tuple[datetime, str] | None:
    """Return (due_at, reason) when the last heartbeat asked to wake sooner.

    The record must come from the most recent heartbeat (written after its
    start). The due time is clamped again against the current interval, so a
    changed activity level can only make the wake come sooner than the
    regular schedule.
    """
    record = read_next_wake(anima_dir)
    if record is None or last_heartbeat_start is None:
        return None
    start = ensure_aware(last_heartbeat_start)
    set_at: datetime = record["set_at"]
    if set_at < start:
        return None
    due_at: datetime = record["due_at"]
    earliest = set_at + timedelta(minutes=min(max(1, min_minutes), max(1, interval)))
    latest = start + timedelta(minutes=interval)
    due_at = max(earliest, min(due_at, latest))
    if due_at >= latest:
        return None
    return due_at, str(record.get("reason") or "")


__all__ = [
    "HEARTBEAT_DONE_FILE",
    "HEARTBEAT_NEXT_FILE",
    "build_next_wake",
    "clamp_next_wake_minutes",
    "current_effective_interval",
    "effective_interval_minutes",
    "read_base_interval",
    "read_heartbeat_done",
    "read_next_wake",
    "self_scheduled_due",
]
