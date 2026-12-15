from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Harness-computed heartbeat inputs.

Everything here is deterministic, size-capped and never raises: the model
receives these inputs as facts and does not re-check them.

- wake reason (interval / self-scheduled / first / manual)
- digest of what changed since the previous heartbeat (messages per sender,
  human replies, cron fires/skips/failures, task state changes, resolved
  waits, model fallbacks)
- optional ``digest_command`` output (run by the scheduler in the Anima main)
- objectives: HEARTBEAT.md minus its active-hours and change-source sections
- open initiatives and their evaluations
- how many self-initiated human notifications remain today
"""

import json
import logging
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from core.i18n import t
from core.schemas import TaskEntry
from core.time_utils import ensure_aware, now_local

logger = logging.getLogger("animaworks.heartbeat_inputs")

DIGEST_STATE_FILE = Path("state") / "heartbeat_digest_state.json"
DIGEST_LOOKBACK_HOURS = 24
_DIGEST_COMMAND_TASK_NAMES = frozenset({"heartbeat_digest_command"})
_EXCLUDED_HEADINGS = frozenset(
    {
        # active hours (same labels as schedule_parser, plus zh)
        "活動時間",
        "稼働時間",
        "active hours",
        "활동 시간",
        "활동시간",
        "活动时间",
        # change sources (digest_command lives here)
        "変化の材料",
        "change sources",
        "변화의 재료",
        "变化的材料",
    }
)
_OBJECTIVE_HEADINGS = frozenset({"目標", "objectives", "goals", "목표", "目标"})
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_DIGEST_COMMAND_RE = re.compile(r"^\s*[-*]?\s*digest_command\s*[:：]\s*(.+?)\s*$", re.IGNORECASE)
_PREVIEW_CHARS = 60
_MAX_SENDERS = 8
_MAX_ITEMS = 8


# ── HEARTBEAT.md ─────────────────────────────────────────────


def _heading_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().strip("：:").strip()).lower()


def parse_digest_command(content: str) -> str | None:
    """Return the ``digest_command:`` line of HEARTBEAT.md (outside code fences)."""
    in_fence = False
    for line in (content or "").splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = _DIGEST_COMMAND_RE.match(line)
        if match:
            command = match.group(1).strip()
            if len(command) >= 2 and command[0] == command[-1] == "`":
                command = command[1:-1].strip()
            return command or None
    return None


def extract_objectives(content: str) -> str:
    """Return HEARTBEAT.md without its title, active hours and change sources.

    Headings are demoted by one level so they nest under the prompt's own
    section heading. No rigid parse: everything else is kept verbatim.
    """
    kept: list[str] = []
    skip_level: int | None = None
    in_fence = False
    for line in (content or "").splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            if skip_level is None:
                kept.append(line)
            continue
        match = None if in_fence else _HEADING_RE.match(line.strip())
        if match:
            level = len(match.group(1))
            if skip_level is not None and level <= skip_level:
                skip_level = None
            if skip_level is not None:
                continue
            if level == 1 and not kept:
                continue
            if _heading_key(match.group(2)) in _EXCLUDED_HEADINGS:
                skip_level = level
                continue
            kept.append("#" * min(6, level + 1) + " " + match.group(2).strip())
            continue
        if skip_level is not None:
            continue
        if not in_fence and _DIGEST_COMMAND_RE.match(line):
            continue
        kept.append(line)
    while kept and not kept[0].strip():
        kept.pop(0)
    if kept:
        first = _HEADING_RE.match(kept[0].strip())
        if first and _heading_key(first.group(2)) in _OBJECTIVE_HEADINGS:
            kept.pop(0)
    return "\n".join(kept).strip()


# ── Wake reason ─────────────────────────────────────────────


def render_wake_reason(wake: dict[str, Any] | None) -> str:
    wake = wake or {}
    kind = wake.get("kind")
    if kind == "interval":
        return t("heartbeat.wake.interval", minutes=wake.get("minutes", "?"))
    if kind == "self":
        reason = str(wake.get("reason") or "").strip() or "-"
        return t("heartbeat.wake.self", reason=reason[:200])
    if kind == "first":
        return t("heartbeat.wake.first")
    return t("heartbeat.wake.manual")


# ── Digest ──────────────────────────────────────────────────


def _clip(text: Any, limit: int = _PREVIEW_CHARS) -> str:
    value = re.sub(r"\s+", " ", str(text or "")).strip()
    return value if len(value) <= limit else value[: limit - 1] + "…"


def _parse_ts(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return ensure_aware(datetime.fromisoformat(value))
    except (TypeError, ValueError):
        return None


def _hhmm(ts: datetime | None) -> str:
    return ts.strftime("%H:%M") if ts else "?"


def previous_heartbeat_start(activity: Any) -> datetime | None:
    """Return the start of the heartbeat before the current one, if any."""
    try:
        entries = activity.recent(days=2, types=["heartbeat_start"], limit=2)
    except Exception:
        return None
    if len(entries) < 2:
        return None
    return _parse_ts(entries[0].ts)


def _dedupe(entries: list[Any]) -> list[Any]:
    """Drop rows that S-mode logging writes twice (same event, same second)."""
    seen: set[tuple[Any, ...]] = set()
    unique: list[Any] = []
    for entry in entries:
        meta = entry.meta if isinstance(getattr(entry, "meta", None), dict) else {}
        try:
            meta_key = json.dumps(meta, sort_keys=True, ensure_ascii=False, default=str)[:300]
        except (TypeError, ValueError):
            meta_key = ""
        key = (
            entry.type,
            str(entry.ts)[:19],
            entry.from_person,
            entry.to_person,
            entry.channel,
            meta_key,
            (entry.summary or entry.content or "")[:120],
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(entry)
    return unique


def _activity_since(activity: Any, since: datetime, types: list[str]) -> list[Any]:
    entries = activity.recent(days=2, limit=5000, types=types)
    result = []
    for entry in entries:
        ts = _parse_ts(entry.ts)
        if ts is not None and ts >= since:
            result.append(entry)
    return _dedupe(result)


def _is_human_message(entry: Any) -> bool:
    if entry.type == "human_reply":
        return True
    meta = entry.meta if isinstance(entry.meta, dict) else {}
    return entry.type == "message_received" and (meta.get("from_type") == "human" or entry.origin == "human")


def _message_lines(entries: list[Any]) -> list[str]:
    lines: list[str] = []
    humans = [e for e in entries if _is_human_message(e)]
    animas = [e for e in entries if e.type == "message_received" and not _is_human_message(e)]
    by_sender: dict[str, list[Any]] = defaultdict(list)
    for entry in animas:
        by_sender[entry.from_person or "?"].append(entry)
    if by_sender:
        ordered = sorted(by_sender.items(), key=lambda item: (-len(item[1]), item[0]))
        items = [
            t(
                "heartbeat.digest.message_item",
                sender=sender,
                count=len(rows),
                ts=_hhmm(_parse_ts(rows[-1].ts)),
                preview=_clip(rows[-1].summary or rows[-1].content),
            )
            for sender, rows in ordered[:_MAX_SENDERS]
        ]
        if len(ordered) > _MAX_SENDERS:
            items.append(t("heartbeat.digest.more", count=len(ordered) - _MAX_SENDERS))
        lines.append(t("heartbeat.digest.messages", items=", ".join(items)))
    if humans:
        items = [
            t(
                "heartbeat.digest.human_item",
                sender=e.from_person or e.channel or "?",
                ts=_hhmm(_parse_ts(e.ts)),
                preview=_clip(e.summary or e.content),
            )
            for e in humans[-5:]
        ]
        lines.append(t("heartbeat.digest.humans", items=", ".join(items)))
    return lines


def _cron_rows_since(anima_dir: Path, since: datetime) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    log_dir = anima_dir / "state" / "cron_logs"
    days = {since.date(), now_local().date()}
    for day in sorted(days):
        path = log_dir / f"{day.isoformat()}.jsonl"
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict) or row.get("task") in _DIGEST_COMMAND_TASK_NAMES:
                continue
            ts = _parse_ts(row.get("timestamp"))
            if ts is not None and ts >= since:
                rows.append(row)
    return rows


def _cron_lines(anima_dir: Path, since: datetime, activity_entries: list[Any]) -> list[str]:
    rows = _cron_rows_since(anima_dir, since)
    fired = [r for r in rows if r.get("event") == "fired"]
    skipped = [r for r in rows if r.get("event") == "skipped"]
    failed = Counter(str(r.get("task")) for r in rows if r.get("event") == "failed")
    for row in rows:
        if "exit_code" in row and row.get("exit_code") not in (0, None):
            failed[str(row.get("task"))] += 1
    llm_runs = [
        e
        for e in activity_entries
        if e.type == "cron_executed"
        and isinstance(e.meta, dict)
        and "status" in e.meta
        and e.meta.get("task_name") not in _DIGEST_COMMAND_TASK_NAMES
    ]
    if not (fired or skipped or failed or llm_runs):
        return []
    lines = [
        t(
            "heartbeat.digest.cron",
            fired=len(fired),
            tasks=len({r.get("task") for r in fired}),
            llm=len(llm_runs),
            failed=sum(failed.values()),
            skipped=len(skipped),
        )
    ]
    if failed:
        items = [f"{_clip(name, 40)} ×{count}" for name, count in failed.most_common(_MAX_ITEMS)]
        lines.append(t("heartbeat.digest.cron_failed", items=", ".join(items)))
    if skipped:
        reasons = Counter(f"{_clip(r.get('task'), 40)}（{_clip(r.get('reason'), 30)}）" for r in skipped)
        items = [f"{name} ×{count}" for name, count in reasons.most_common(_MAX_ITEMS)]
        lines.append(t("heartbeat.digest.cron_skipped", items=", ".join(items)))
    return lines


def _fallback_lines(entries: list[Any]) -> list[str]:
    counts: Counter[str] = Counter()
    channels: dict[str, set[str]] = defaultdict(set)
    for entry in entries:
        if entry.type != "model_fallback":
            continue
        meta = entry.meta if isinstance(entry.meta, dict) else {}
        key = f"{meta.get('primary', '?')} → {meta.get('fallback', '?')}"
        counts[key] += 1
        channels[key].add(entry.channel or entry.ctx or "-")
    if not counts:
        return []
    items = [
        t("heartbeat.digest.fallback_item", route=route, count=count, channels=", ".join(sorted(channels[route])))
        for route, count in counts.most_common(_MAX_ITEMS)
    ]
    return [t("heartbeat.digest.fallbacks", items="; ".join(items))]


def task_snapshot(
    tasks: list[TaskEntry] | Path, previous: dict[str, dict[str, str]] | None = None
) -> dict[str, dict[str, str]]:
    """Project the active queue once. Rotate manual follow-ups without polling the entire backlog."""
    from core.tasks.waiting import is_wakeable, waiting_label

    if isinstance(tasks, Path):
        from core.tasks.queue import TaskQueueManager

        tasks = TaskQueueManager(tasks, read_only=True).list_tasks()
    snapshot: dict[str, dict[str, str]] = {}
    due: list[tuple[datetime, str]] = []
    now = now_local()
    for task in tasks:
        wait = task.meta.get("waiting_for")
        row = snapshot[task.task_id] = {
            "status": str(task.status),
            "summary": _clip(task.summary, 80),
            "waiting": _clip(waiting_label(wait) or "", 80),
            "owner": str(task.meta.get("delegated_to") or task.assignee),
        }
        if task.status == "delegated":
            row["delegated_status"] = str(task.meta.get("delegated_status") or "")
        if task.status != "pending" or not row["waiting"] or is_wakeable(wait):
            continue
        before = (previous or {}).get(task.task_id)
        if not isinstance(before, dict):
            continue
        if before.get("waiting") != row["waiting"]:
            continue
        if before.get("reminded"):
            row["reminded"] = before["reminded"]
        last = _parse_ts(task.updated_at)
        reminded = _parse_ts(row.get("reminded"))
        if last and reminded:
            last = max(last, reminded)
        if last and now - last >= timedelta(hours=24):
            due.append((last, task.task_id))
    if due:
        _, task_id = min(due)
        snapshot[task_id]["reminded"] = now.isoformat()
    return snapshot


def read_digest_state(anima_dir: Path) -> dict[str, Any]:
    try:
        data = json.loads((anima_dir / DIGEST_STATE_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _task_lines(
    previous: dict[str, dict[str, str]] | None, current: dict[str, dict[str, str]], anima_dir: Path
) -> list[str]:
    if previous is None:
        return []
    from core.tasks.queue import TaskQueueManager

    changes: list[str] = []
    resolved: list[str] = []
    follow_up: list[str] = []
    # Absence alone is not proof of completion. Check the canonical status,
    # including compacted tasks and the requester's delegation aliases.
    missing = [tid for tid in previous if tid not in current]
    if missing:
        manager = TaskQueueManager(anima_dir, read_only=True)
        for tid in missing[:_MAX_ITEMS]:
            try:
                task = manager.get_task_by_id(tid)
            except Exception:
                logger.debug("Failed to resolve terminal task %s", tid, exc_info=True)
                continue
            if task and task.status in {"done", "cancelled"}:
                changes.append(
                    t(
                        "heartbeat.digest.task_changed",
                        id=tid,
                        old=previous[tid].get("status", "?"),
                        new=task.status,
                        summary=_clip(task.summary, 80),
                    )
                )
    for task_id, row in current.items():
        before = previous.get(task_id)
        status = row.get("delegated_status") or row["status"]
        summary = row["summary"]
        if row.get("owner"):
            summary = f"{row['owner']} · {summary}"
        if row.get("waiting"):
            status += f" ({row['waiting']})"
        if row.get("reminded") and row["reminded"] != (before or {}).get("reminded"):
            follow_up.append(t("heartbeat.digest.follow_up", id=task_id, summary=summary, wait=row["waiting"]))
        if before is None:
            changes.append(t("heartbeat.digest.task_new", id=task_id, status=status, summary=summary))
            continue
        if before.get("waiting") and not row.get("waiting"):
            resolved.append(t("heartbeat.digest.wait_item", id=task_id, summary=summary, wait=before["waiting"]))
            continue
        if (
            before.get("status") != row["status"]
            or before.get("waiting", "") != row.get("waiting", "")
            or any(k in before and before[k] != row.get(k) for k in ("owner", "delegated_status", "summary"))
        ):
            old = before.get("delegated_status") or before.get("status", "?")
            if before.get("waiting"):
                old += f" ({before['waiting']})"
            changes.append(t("heartbeat.digest.task_changed", id=task_id, old=old, new=status, summary=summary))
    lines: list[str] = follow_up
    if resolved:
        lines.append(t("heartbeat.digest.waits", items=", ".join(resolved[:_MAX_ITEMS])))
    if changes:
        extra = len(changes) - _MAX_ITEMS
        items = changes[:_MAX_ITEMS] + ([t("heartbeat.digest.more", count=extra)] if extra > 0 else [])
        lines.append(t("heartbeat.digest.tasks", items=", ".join(items)))
    return lines


def build_digest(
    anima_dir: Path,
    activity: Any,
    *,
    since: datetime | None,
    previous_tasks: dict[str, dict[str, str]] | None,
    current_tasks: dict[str, dict[str, str]] | None,
    max_chars: int = 3000,
) -> str:
    """Return the since-last-heartbeat digest (deterministic, capped, never raises)."""
    try:
        now = now_local()
        floor = now - timedelta(hours=DIGEST_LOOKBACK_HOURS)
        start = max(since, floor) if since is not None else floor
        entries = _activity_since(
            activity,
            start,
            ["message_received", "human_reply", "model_fallback", "cron_executed"],
        )
        lines: list[str] = []
        if current_tasks is not None:
            lines.extend(_task_lines(previous_tasks, current_tasks, anima_dir))
        lines.extend(_message_lines(entries))
        lines.extend(_cron_lines(anima_dir, start, entries))
        lines.extend(_fallback_lines(entries))
    except Exception:
        logger.debug("Failed to build heartbeat digest for %s", anima_dir, exc_info=True)
        return t("heartbeat.digest.unavailable")
    if not lines:
        return t("heartbeat.digest.none")
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    return text


def render_digest_command(payload: dict[str, Any] | None) -> str:
    """Render the scheduler's digest_command result for the prompt."""
    if not isinstance(payload, dict):
        return ""
    try:
        checked = _hhmm(_parse_ts(payload.get("checked_at")))
        exit_code = int(payload.get("exit_code") or 0)
        output = str(payload.get("output") or "").strip()
        if exit_code != 0:
            return t(
                "heartbeat.digest_command.failed",
                code=exit_code,
                stderr=_clip(payload.get("stderr") or output, 200),
                checked=checked,
            )
        if not payload.get("changed"):
            head = _clip(output.splitlines()[0] if output else "", 80) or "-"
            return t("heartbeat.digest_command.unchanged", head=head, checked=checked)
        body = output[:1000] if output else "-"
        return t("heartbeat.digest_command.changed", checked=checked) + "\n```\n" + body + "\n```"
    except Exception:
        logger.debug("Failed to render digest_command output", exc_info=True)
        return ""


# ── Initiatives and quota ───────────────────────────────────


def render_initiatives(anima_dir: Path, *, limit: int = 5) -> tuple[str, str | None]:
    """Return (rendered block, id of the top initiative) for the prompt."""
    try:
        from core.anima.initiatives import InitiativeLedger

        ledger = InitiativeLedger(anima_dir)
        active = ledger.active()
    except Exception:
        logger.debug("Failed to read initiatives for %s", anima_dir, exc_info=True)
        return t("heartbeat.initiatives.none"), None
    if not active:
        return t("heartbeat.initiatives.none"), None
    lines = []
    for record in active[:limit]:
        verdict = (record.evaluation or {}).get("verdict") or t("heartbeat.initiatives.unevaluated")
        lines.append(f"- {record.id} [{record.state}] {_clip(record.objective, 120)}")
        lines.append(
            "  "
            + t(
                "heartbeat.initiatives.detail",
                evidence=_clip(record.evidence, 120) or "-",
                trigger=_clip(record.trigger, 120) or "-",
                last=_clip(record.last_step, 120) or "-",
                next=_clip(record.next_step, 120) or "-",
                verdict=verdict,
            )
        )
    if len(active) > limit:
        lines.append(t("heartbeat.digest.more", count=len(active) - limit))
    return "\n".join(lines), active[0].id


def human_quota(activity: Any, per_day: int) -> tuple[int, int]:
    """Return (used today, remaining) self-initiated human notifications."""
    used = 0
    try:
        today = now_local().date()
        entries = _dedupe(activity.recent(days=1, limit=500, types=["human_notify"]))
        for entry in entries:
            ts = _parse_ts(entry.ts)
            if ts is not None and ts.date() == today:
                used += 1
    except Exception:
        logger.debug("Failed to count human notifications", exc_info=True)
    return used, max(0, per_day - used)


__all__ = [
    "build_digest",
    "extract_objectives",
    "human_quota",
    "parse_digest_command",
    "previous_heartbeat_start",
    "read_digest_state",
    "render_digest_command",
    "render_initiatives",
    "render_wake_reason",
    "task_snapshot",
]
