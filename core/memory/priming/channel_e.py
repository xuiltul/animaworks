from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.

"""Channel E: Heartbeat overflow and completed task notices."""

import asyncio
import logging
from datetime import datetime, timedelta
from pathlib import Path

from core.config.file_access_policy import find_denied_root, load_denied_roots
from core.i18n import t
from core.memory.priming.items import ItemizedMemory, MemoryItem, render_items
from core.time_utils import now_local

logger = logging.getLogger("animaworks.priming")


def _resolved_readable_path(path: Path, denied_roots: tuple[Path, ...]) -> Path | None:
    """Resolve a prompt source and reject explicit deny roots before use."""
    if not denied_roots:
        return path
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError):
        return None
    return resolved if find_denied_root(resolved, denied_roots) is None else None


async def channel_e_pending_tasks(anima_dir: Path) -> str:
    """Collect overflow and result notices. Heartbeat owns the queue snapshot."""
    items: list[MemoryItem] = []
    denied_roots = load_denied_roots(anima_dir)
    unresolved_queue_path = anima_dir / "state" / "task_queue.jsonl"
    queue_path = _resolved_readable_path(unresolved_queue_path, denied_roots)
    if denied_roots and unresolved_queue_path.is_symlink():
        queue_path = None

    from core.tasks.board.tasks import task_database_path

    task_store_path = _resolved_readable_path(task_database_path(anima_dir), denied_roots)

    from core.tasks.queue import TaskQueueManager

    manager = TaskQueueManager(anima_dir, read_only=True) if queue_path and task_store_path else None
    # ── Overflow inbox summary ──
    overflow_dir = _resolved_readable_path(anima_dir / "state" / "overflow_inbox", denied_roots)
    if overflow_dir is not None and overflow_dir.is_dir():
        try:
            files = sorted(
                [
                    resolved
                    for f in overflow_dir.iterdir()
                    if f.suffix == ".md" and (resolved := _resolved_readable_path(f, denied_roots)) is not None
                ],
                key=lambda f: f.name,
                reverse=True,
            )
            if files:
                items.append(
                    MemoryItem("overflow", "overflow", t("dedup.overflow_inbox_summary", count=len(files)), rank=1)
                )
        except Exception:
            logger.debug("Channel E: overflow_inbox read failed", exc_info=True)

    results_dir = _resolved_readable_path(anima_dir / "state" / "task_results", denied_roots)
    if results_dir is not None and results_dir.is_dir():
        try:
            now = now_local()
            result_files = []
            readable_result_files = [
                resolved
                for candidate in results_dir.glob("*.md")
                if (resolved := _resolved_readable_path(candidate, denied_roots)) is not None
            ]
            canonical_ids: dict[Path, str] = {}
            if manager is not None:
                refs = await asyncio.to_thread(
                    manager.store.recent_result_refs, anima_dir.name, since=now - timedelta(hours=24)
                )
                for task_id, token in refs:
                    candidate = results_dir / task_id / f"{token}.md"
                    resolved = _resolved_readable_path(candidate, denied_roots)
                    if resolved is not None and resolved.is_relative_to(results_dir.resolve()) and resolved.is_file():
                        readable_result_files.append(resolved)
                        canonical_ids[resolved] = task_id
            for rf in sorted(readable_result_files, key=lambda p: p.stat().st_mtime, reverse=True):
                if _should_show_task_result(rf, now):
                    result_files.append(rf)
                if len(result_files) >= 5:
                    break
            if result_files:
                for rf in result_files:
                    try:
                        content = rf.read_text(encoding="utf-8").strip()
                        task_id = canonical_ids.get(rf, rf.stem)
                        preview = " ".join(content.split())[:80]
                        items.append(MemoryItem("pending_tasks", task_id, f"- [{task_id}] {preview}", rank=-len(items)))
                    except Exception:
                        logger.debug("Channel E: failed to read %s", rf.name, exc_info=True)
        except Exception:
            logger.debug("Channel E: task_results read failed", exc_info=True)

    return render_task_notices(items)


def render_task_notices(items: list[MemoryItem]) -> str:
    parts = []
    results = []
    for item in items:
        (parts if item.source == "overflow" else results).append(item)
    text = render_items(parts, "")
    completed = render_items(results, t("priming.completed_bg_tasks_header"))
    return ItemizedMemory("\n".join(filter(None, (text, completed))), items)


def _should_show_task_result(result_file: Path, now: datetime) -> bool:
    """Return whether a task_results entry is fresh enough for Channel E injection."""
    try:
        result_mtime = result_file.stat().st_mtime
    except OSError:
        return False
    modified_at = datetime.fromtimestamp(result_mtime, tz=now.tzinfo)
    return now - modified_at <= timedelta(hours=24)
