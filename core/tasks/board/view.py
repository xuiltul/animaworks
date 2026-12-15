"""Single TaskBoard view built directly from the canonical TaskStore.

There is no separate presentation metadata: every row is derived from the ``tasks``
and ``task_aliases`` tables. Delegated work appears as a ``WAITING`` row only
while its canonical task is still active, so a completed delegation cannot leave a
'ghost waiting' card behind.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from core.tasks.board.models import BoardColumn, BoardRow, Readiness
from core.tasks.board.tasks import TaskStore

_TERMINAL_STATUSES = frozenset({"done", "cancelled"})


def _readiness(row: dict[str, Any]) -> Readiness | None:
    if row.get("waiting") or row.get("status") == "delegated":
        return "delegated"
    if row.get("status") != "pending":
        return None
    wait = (row.get("meta") or {}).get("waiting_for")
    if isinstance(wait, dict):
        if wait.get("kind") == "message":
            return "message"
        if row.get("wake_kind"):
            return "automatic" if row.get("executable") else "blocked"
        return "external" if wait.get("kind") == "external" else "blocked"
    if row.get("blocked_by"):
        return "automatic" if row.get("ready") else "blocked"
    if not row.get("executable"):
        return "backlog"
    return "ready" if row.get("ready") else "blocked"


def _status_to_column(status: str, waiting: bool) -> BoardColumn:
    if waiting:
        return BoardColumn.WAITING
    if status == "pending":
        return BoardColumn.TODO
    if status == "in_progress":
        return BoardColumn.RUNNING
    return BoardColumn.DONE


def _sort_key(row: BoardRow) -> tuple:
    column_rank = {
        BoardColumn.TODO: 0,
        BoardColumn.RUNNING: 1,
        BoardColumn.WAITING: 2,
        BoardColumn.DONE: 3,
    }[row.column]
    # Human-sourced first, then oldest update.
    return (column_rank, 0 if row.source == "human" else 1, row.updated_at)


def list_board(
    store: TaskStore,
    *,
    owner: str | None = None,
    viewer: str | None = None,
    all_viewers: bool = False,
    history_limit: int = 0,
    q: str | None = None,
) -> list[BoardRow]:
    """Return the unified board view: active canonical rows plus optional history.

    ``owner`` filters canonical rows to one anima; ``viewer`` adds that anima's
    alias rows; ``all_viewers`` adds every viewer's alias rows. ``history_limit``
    appends that many most-recent terminal rows under ``DONE``.
    """
    rows = store.board_rows(anima=owner, viewer=viewer, all_viewers=all_viewers)
    if history_limit > 0:
        rows.extend(store.history_rows(owner, history_limit))

    board: list[BoardRow] = []
    for row in rows:
        status = row.get("status") or "pending"
        waiting = bool(row.get("waiting"))
        readiness = _readiness(row)
        board.append(
            BoardRow(
                anima_name=row["anima"],
                task_id=row.get("task_id") or row["canonical_task_id"],
                canonical_task_id=row["canonical_task_id"],
                assignee=row.get("assignee"),
                source=row.get("source"),
                summary=row.get("summary"),
                original_instruction=row.get("original_instruction"),
                queue_status=status,
                relay_chain=list(row.get("relay_chain") or []),
                meta=dict(row.get("meta") or {}),
                updated_at=row.get("updated_at") or "",
                column=_status_to_column(status, readiness not in (None, "ready", "backlog")),
                readiness=readiness,
                blocked_by=row.get("blocked_by") or [],
                visibility="archived" if status in _TERMINAL_STATUSES else "active",
                waiting=waiting,
                delegated_by=row.get("alias_viewer") if waiting else None,
                lease=row.get("lease"),
            )
        )

    if q:
        needle = q.casefold()
        board = [
            row
            for row in board
            if any(
                needle in text.casefold()
                for text in (
                    row.task_id,
                    row.canonical_task_id,
                    row.summary or "",
                    row.original_instruction or "",
                    str(row.meta.get("waiting_for") or ""),
                    *row.blocked_by,
                )
            )
        ]

    done_rows = [row for row in board if row.column == BoardColumn.DONE]
    active_rows = [row for row in board if row.column != BoardColumn.DONE]
    active_rows.sort(key=_sort_key)
    done_rows.sort(key=lambda row: row.updated_at, reverse=True)  # newest first
    board = active_rows + done_rows
    return board


def summarize_board(store: TaskStore, anima_names: Iterable[str]) -> dict[str, int]:
    """Count active canonical work without double-counting delegations.

    ``pending`` / ``in_progress`` count canonical rows only; ``delegated`` counts
    alias (WAITING) rows whose canonical task is still active (a reference
    count); ``total_active`` is the sum of canonical active rows.
    """
    summary = dict.fromkeys(
        (
            "pending",
            "in_progress",
            "delegated",
            "total_active",
            "ready",
            "backlog",
            "automatic",
            "external",
            "message",
            "blocked",
        ),
        0,
    )
    names = set(anima_names)
    for row in store.board_rows(all_viewers=True):
        if row.get("waiting"):
            if row.get("alias_viewer") in names:
                summary["delegated"] += 1
            continue
        if row["anima"] not in names:
            continue
        if row.get("status") == "pending":
            summary["pending"] += 1
            summary[_readiness(row)] += 1
        elif row.get("status") == "in_progress":
            summary["in_progress"] += 1
    summary["total_active"] = summary["pending"] + summary["in_progress"]
    return summary
