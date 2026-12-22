from __future__ import annotations

from core.platform.env import anima_dir_env

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""CLI subcommand for task queue management (A1 mode).

Usage via animaworks-tool:
    animaworks-tool task add --source human --instruction "..." --assignee rin
    animaworks-tool task update --task-id abc123 --status done
    animaworks-tool task list [--status pending]
"""

import argparse
import json
import re
import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

from cli._anima_tool import run_and_print


def cmd_task(args: argparse.Namespace) -> None:
    """Dispatch task subcommand."""
    sub = getattr(args, "task_command", None)
    if sub == "board":
        _cmd_board(args)
        return
    if sub == "autonomy":
        _cmd_autonomy(args)
        return
    if sub == "show":
        _cmd_show(args)
        return
    if sub in {"claim", "release", "done", "cancel", "note"}:
        _cmd_lease_action(args)
        return
    if sub == "update":
        _cmd_update(args)
        return
    if sub == "resume":
        _cmd_resume(args)
        return
    if sub == "list":
        _cmd_list(args)
        return

    anima_dir_str = anima_dir_env() or ""
    if not anima_dir_str:
        print(
            "Error: ANIMAWORKS_ANIMA_DIR not set.\n"
            "`animaworks-tool task` runs inside an anima's tool context (the server sets this variable).\n"
            "To hand work to an anima from outside, use:\n"
            '  animaworks send <your-name> <anima> "<instruction>"',
            file=sys.stderr,
        )
        sys.exit(1)

    anima_dir = Path(anima_dir_str)
    if not anima_dir.is_dir():
        print(f"Error: anima_dir not found: {anima_dir}", file=sys.stderr)
        sys.exit(1)

    if sub == "add":
        from core.tasks.queue import TaskQueueManager

        _cmd_add(args, TaskQueueManager(anima_dir))
    else:
        print(
            "Usage: animaworks-tool task {board|autonomy|show|claim|release|done|cancel|note|add|update|resume|list}",
            file=sys.stderr,
        )
        sys.exit(1)


def _get_task_store(*, read_only: bool = False):
    from core.tasks.board.board_actions import get_task_store

    return get_task_store(read_only=read_only)


def _find_task_matches(store, task_id: str, owner: str | None = None) -> list[dict]:
    from core.tasks.board.board_actions import find_task_matches

    return find_task_matches(store, task_id, owner)


def _resolve_task(store, task_id: str) -> dict:
    from core.tasks.board.board_actions import BoardActionError, resolve_task

    try:
        return resolve_task(store, task_id)
    except BoardActionError as exc:
        print(f"Error: {exc.message}", file=sys.stderr)
        sys.exit(exc.exit_code)


def _task_details(store, match: dict) -> dict:
    owner, task_id = match["anima"], match["task_id"]
    with store.reader() as db:
        row = db.execute(
            "SELECT t.input_json IS NOT NULL AS has_input, t.ready, w.until, "
            "json_extract(t.entry_json, '$.status') AS status, t.archived "
            "FROM tasks t LEFT JOIN task_waits w ON w.anima=t.anima AND w.task_id=t.task_id AND w.kind='time' "
            "WHERE t.anima=? AND t.task_id=?",
            (owner, task_id),
        ).fetchone()
        execution = {
            "has_input": bool(row["has_input"]),
            "ready": bool(row["ready"]),
            "timer_until": row["until"],
            "scheduled": bool(
                row["has_input"]
                and row["until"]
                and not row["ready"]
                and row["status"] == "pending"
                and not row["archived"]
            ),
        }
        attempts = [
            dict(row)
            for row in db.execute(
                "SELECT number,started_at,ended_at,stop_kind,result_ref FROM task_attempts "
                "WHERE anima=? AND task_id=? ORDER BY number",
                (owner, task_id),
            )
        ]
        aliases = [
            dict(row)
            for row in db.execute(
                "SELECT viewer,alias FROM task_aliases WHERE anima=? AND task_id=? ORDER BY viewer,alias",
                (owner, task_id),
            )
        ]
    return {
        "requested_id": match["requested_id"],
        "owner": owner,
        "task_id": task_id,
        "entry": match["entry"],
        "execution": execution,
        "attempts": attempts,
        "lease": store.get_lease(owner, task_id),
        "aliases": aliases,
    }


def _parse_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    except (TypeError, ValueError):
        return None


def _format_age(value: str | None, now: datetime | None = None) -> str:
    updated = _parse_timestamp(value)
    if updated is None:
        return "?"
    seconds = max(0, int(((now or datetime.now(UTC)) - updated).total_seconds()))
    if seconds >= 86400:
        return f"{seconds // 86400}d"
    if seconds >= 3600:
        return f"{seconds // 3600}h"
    if seconds >= 60:
        return f"{seconds // 60}m"
    return f"{seconds}s"


def _remaining_lease(expires_at: str, now: datetime | None = None) -> str:
    expiry = _parse_timestamp(expires_at)
    if expiry is None:
        return "?"
    seconds = max(0, int((expiry - (now or datetime.now(UTC))).total_seconds()))
    if seconds >= 3600:
        return f"{seconds // 3600}h"
    if seconds >= 60:
        return f"{seconds // 60}m"
    return f"{seconds}s"


def _cmd_board(args: argparse.Namespace) -> None:
    from core.paths import get_animas_dir

    store = _get_task_store(read_only=True)
    actor_dir = anima_dir_env() or ""
    if actor_dir and not Path(actor_dir).is_dir():
        print(f"Error: anima_dir not found: {actor_dir}", file=sys.stderr)
        sys.exit(1)
    actor = Path(actor_dir).name if actor_dir else None
    requested_owner = getattr(args, "anima", None)
    all_owners = bool(getattr(args, "all", False))
    if requested_owner:
        owner_filter = requested_owner
        viewer = requested_owner
    elif all_owners or actor is None:
        owner_filter = None
        viewer = None
    else:
        owner_filter = actor
        viewer = actor
    if viewer and not (get_animas_dir() / viewer).is_dir():
        print(f"Error: anima_dir not found: {get_animas_dir() / viewer}", file=sys.stderr)
        sys.exit(1)

    rows = store.board_rows(anima=owner_filter, viewer=viewer)
    now = datetime.now(UTC)
    stale_days = getattr(args, "stale", None)
    if stale_days is not None:
        if stale_days < 0:
            print("Error: --stale must be non-negative", file=sys.stderr)
            sys.exit(2)
        cutoff = now - timedelta(days=stale_days)
        rows = [
            row
            for row in rows
            if (updated := _parse_timestamp(row.get("updated_at") or row.get("ts"))) is not None and updated <= cutoff
        ]

    def group(row: dict) -> int:
        if row.get("waiting") or row.get("status") == "delegated":
            return 2
        return 0 if row.get("status") == "in_progress" else 1

    min_time = datetime.min.replace(tzinfo=UTC)
    rows.sort(
        key=lambda row: (
            group(row),
            0 if row.get("source") == "human" else 1,
            _parse_timestamp(row.get("updated_at") or row.get("ts")) or min_time,
            row.get("task_id", ""),
        )
    )
    counts = {
        "todo": sum(1 for row in rows if group(row) == 1),
        "running": sum(1 for row in rows if group(row) == 0),
        "waiting": sum(1 for row in rows if group(row) == 2),
    }
    limit = getattr(args, "limit", 50)
    if limit < 1:
        print("Error: --limit must be at least 1", file=sys.stderr)
        sys.exit(2)
    visible, more = rows[:limit], max(0, len(rows) - limit)
    if getattr(args, "json", False):
        print(json.dumps({"counts": counts, "tasks": visible, "more": more}, ensure_ascii=False, indent=2))
        return
    print(f"todo {counts['todo']} / running {counts['running']} / waiting {counts['waiting']}")
    from core.tasks.waiting import waiting_label

    for row in visible:
        state = "waiting" if group(row) == 2 else ("running" if group(row) == 0 else "todo")
        lease = row.get("lease")
        lock = f"{lease['holder']} ({_remaining_lease(lease['expires_at'], now)})" if lease else "-"
        summary = str(row.get("summary", "")).replace("\n", " ")[:80]
        age = _format_age(row.get("updated_at") or row.get("ts"), now)
        label = waiting_label((row.get("meta") or {}).get("waiting_for"))
        suffix = f"  {label}" if label else ""
        print(f"{row['task_id']}  {row['anima']}  {state}  {age}  {lock}  {summary}{suffix}")
    if more:
        print(f"… {more} more (use --limit)")


def _cmd_show(args: argparse.Namespace) -> None:
    store = _get_task_store(read_only=True)
    task_id = args.task_id
    owner_filter = getattr(args, "anima", None)
    matches = _find_task_matches(store, task_id, owner_filter)
    if not matches:
        print(f"Error: task not found: {task_id}", file=sys.stderr)
        sys.exit(1)
    if len(matches) > 1:
        owners = ", ".join(f"{item['anima']}/{item['task_id']}" for item in matches)
        print(f"Error: task ID is ambiguous ({owners}); specify --anima OWNER", file=sys.stderr)
        sys.exit(2)
    details = _task_details(store, matches[0])
    if getattr(args, "json", False):
        print(json.dumps(details, ensure_ascii=False, indent=2))
        return
    entry = details["entry"]
    print(f"Task: {details['requested_id']} (owner: {details['owner']}, canonical ID: {details['task_id']})")
    print(f"Summary: {entry.get('summary', '')}")
    print(f"Status: {entry.get('status', '')}  Assignee: {entry.get('assignee', '')}")
    from core.tasks.waiting import waiting_label

    label = waiting_label((entry.get("meta") or {}).get("waiting_for"))
    if label:
        print(label)
    execution = details["execution"]
    if execution["scheduled"]:
        print(f"Automatic execution scheduled: {execution['timer_until']}")
    elif entry.get("status") == "pending" and not execution["has_input"]:
        print("Tracking only: no saved execution input. A timer cannot start this task.")
    elif (entry.get("meta") or {}).get("waiting_for", {}).get("kind") == "time":
        print("Warning: automatic execution is not scheduled.")
    print(f"Created: {entry.get('ts', '')}  Updated: {entry.get('updated_at', '')}")
    print("Original instruction:")
    print(entry.get("original_instruction", ""))
    print("Meta:")
    print(json.dumps(entry.get("meta", {}), ensure_ascii=False, indent=2))
    print("Attempts:")
    print(json.dumps(details["attempts"], ensure_ascii=False, indent=2))
    print(f"Lease: {json.dumps(details['lease'], ensure_ascii=False) if details['lease'] else '-'}")
    print("Delegator aliases:")
    print(json.dumps(details["aliases"], ensure_ascii=False, indent=2))


def _parse_ttl(value: str) -> int:
    match = re.fullmatch(r"(\d+)([smh])", value.strip().lower())
    if not match:
        raise ValueError("TTL must use seconds, minutes, or hours (for example 30m)")
    amount = int(match.group(1))
    seconds = amount * {"s": 1, "m": 60, "h": 3600}[match.group(2)]
    if seconds <= 0 or seconds > 4 * 3600:
        raise ValueError("TTL must be greater than 0 and no more than 4h")
    return seconds


def _actor() -> str:
    actor_dir = anima_dir_env() or ""
    if not actor_dir:
        return "human"
    path = Path(actor_dir)
    if not path.is_dir():
        print(f"Error: anima_dir not found: {path}", file=sys.stderr)
        sys.exit(1)
    return path.name


def _post_board_action(payload: dict) -> dict:
    """Run the action on the host when the sandbox cannot write the task DB."""
    import httpx

    from core.internal_api import internal_api_headers
    from core.platform.env import server_url

    response = httpx.post(
        f"{server_url()}/api/internal/task-board-action",
        json=payload,
        headers=internal_api_headers(),
        timeout=60.0,
    )
    response.raise_for_status()
    return response.json()


def _cmd_lease_action(args: argparse.Namespace) -> None:
    from core.tasks.board.board_actions import BoardActionError, run_board_action
    from core.tasks.dispatch import is_task_permission_error

    as_json = getattr(args, "json", False)
    action = args.task_command
    ttl_seconds = None
    if action == "claim":
        try:
            ttl_seconds = _parse_ttl(args.ttl)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(2)
    text = {"note": getattr(args, "text", None), "done": getattr(args, "note", None)}.get(
        action, getattr(args, "reason", None)
    )
    payload = {"actor": _actor(), "action": action, "task_id": args.task_id, "ttl_seconds": ttl_seconds, "text": text}

    try:
        result = run_board_action(**payload)
    except BoardActionError as exc:
        _exit_board_error(exc.message, exc.exit_code, exc.payload, as_json)
    except Exception as exc:
        if not is_task_permission_error(exc):
            raise
        try:
            response = _post_board_action(payload)
        except Exception as post_exc:
            print(f"Error: task DB is read-only here and the server fallback failed: {post_exc}", file=sys.stderr)
            sys.exit(3)
        if not response.get("ok"):
            _exit_board_error(
                str(response.get("error", "board action failed")),
                int(response.get("exit_code", 1)),
                response.get("payload"),
                as_json,
            )
        result = response["result"]

    if result.get("warning"):
        print(f"Warning: {result['warning']}", file=sys.stderr)
    if as_json:
        print(json.dumps({k: v for k, v in result.items() if k != "message"}, ensure_ascii=False, indent=2))
    else:
        print(result["message"])


def _exit_board_error(message: str, exit_code: int, payload: dict | None, as_json: bool) -> None:
    if as_json and payload is not None:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print(f"Error: {message}" if not message.startswith("Lease held") else message, file=sys.stderr)
    sys.exit(exit_code)


def _cmd_add(args: argparse.Namespace, manager) -> None:
    from core.org.workspace import resolve_workspace
    from core.tasks.dispatch import publish_tasks
    from core.tasks.queue import normalize_task_queue_fields

    source = getattr(args, "source", "anima")
    try:
        instruction, assignee, summary = normalize_task_queue_fields(
            getattr(args, "instruction", ""),
            getattr(args, "assignee", ""),
            getattr(args, "summary", None),
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    relay_chain_raw = getattr(args, "relay_chain", None)
    relay_chain = relay_chain_raw.split(",") if relay_chain_raw else []
    workspace_raw = getattr(args, "workspace", None)

    # 1-1: This CLI only adds to your own queue. Foreign assignees would land
    # in another anima's ledger while the descriptor is written to this one.
    anima_name = manager.anima_dir.name
    if assignee != anima_name:
        print(
            f"Error: --assignee must be '{anima_name}'. This command only adds tasks to your own queue.\n"
            "To hand work to another anima, use the delegate_task tool instead.",
            file=sys.stderr,
        )
        sys.exit(2)

    # 1-3: optional workspace resolution
    resolved_wd = ""
    if workspace_raw:
        try:
            resolved_wd = str(resolve_workspace(workspace_raw))
        except ValueError as e:
            print(f"Error: workspace resolution failed: {e}", file=sys.stderr)
            sys.exit(2)

    submitted_by = relay_chain[0] if relay_chain else anima_name
    task_desc = {
        "task_type": "llm",
        "task_id": uuid.uuid4().hex[:12],
        "title": summary,
        "description": instruction,
        "context": "",
        "acceptance_criteria": [],
        "constraints": [],
        "file_paths": [],
        "submitted_by": submitted_by,
        "submitted_at": datetime.now(UTC).isoformat(),
        "reply_to": submitted_by,
        "source": "cli",
        "working_directory": resolved_wd,
        "model": "",
    }
    run_at = getattr(args, "run_at", None)
    if run_at is not None:
        task_desc["waiting_for"] = {"kind": "time", "until": run_at}
    try:
        entry = publish_tasks(manager.anima_dir, [task_desc], source=source, meta={"relay_chain": relay_chain})[0]
    except Exception as e:
        print(f"Error: failed to submit task: {e}", file=sys.stderr)
        sys.exit(3)

    result = entry.model_dump()
    result["executable"] = True
    result["note"] = (
        f"Queued for automatic execution at or after {run_at}"
        if run_at
        else "picked up by the pending watcher within a few seconds"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _cmd_update(args: argparse.Namespace) -> None:
    status = getattr(args, "status", None)
    scope_note = getattr(args, "scope_note", None)
    tool_args: dict = {
        "task_id": getattr(args, "task_id", ""),
    }
    if status:
        tool_args["status"] = status
    summary = getattr(args, "summary", None)
    if summary is not None:
        tool_args["summary"] = summary
    kind = getattr(args, "waiting_for_kind", None)
    ref = getattr(args, "waiting_for_ref", None)
    pr = getattr(args, "waiting_for_pr", None)
    until = getattr(args, "waiting_for_until", None)
    if kind or ref or until or pr:
        wait: dict[str, str] = {"kind": kind or ("external" if pr else "")}
        if ref:
            wait["ref"] = ref
        if pr:
            wait["pr"] = pr
        if until:
            wait["until"] = until
        tool_args["waiting_for"] = wait
    if scope_note is not None:
        tool_args["scope_note"] = scope_note
    run_and_print("update_task", tool_args)


def _cmd_resume(args: argparse.Namespace) -> None:
    """Requeue a task through update_task using its saved execution input."""
    run_and_print(
        "update_task",
        {
            "task_id": getattr(args, "task_id", ""),
            "status": "pending",
            "resume": True,
        },
    )


def _cmd_list(args: argparse.Namespace) -> None:
    tool_args: dict = {"detail": True}
    if ids := getattr(args, "task_ids", None):
        tool_args["task_ids"] = ids
    if ref := getattr(args, "waiting_ref", None):
        tool_args["waiting_ref"] = ref
    status_filter = getattr(args, "status", None)
    if status_filter:
        tool_args["status"] = status_filter
    run_and_print("list_tasks", tool_args)


def _cmd_autonomy(args: argparse.Namespace) -> None:
    """Print a read-only autonomy report for the selected period."""
    from core.i18n import t
    from core.paths import get_data_dir
    from core.tasks.autonomy_report import DEFAULT_DAYS, build_autonomy_report

    days = getattr(args, "days", DEFAULT_DAYS)
    if days < 1:
        print(t("cli.task_autonomy_days_invalid"), file=sys.stderr)
        sys.exit(2)
    try:
        report = build_autonomy_report(get_data_dir(), days=days, anima=getattr(args, "anima", None))
    except Exception as exc:
        print(f"Error: failed to build autonomy report: {exc}", file=sys.stderr)
        sys.exit(1)

    if getattr(args, "json", False):
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    _print_autonomy_report(report)


def _print_autonomy_report(report: dict) -> None:
    from core.i18n import t

    print(t("cli.task_autonomy_title", days=report["days"]))
    print(t("cli.task_autonomy_period", since=report["since"], until=report["until"]))
    print()
    if not report["animas"]:
        print(t("cli.task_autonomy_no_animas"))
        return

    print(t("cli.task_autonomy_table_header"))
    print("|" + "---|" * 14)
    for name, anima_report in report["animas"].items():
        print(_autonomy_row(name, anima_report))
    print(_autonomy_row(t("cli.task_autonomy_total"), report["totals"]))

    print()
    print(t("cli.task_autonomy_dm_title"))
    top_tasks = report["totals"]["round_trips"]["top_task_ids"]
    if not top_tasks:
        print(t("cli.task_autonomy_dm_empty"))
        return
    print(t("cli.task_autonomy_dm_header"))
    print("|---|---|---|")
    for item in top_tasks:
        print(f"| {item['task_id']} | {item['anima']} | {item['count']} |")


def _autonomy_row(label: str, report: dict) -> str:
    starts = report["task_starts"]
    launches = report["launch_counts"]
    discretion = report["discretion"]
    round_trips = report["round_trips"]
    launch_breakdown = "/".join(str(launches[kind]) for kind in ("heartbeat", "cron", "inbox", "chat", "task_exec"))
    median_value = round_trips["median"]
    values = [
        label,
        str(starts["self"]),
        str(starts["delegated"]),
        str(starts["human"]),
        str(starts["unknown"]),
        _format_ratio(report["spontaneity_ratio"]),
        launch_breakdown,
        str(discretion["delegated_cancelled"]),
        str(discretion["scope_notes"]),
        str(discretion["waiting_for"]),
        _format_ratio(report["cost"]["cost_share"]),
        _format_ratio(report["launch_share"]),
        "—" if median_value is None else f"{median_value:.1f}",
        str(round_trips["max"]),
    ]
    return "| " + " | ".join(values) + " |"


def _format_ratio(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.1f}%"


def register_task_command(subparsers) -> None:
    """Register the task subcommand under animaworks-tool."""
    from core.i18n import t

    p_task = subparsers.add_parser("task", help="Manage persistent task queue")
    task_sub = p_task.add_subparsers(dest="task_command")

    # Read-only board inspection is also available to human operators without an anima context.
    p_board = task_sub.add_parser("board", help="List active tasks across the task board")
    board_scope = p_board.add_mutually_exclusive_group()
    board_scope.add_argument("--anima", default=None, help="Show an owner's tasks and delegated work")
    board_scope.add_argument("--all", action="store_true", help="Show all owners")
    p_board.add_argument("--stale", type=float, default=None, help="Only tasks older than DAYS")
    p_board.add_argument("--limit", type=int, default=50, help="Maximum rows (default: 50)")
    p_board.add_argument("--json", action="store_true", help="Emit JSON")

    p_show = task_sub.add_parser("show", help="Show complete task details")
    p_show.add_argument("task_id", help="Task ID or delegator alias")
    p_show.add_argument("--anima", default=None, help="Disambiguate by task owner")
    p_show.add_argument("--json", action="store_true", help="Emit JSON")

    p_claim = task_sub.add_parser("claim", help="Acquire a time-limited task lease")
    p_claim.add_argument("task_id")
    p_claim.add_argument("--ttl", default="30m", help="Lease duration up to 4h (default: 30m)")
    p_claim.add_argument("--json", action="store_true", help="Emit JSON")

    p_release = task_sub.add_parser("release", help="Release your task lease")
    p_release.add_argument("task_id")
    p_release.add_argument("--json", action="store_true", help="Emit JSON")

    p_done = task_sub.add_parser("done", help="Mark a task done")
    p_done.add_argument("task_id")
    p_done.add_argument("--note", required=True)
    p_done.add_argument("--json", action="store_true", help="Emit JSON")

    p_cancel = task_sub.add_parser("cancel", help="Cancel a task")
    p_cancel.add_argument("task_id")
    p_cancel.add_argument("--reason", required=True)
    p_cancel.add_argument("--json", action="store_true", help="Emit JSON")

    p_note = task_sub.add_parser("note", help="Append a note to a task")
    p_note.add_argument("task_id")
    p_note.add_argument("text")
    p_note.add_argument("--json", action="store_true", help="Emit JSON")

    # task add
    p_add = task_sub.add_parser(
        "add",
        help="Publish executable TaskExec work; unlike backlog_task, this is not tracking-only",
        description="Publishes an executable TaskExec task; backlog_task only queues tracking work.",
    )
    p_add.add_argument("--source", default="anima", choices=["human", "anima"])
    p_add.add_argument("--instruction", required=True, help="Original instruction text")
    p_add.add_argument("--assignee", required=True, help="Assignee anima name")
    p_add.add_argument("--summary", default=None, help="1-line summary (default: instruction[:100])")
    p_add.add_argument(
        "--run-at", help="Queue for automatic execution at or after a future ISO8601 timestamp with timezone"
    )
    p_add.add_argument("--relay-chain", default=None, help="Comma-separated relay chain")
    p_add.add_argument("--workspace", default=None, help="Workspace alias or path for the task's working_directory")

    # task update
    p_update = task_sub.add_parser("update", help="Update task status")
    p_update.add_argument("--task-id", required=True, help="Task ID")
    p_update.add_argument(
        "--status",
        default=None,
        help="Status to declare (optional only when --scope-note is given; retired statuses are rejected)",
    )
    p_update.add_argument("--summary", default=None, help="Updated summary")
    p_update.add_argument(
        "--waiting-for-kind",
        default=None,
        choices=["task", "time", "message", "external"],
        help="What a pending task waits for",
    )
    p_update.add_argument("--waiting-for-ref", default=None, help="Task ID, person, or free-text wait target")
    p_update.add_argument("--waiting-for-pr", help=t("schema.update_task.waiting_for_pr"))
    p_update.add_argument("--waiting-for-until", default=None, help="ISO8601 timestamp for kind=time")
    p_update.add_argument("--scope-note", default=None, help="Append a scope note and notify the requester")

    # task resume
    p_resume = task_sub.add_parser("resume", help="Requeue a task with its saved execution input")
    p_resume.add_argument("--task-id", required=True, help="Task ID")

    # task list
    p_list = task_sub.add_parser("list", help="List tasks")
    p_list.add_argument("--status", default=None, choices=["pending", "in_progress", "delegated", "done", "cancelled"])
    p_list.add_argument("--task-id", dest="task_ids", action="append", help=t("schema.update_task.task_id"))
    p_list.add_argument("--waiting-ref", help=t("cli.task_waiting_ref"))

    # task autonomy
    p_autonomy = task_sub.add_parser("autonomy", help=t("cli.task_autonomy_help"))
    p_autonomy.add_argument("--days", type=int, default=7, help=t("cli.task_autonomy_days_help"))
    p_autonomy.add_argument("--json", action="store_true", help=t("cli.task_autonomy_json_help"))
    p_autonomy.add_argument("--anima", default=None, help=t("cli.task_autonomy_anima_help"))

    p_task.set_defaults(func=cmd_task)
