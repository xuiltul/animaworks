from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Validation and presentation helpers for task ``waiting_for`` declarations."""

import re
from datetime import datetime
from typing import Any

from core.i18n import t

WAITING_KINDS = frozenset({"task", "time", "message", "external"})
_WAKE_KINDS = frozenset({"task", "time"})


_PR_REF = re.compile(
    r"(?<![a-z0-9_./-])(?:https://github\.com/([a-z0-9_.-]+/[a-z0-9_.-]+)/pull/|([a-z0-9_.-]+/[a-z0-9_.-]+)#)([0-9]+)(?![a-z0-9_])",
    re.IGNORECASE | re.ASCII,
)


def _pr_keys(ref: str) -> set[str]:
    return {f"{url_repo or repo}#{number}".casefold() for url_repo, repo, number in _PR_REF.findall(ref)}


def github_wait_key(ref: str) -> str | None:
    """Accept one unambiguous repository-qualified PR identity, including in legacy wait text."""
    keys = _pr_keys(ref)
    return keys.pop() if len(keys) == 1 else None


def _iso(value: Any) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError("waiting_for.until is required for kind='time'")
    try:
        datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("waiting_for.until must be an ISO8601 timestamp") from exc
    return text


def normalize_waiting_for(value: Any, status: str | None) -> dict[str, str]:
    """Validate a ``waiting_for`` declaration for a pending task.

    Keep the condition separate from an optional, routable PR identity.
    """
    if status != "pending":
        raise ValueError("waiting_for is only valid together with status='pending'")
    if not isinstance(value, dict):
        raise ValueError("waiting_for must be an object")
    kind = value.get("kind")
    if not isinstance(kind, str) or kind not in WAITING_KINDS:
        raise ValueError("waiting_for.kind must be one of task, time, message, external")
    until = value.get("until")
    pr = value.get("pr")
    if pr is not None and (kind != "external" or not isinstance(pr, str) or not _PR_REF.fullmatch(pr.strip())):
        raise ValueError(t("task_wait.invalid_pr"))
    if kind == "time":
        return {"kind": "time", "until": _iso(until)}
    ref = value.get("ref", pr)
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError("waiting_for.ref is required")
    ref = ref.strip()
    if kind == "message" and ref.startswith("thread:") and not re.fullmatch(r"thread:\S+", ref):
        raise ValueError(t("task_wait.invalid_thread"))
    if kind == "external" and ref.startswith("job:"):
        if pr is not None or not re.fullmatch(r"job:[a-f0-9]{32}", ref):
            raise ValueError("Invalid job ref")
        return {"kind": kind, "ref": ref, "until": _iso(until)}
    if kind == "external":
        key = github_wait_key(pr.strip()) if pr is not None else github_wait_key(ref)
        if key:
            if pr is not None and _pr_keys(ref) - {key}:
                raise ValueError(t("task_wait.invalid_pr"))
            return {"kind": kind, "ref": ref, "pr": key}
    return {"kind": str(kind), "ref": ref}


def is_wakeable(waiting_for: Any) -> bool:
    return isinstance(waiting_for, dict) and (
        waiting_for.get("kind") in _WAKE_KINDS
        or (waiting_for.get("kind") == "external" and str(waiting_for.get("ref")).startswith("job:"))
    )


def _time_label(value: Any) -> str:
    text = str(value or "")
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).strftime("%m/%d %H:%M")
    except ValueError:
        return text


def waiting_target(waiting_for: dict[str, Any]) -> str:
    """Describe what a task is waiting for, without the display prefix."""
    kind = waiting_for.get("kind")
    ref = str(waiting_for.get("ref") or "")
    if kind == "task":
        return t("task_wait.target_task", ref=ref)
    if kind == "time":
        return t("task_wait.target_time", until=_time_label(waiting_for.get("until")))
    if kind == "message":
        return t("task_wait.target_message", ref=ref)
    if (pr := waiting_for.get("pr")) and pr != github_wait_key(ref):
        ref = f"{pr} · {ref}"
    return t("task_wait.target_external", ref=ref)


def waiting_label(waiting_for: Any) -> str | None:
    """Return a one-line display label such as ``待ち: タスク abc の完了``."""
    if not isinstance(waiting_for, dict) or waiting_for.get("kind") not in WAITING_KINDS:
        return None
    return t("task_wait.label", target=waiting_target(waiting_for))
