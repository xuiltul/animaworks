from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.

"""Task queue and submit_tasks tool schemas."""

from typing import Any

from core.i18n import t as _t


def _submit_tasks_tools() -> list[dict[str, Any]]:
    """Return submit_tasks tool schema list."""
    return [
        {
            "name": "submit_tasks",
            "description": _t("schema.submit_tasks.desc"),
            "parameters": {
                "type": "object",
                "properties": {
                    "batch_id": {
                        "type": "string",
                        "description": "Unique identifier for this batch of tasks",
                    },
                    "tasks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "task_id": {"type": "string"},
                                "resume": {
                                    "type": "boolean",
                                    "default": False,
                                    "description": _t("schema.submit_tasks.resume"),
                                },
                                "title": {"type": "string"},
                                "description": {"type": "string"},
                                "parallel": {"type": "boolean", "default": False},
                                "depends_on": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "default": [],
                                },
                                "acceptance_criteria": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "default": [],
                                },
                                "constraints": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "default": [],
                                },
                                "file_paths": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "default": [],
                                },
                                "context": {
                                    "type": "string",
                                    "description": "Background context for the task executor",
                                    "default": "",
                                },
                                "reply_to": {
                                    "type": "string",
                                    "description": "Name of the Anima to notify on completion (default: submitter)",
                                },
                                "model": {
                                    "type": "string",
                                    "description": _t("schema.submit_tasks.task_model"),
                                },
                                "workspace": {
                                    "type": "string",
                                    "description": "Workspace alias or alias#hash for the task's working directory",
                                    "default": "",
                                },
                            },
                            "required": ["task_id"],
                        },
                        "minItems": 1,
                    },
                },
                "required": ["batch_id", "tasks"],
            },
        },
    ]


SUBMIT_TASKS_TOOLS = _submit_tasks_tools


def _task_tools() -> list[dict[str, Any]]:
    return [
        {
            "name": "backlog_task",
            "description": _t("schema.backlog_task.desc"),
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "enum": ["human", "anima"],
                        "description": _t("schema.backlog_task.source"),
                    },
                    "original_instruction": {
                        "type": "string",
                        "description": _t("schema.backlog_task.original_instruction"),
                    },
                    "assignee": {
                        "type": "string",
                        "description": _t("schema.backlog_task.assignee"),
                    },
                    "summary": {
                        "type": "string",
                        "description": _t("schema.backlog_task.summary"),
                    },
                    "relay_chain": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": _t("schema.backlog_task.relay_chain"),
                    },
                },
                "required": ["source", "original_instruction", "assignee", "summary"],
            },
        },
        {
            "name": "update_task",
            "description": _t("schema.update_task.desc"),
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {
                        "type": "string",
                        "description": _t("schema.update_task.task_id"),
                    },
                    "status": {
                        "type": "string",
                        "enum": ["pending", "done", "cancelled"],
                        "description": _t("schema.update_task.status"),
                    },
                    "waiting_for": {
                        "type": "object",
                        "description": _t("schema.update_task.waiting_for"),
                        "properties": {
                            "kind": {
                                "type": "string",
                                "enum": ["task", "time", "message", "external"],
                                "description": _t("schema.update_task.waiting_for_kind"),
                            },
                            "ref": {
                                "type": "string",
                                "description": _t("schema.update_task.waiting_for_ref"),
                            },
                            "until": {
                                "type": "string",
                                "description": _t("schema.update_task.waiting_for_until"),
                            },
                        },
                        "required": ["kind"],
                    },
                    "scope_note": {
                        "type": "string",
                        "description": _t("schema.update_task.scope_note"),
                    },
                    "resume": {
                        "type": "boolean",
                        "description": _t("schema.update_task.resume"),
                    },
                    "summary": {
                        "type": "string",
                        "description": _t("schema.update_task.summary"),
                    },
                    "result": {
                        "type": "string",
                        "description": _t("schema.update_task.result"),
                    },
                },
                "required": ["task_id"],
            },
        },
        {
            "name": "list_tasks",
            "description": _t("schema.list_tasks.desc"),
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["pending", "in_progress", "done", "cancelled", "delegated"],
                        "description": _t("schema.list_tasks.status"),
                    },
                    "detail": {
                        "type": "boolean",
                        "description": _t("schema.list_tasks.detail"),
                    },
                },
            },
        },
    ]


def _heartbeat_tools() -> list[dict[str, Any]]:
    """Return heartbeat_done (heartbeat sessions) and review_initiative (supervisors)."""
    return [
        {
            "name": "heartbeat_done",
            "description": _t("schema.heartbeat_done.desc"),
            "parameters": {
                "type": "object",
                "properties": {
                    "outcome": {
                        "type": "string",
                        "enum": ["initiative", "followup", "prep", "none"],
                        "description": _t("schema.heartbeat_done.outcome"),
                    },
                    "step": {"type": "string", "description": _t("schema.heartbeat_done.step")},
                    "artifacts": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": _t("schema.heartbeat_done.artifacts"),
                    },
                    "output_kind": {
                        "type": "string",
                        "enum": ["silent", "draft", "notify", "ask"],
                        "default": "draft",
                        "description": _t("schema.heartbeat_done.output_kind"),
                    },
                    "empty_steps": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 1, "maximum": 5},
                        "description": _t("schema.heartbeat_done.empty_steps"),
                    },
                    "initiative_id": {"type": "string", "description": _t("schema.heartbeat_done.initiative_id")},
                    "objective": {"type": "string", "description": _t("schema.heartbeat_done.objective")},
                    "evidence": {"type": "string", "description": _t("schema.heartbeat_done.evidence")},
                    "trigger": {"type": "string", "description": _t("schema.heartbeat_done.trigger")},
                    "next_step": {"type": "string", "description": _t("schema.heartbeat_done.next_step")},
                    "initiative_state": {
                        "type": "string",
                        "enum": ["open", "waiting", "done", "dropped"],
                        "description": _t("schema.heartbeat_done.initiative_state"),
                    },
                    "next_wake_minutes": {
                        "type": "integer",
                        "description": _t("schema.heartbeat_done.next_wake_minutes"),
                    },
                    "wake_reason": {"type": "string", "description": _t("schema.heartbeat_done.wake_reason")},
                },
                "required": ["outcome"],
            },
        },
        {
            "name": "review_initiative",
            "description": _t("schema.review_initiative.desc"),
            "parameters": {
                "type": "object",
                "properties": {
                    "anima": {"type": "string", "description": _t("schema.review_initiative.anima")},
                    "initiative_id": {"type": "string", "description": _t("schema.review_initiative.initiative_id")},
                    "verdict": {
                        "type": "string",
                        "enum": ["accepted", "ignored", "rejected"],
                        "description": _t("schema.review_initiative.verdict"),
                    },
                    "note": {"type": "string", "description": _t("schema.review_initiative.note")},
                },
                "required": ["anima", "initiative_id", "verdict"],
            },
        },
    ]
