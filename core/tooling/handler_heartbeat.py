from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""heartbeat_done and review_initiative tool handlers."""

import json as _json
import logging
from pathlib import Path
from typing import Any

from core.i18n import t
from core.platform.atomic_io import atomic_write_json
from core.time_utils import now_iso
from core.tooling.handler_base import _error_result, active_session_type

logger = logging.getLogger("animaworks.tool_handler")

_OUTCOMES = frozenset({"initiative", "followup", "prep", "none"})
_OUTPUT_KINDS = frozenset({"silent", "draft", "notify", "ask"})
_INITIATIVE_STATES = frozenset({"open", "waiting", "done", "dropped"})
_VERDICTS = frozenset({"accepted", "ignored", "rejected"})
_MAX_TEXT = 500


def _text(value: Any, limit: int = _MAX_TEXT) -> str:
    return str(value or "").strip()[:limit]


class HeartbeatToolsMixin:
    """Mixin: record a heartbeat's outcome and let supervisors review initiatives."""

    def _in_heartbeat_session(self: Any) -> bool:
        from core.execution.session.session_types import SESSION_TYPE_HEARTBEAT, resolve_runtime_session_type

        if active_session_type.get() == SESSION_TYPE_HEARTBEAT:
            return True
        return resolve_runtime_session_type(getattr(self, "_trigger", "") or "") == SESSION_TYPE_HEARTBEAT

    def _handle_heartbeat_done(self: Any, args: dict[str, Any]) -> str:
        """Record the heartbeat outcome, the initiative step and the requested next wake."""
        from core.anima.initiatives import InitiativeError, InitiativeLedger
        from core.runtime.heartbeat_pacing import (
            HEARTBEAT_DONE_FILE,
            clamp_next_wake_minutes,
            current_effective_interval,
        )

        if not self._in_heartbeat_session():
            return _error_result("NotAvailable", t("handler.heartbeat_done_only_heartbeat"))

        outcome = args.get("outcome")
        if outcome not in _OUTCOMES:
            return _error_result("InvalidArguments", "outcome must be one of initiative, followup, prep, none")
        output_kind = args.get("output_kind") or "draft"
        if output_kind not in _OUTPUT_KINDS:
            return _error_result("InvalidArguments", "output_kind must be one of silent, draft, notify, ask")
        artifacts_raw = args.get("artifacts") or []
        if not isinstance(artifacts_raw, list):
            return _error_result("InvalidArguments", "artifacts must be an array of strings")
        artifacts = [_text(item, 300) for item in artifacts_raw if _text(item, 300)][:20]
        empty_raw = args.get("empty_steps") or []
        if not isinstance(empty_raw, list):
            return _error_result("InvalidArguments", "empty_steps must be an array of integers 1-5")
        empty_steps: list[int] = []
        for item in empty_raw:
            try:
                number = int(item)
            except (TypeError, ValueError):
                return _error_result("InvalidArguments", "empty_steps must be an array of integers 1-5")
            if 1 <= number <= 5 and number not in empty_steps:
                empty_steps.append(number)
        next_wake = args.get("next_wake_minutes")
        if next_wake is not None:
            try:
                next_wake = int(next_wake)
            except (TypeError, ValueError):
                return _error_result("InvalidArguments", "next_wake_minutes must be an integer")
        state = args.get("initiative_state")
        if state is not None and state not in _INITIATIVE_STATES:
            return _error_result("InvalidArguments", "initiative_state must be one of open, waiting, done, dropped")

        step = _text(args.get("step"))
        initiative_id = _text(args.get("initiative_id"), 80)
        objective = _text(args.get("objective"))
        next_step = args.get("next_step")
        trigger = _text(args.get("trigger"))
        anima_dir = Path(self._anima_dir)
        ledger = InitiativeLedger(anima_dir)
        initiative: dict[str, Any] | None = None
        try:
            if initiative_id:
                record = ledger.record_step(
                    initiative_id,
                    step=step,
                    artifacts=artifacts,
                    next_step=_text(next_step) if next_step is not None else None,
                    trigger=trigger or None,
                    state=state,
                )
                initiative = {"id": record.id, "state": record.state, "opened": False}
            elif objective:
                opened = ledger.open(
                    objective=objective,
                    evidence=_text(args.get("evidence")),
                    trigger=trigger,
                    next_step=_text(next_step),
                )
                record = ledger.record_step(opened.id, step=step, artifacts=artifacts, state=state)
                initiative = {"id": record.id, "state": record.state, "opened": True}
            elif outcome == "initiative":
                return _error_result("InvalidArguments", t("handler.heartbeat_done_needs_initiative"))
        except InitiativeError as exc:
            return _error_result("InvalidArguments", str(exc))
        except OSError as exc:
            logger.error("Initiative ledger write failed: %s", exc)
            return _error_result("PersistenceFailed", f"Failed to write the initiative ledger: {exc}")

        report: dict[str, Any] = {
            "ts": now_iso(),
            "outcome": outcome,
            "step": step,
            "artifacts": artifacts,
            "output_kind": output_kind,
            "empty_steps": empty_steps,
            "initiative_id": initiative["id"] if initiative else "",
            "next_wake_minutes": next_wake,
            "wake_reason": _text(args.get("wake_reason"), 300),
        }
        try:
            atomic_write_json(anima_dir / HEARTBEAT_DONE_FILE, report)
        except OSError as exc:
            logger.error("heartbeat_done write failed: %s", exc)
            return _error_result("PersistenceFailed", f"Failed to record heartbeat_done: {exc}")

        response: dict[str, Any] = {"status": "recorded", "outcome": outcome, "output_kind": output_kind}
        if initiative:
            response["initiative"] = initiative
        if next_wake is not None:
            try:
                from core.config.models import load_config

                min_minutes = load_config().heartbeat.min_next_wake_minutes
            except Exception:
                min_minutes = 20
            interval = current_effective_interval(anima_dir)
            response["next_wake_minutes"] = clamp_next_wake_minutes(
                next_wake, interval=interval, min_minutes=min_minutes
            )
            response["next_wake_range"] = [min(min_minutes, interval), interval]
        return _json.dumps(response, ensure_ascii=False)

    def _handle_review_initiative(self: Any, args: dict[str, Any]) -> str:
        """Record a supervisor's verdict on a subordinate's initiative."""
        from core.anima.initiatives import InitiativeError, InitiativeLedger

        target = _text(args.get("anima"), 128)
        initiative_id = _text(args.get("initiative_id"), 80)
        verdict = args.get("verdict")
        if not target or not initiative_id:
            return _error_result("InvalidArguments", "anima and initiative_id are required")
        if verdict not in _VERDICTS:
            return _error_result("InvalidArguments", "verdict must be one of accepted, ignored, rejected")
        if target == self._anima_name:
            return _error_result("PermissionDenied", t("handler.review_initiative_self"))
        target_dir = next(
            (path for path in getattr(self, "_subordinate_root_dirs", []) if Path(path).name == target),
            None,
        )
        if target_dir is None:
            return _error_result("PermissionDenied", t("handler.review_initiative_not_subordinate", anima=target))
        try:
            record = InitiativeLedger(Path(target_dir)).evaluate(
                initiative_id,
                verdict=verdict,
                note=_text(args.get("note"), 300),
                source="review",
                by=self._anima_name,
            )
        except InitiativeError as exc:
            return _error_result("InvalidArguments", str(exc))
        except OSError as exc:
            return _error_result("PersistenceFailed", f"Failed to write the initiative ledger: {exc}")
        self._activity.log(
            "initiative_reviewed",
            summary=f"{target}/{initiative_id}: {verdict}",
            meta={"anima": target, "initiative_id": initiative_id, "verdict": verdict},
        )
        return _json.dumps(
            {"status": "recorded", "anima": target, "initiative_id": record.id, "verdict": verdict},
            ensure_ascii=False,
        )


__all__ = ["HeartbeatToolsMixin"]
