"""heartbeat_done and review_initiative tool handlers."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from core.anima.initiatives import InitiativeLedger
from core.runtime.heartbeat_pacing import HEARTBEAT_DONE_FILE


def _handler(tmp_path: Path, name: str = "worker"):
    from core.tooling.handler import ToolHandler

    anima_dir = tmp_path / "animas" / name
    anima_dir.mkdir(parents=True, exist_ok=True)
    (anima_dir / "permissions.md").write_text("", encoding="utf-8")
    return ToolHandler(anima_dir=anima_dir, memory=MagicMock(), messenger=None, tool_registry=[])


@pytest.fixture
def heartbeat_session():
    from core.tooling.handler_base import active_session_type

    token = active_session_type.set("heartbeat")
    yield
    active_session_type.reset(token)


def test_heartbeat_done_is_heartbeat_only(tmp_path: Path) -> None:
    handler = _handler(tmp_path)
    result = json.loads(handler.handle("heartbeat_done", {"outcome": "none"}))
    assert result["status"] == "error"
    assert result["error_type"] == "NotAvailable"
    assert not (handler._anima_dir / HEARTBEAT_DONE_FILE).exists()


def test_heartbeat_done_opens_initiative_and_records_report(tmp_path: Path, heartbeat_session) -> None:
    handler = _handler(tmp_path)
    with patch("core.runtime.heartbeat_pacing.current_effective_interval", return_value=43):
        result = json.loads(
            handler.handle(
                "heartbeat_done",
                {
                    "outcome": "initiative",
                    "objective": "FAQ を下書きする",
                    "evidence": "https://github.com/o/r/issues/1",
                    "trigger": "質問が3件そろった",
                    "step": "質問を集めた",
                    "artifacts": ["knowledge/faq-draft.md"],
                    "next_step": "下書きを sakura に見せる",
                    "empty_steps": [1, 4, 4, 9],
                    "next_wake_minutes": 5,
                    "wake_reason": "CI が終わる頃",
                },
            )
        )
    assert result["status"] == "recorded"
    assert result["output_kind"] == "draft"
    assert result["next_wake_minutes"] == 20
    assert result["next_wake_range"] == [20, 43]
    initiative_id = result["initiative"]["id"]
    assert result["initiative"]["opened"] is True

    report = json.loads((handler._anima_dir / HEARTBEAT_DONE_FILE).read_text(encoding="utf-8"))
    assert report["outcome"] == "initiative"
    assert report["initiative_id"] == initiative_id
    assert report["empty_steps"] == [1, 4]
    assert report["next_wake_minutes"] == 5
    record = InitiativeLedger(handler._anima_dir).get(initiative_id)
    assert record.artifacts == ["knowledge/faq-draft.md"]
    assert record.next_step == "下書きを sakura に見せる"


def test_heartbeat_done_steps_and_closes_existing_initiative(tmp_path: Path, heartbeat_session) -> None:
    handler = _handler(tmp_path)
    ledger = InitiativeLedger(handler._anima_dir)
    record = ledger.open(objective="CI の赤を直す")
    result = json.loads(
        handler.handle(
            "heartbeat_done",
            {
                "outcome": "initiative",
                "initiative_id": record.id,
                "step": "修正 PR を出した",
                "artifacts": ["https://github.com/o/r/pull/9"],
                "initiative_state": "done",
                "output_kind": "notify",
            },
        )
    )
    assert result["initiative"] == {"id": record.id, "state": "done", "opened": False}
    assert ledger.get(record.id).state == "done"


@pytest.mark.parametrize(
    "args",
    [
        {"outcome": "great"},
        {"outcome": "none", "output_kind": "shout"},
        {"outcome": "none", "artifacts": "x"},
        {"outcome": "none", "empty_steps": ["a"]},
        {"outcome": "none", "next_wake_minutes": "soon"},
        {"outcome": "initiative"},
        {"outcome": "initiative", "initiative_id": "ini-missing", "step": "x"},
    ],
)
def test_heartbeat_done_rejects_bad_arguments(tmp_path: Path, heartbeat_session, args: dict) -> None:
    handler = _handler(tmp_path)
    result = json.loads(handler.handle("heartbeat_done", args))
    assert result["status"] == "error"
    assert not (handler._anima_dir / HEARTBEAT_DONE_FILE).exists()


def test_review_initiative_for_subordinates_only(tmp_path: Path) -> None:
    supervisor = _handler(tmp_path, "sakura")
    worker_dir = tmp_path / "animas" / "kotoha"
    worker_dir.mkdir(parents=True)
    record = InitiativeLedger(worker_dir).open(objective="FAQ")
    supervisor._subordinate_root_dirs = [worker_dir]

    result = json.loads(
        supervisor.handle(
            "review_initiative",
            {"anima": "kotoha", "initiative_id": record.id, "verdict": "accepted", "note": "使った"},
        )
    )
    assert result["status"] == "recorded"
    evaluation = InitiativeLedger(worker_dir).get(record.id).evaluation
    assert evaluation["verdict"] == "accepted"
    assert evaluation["source"] == "review"
    assert evaluation["by"] == "sakura"

    outsider = json.loads(
        supervisor.handle("review_initiative", {"anima": "nagi", "initiative_id": "x", "verdict": "accepted"})
    )
    assert outsider["error_type"] == "PermissionDenied"
    self_review = json.loads(
        supervisor.handle("review_initiative", {"anima": "sakura", "initiative_id": "x", "verdict": "accepted"})
    )
    assert self_review["error_type"] == "PermissionDenied"
    bad = json.loads(
        supervisor.handle("review_initiative", {"anima": "kotoha", "initiative_id": record.id, "verdict": "meh"})
    )
    assert bad["status"] == "error"
