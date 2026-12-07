"""Harness-computed heartbeat inputs: objectives, digest, digest_command, quota."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.activity.logger import ActivityLogger
from core.anima.heartbeat_inputs import (
    build_digest,
    extract_objectives,
    human_quota,
    parse_digest_command,
    previous_heartbeat_start,
    render_digest_command,
    render_initiatives,
    render_wake_reason,
)
from core.anima.initiatives import InitiativeLedger
from core.time_utils import now_local

CONTRACT = """# Heartbeat: sakura

## 活動時間
9:00 - 22:00

## 目標
1. 顧客の未解決を Issue につなぐ
   - 目的: 約束台帳と未解決シートの全件に Issue がある
   - 測る物: Issue の無い件数
   - データの場所: kotoha の約束台帳
   - してよい範囲: Issue の起票と担当の割り当て
   - 出し方: 下書き（既定）

## 変化の材料
digest_command: `python3 scripts/open-promises.py --count`
"""


@pytest.fixture(autouse=True)
def _ja_locale(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("core.paths._get_locale", lambda: "ja")


def test_objectives_drop_title_active_hours_and_change_sources() -> None:
    objectives = extract_objectives(CONTRACT)
    assert "活動時間" not in objectives
    assert "9:00 - 22:00" not in objectives
    assert "digest_command" not in objectives
    assert "変化の材料" not in objectives
    assert "# Heartbeat" not in objectives
    assert objectives.startswith("1. 顧客の未解決を Issue につなぐ")
    assert "- 出し方: 下書き（既定）" in objectives


def test_objectives_keep_free_form_content_and_demote_headings() -> None:
    content = "# Heartbeat: x\n\n## 活動時間\n24時間\n\n## 役割\n- 見張り\n\n### 細目\n- a\n"
    objectives = extract_objectives(content)
    assert objectives.splitlines()[0] == "### 役割"
    assert "#### 細目" in objectives
    assert "24時間" not in objectives


def test_parse_digest_command_ignores_code_fences() -> None:
    assert parse_digest_command(CONTRACT) == "python3 scripts/open-promises.py --count"
    fenced = "```\ndigest_command: echo no\n```\n"
    assert parse_digest_command(fenced) is None
    assert parse_digest_command("- digest_command: gh pr list --author @me") == "gh pr list --author @me"
    assert parse_digest_command("") is None


def test_wake_reason_labels() -> None:
    assert "30" in render_wake_reason({"kind": "interval", "minutes": 30})
    assert "PR #12" in render_wake_reason({"kind": "self", "reason": "PR #12 の CI が終わる頃"})
    assert render_wake_reason(None) == render_wake_reason({"kind": "manual"})


def _log(activity: ActivityLogger, event: str, **kwargs) -> None:
    activity.log(event, **kwargs)


def _write_cron_log(anima_dir: Path, rows: list[dict]) -> None:
    log_dir = anima_dir / "state" / "cron_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{now_local().date().isoformat()}.jsonl"
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_digest_groups_messages_cron_tasks_waits_and_fallbacks(tmp_path: Path) -> None:
    anima_dir = tmp_path / "alice"
    anima_dir.mkdir()
    activity = ActivityLogger(anima_dir)
    since = now_local() - timedelta(minutes=30)
    for index in range(3):
        _log(activity, "message_received", from_person="rin", content=f"PR #{index} を見てほしい")
    # S-mode writes some rows twice with the same content and second.
    activity.log("message_received", from_person="sora", content="検証 PASS", meta={"message_id": "m1"})
    activity.log("message_received", from_person="sora", content="検証 PASS", meta={"message_id": "m1"})
    _log(activity, "message_received", from_person="taka", content="これで進めて", meta={"from_type": "human"})
    _log(activity, "model_fallback", channel="heartbeat", meta={"primary": "claude-opus-5-5", "fallback": "grok/x"})
    _log(activity, "model_fallback", channel="task", meta={"primary": "claude-opus-5-5", "fallback": "grok/x"})
    now = now_local().isoformat()
    _write_cron_log(
        anima_dir,
        [
            {"timestamp": now, "task": "巡回", "event": "fired"},
            {"timestamp": now, "task": "巡回", "event": "fired"},
            {"timestamp": now, "task": "巡回", "exit_code": 2},
            {"timestamp": now, "task": "日次", "event": "skipped", "reason": "already running"},
            {"timestamp": now, "task": "heartbeat_digest_command", "event": "fired"},
        ],
    )
    previous = {
        "t-1": {"status": "pending", "summary": "#8 の返事待ち", "waiting": "message: rin"},
        "t-2": {"status": "pending", "summary": "下書き", "waiting": ""},
    }
    current = {
        "t-1": {"status": "pending", "summary": "#8 の返事待ち", "waiting": ""},
        "t-2": {"status": "done", "summary": "下書き", "waiting": ""},
        "t-3": {"status": "pending", "summary": "新しい調査", "waiting": ""},
    }

    digest = build_digest(anima_dir, activity, since=since, previous_tasks=previous, current_tasks=current)

    assert "rin 3通" in digest
    assert "sora 1通" in digest
    assert "taka" in digest and "これで進めて" in digest
    assert "起動2回（1本）" in digest
    assert "失敗1" in digest and "巡回 ×1" in digest
    assert "スキップ1" in digest and "already running" in digest
    assert "heartbeat_digest_command" not in digest
    assert "t-2 pending→done" in digest
    assert "新規 t-3" in digest
    assert "待ちが解けた" in digest and "t-1" in digest
    assert "claude-opus-5-5 → grok/x ×2" in digest
    assert digest == build_digest(anima_dir, activity, since=since, previous_tasks=previous, current_tasks=current)


def test_digest_handles_empty_logs_caps_size_and_never_raises(tmp_path: Path) -> None:
    anima_dir = tmp_path / "quiet"
    anima_dir.mkdir()
    activity = ActivityLogger(anima_dir)
    assert build_digest(anima_dir, activity, since=None, previous_tasks=None, current_tasks={}) == "（目立つ変化なし）"

    for index in range(200):
        activity.log("message_received", from_person=f"sender-{index}", content="x" * 200)
    digest = build_digest(
        anima_dir,
        activity,
        since=None,
        previous_tasks={},
        current_tasks={f"task-{i}": {"status": "pending", "summary": "y" * 80, "waiting": ""} for i in range(50)},
        max_chars=600,
    )
    assert len(digest) <= 600

    broken = SimpleNamespace(recent=lambda **_kwargs: (_ for _ in ()).throw(OSError("disk")))
    assert build_digest(anima_dir, broken, since=None, previous_tasks=None, current_tasks=None) == (
        "（変化を集められなかった）"
    )


def test_previous_heartbeat_start_uses_the_one_before_current(tmp_path: Path) -> None:
    activity = ActivityLogger(tmp_path)
    assert previous_heartbeat_start(activity) is None
    activity.log("heartbeat_start")
    assert previous_heartbeat_start(activity) is None
    activity.log("heartbeat_start")
    assert previous_heartbeat_start(activity) is not None


def test_digest_command_rendering() -> None:
    checked = now_local().replace(hour=10, minute=42).isoformat()
    unchanged = render_digest_command(
        {"exit_code": 0, "output": "open PR: 3\nmore", "changed": False, "checked_at": checked}
    )
    assert unchanged == "- 変わっていない: open PR: 3（確かめた時刻 10:42）"
    changed = render_digest_command({"exit_code": 0, "output": "open PR: 4", "changed": True, "checked_at": checked})
    assert "open PR: 4" in changed and "10:42" in changed
    failed = render_digest_command({"exit_code": 2, "stderr": "boom", "changed": True, "checked_at": checked})
    assert "exit 2" in failed and "boom" in failed
    assert render_digest_command(None) == ""


def test_initiatives_rendering_and_acceptance(tmp_path: Path) -> None:
    text, top = render_initiatives(tmp_path)
    assert "まだ評価が無い" in text and top is None

    ledger = InitiativeLedger(tmp_path)
    first = ledger.open(objective="FAQ を下書きする", evidence="https://example.com/q", trigger="質問が3件")
    ledger.record_step(first.id, step="質問を集めた", next_step="下書き")
    done = ledger.open(objective="済んだもの")
    ledger.record_step(done.id, step="出した", state="done")
    ledger.evaluate(done.id, verdict="accepted", source="review", by="sakura")

    text, top = render_initiatives(tmp_path)
    assert top == first.id
    assert "受け入れ: 1/1" in text
    assert first.id in text and "FAQ を下書きする" in text
    assert "前の一歩: 質問を集めた" in text and "次の一歩: 下書き" in text
    assert done.id not in text


def test_human_quota_counts_today_notifications(tmp_path: Path) -> None:
    activity = ActivityLogger(tmp_path)
    assert human_quota(activity, 2) == (0, 2)
    activity.log("human_notify", meta={"subject": "a"})
    assert human_quota(activity, 2) == (1, 1)
    activity.log("human_notify", meta={"subject": "b"})
    activity.log("human_notify", meta={"subject": "c"})
    assert human_quota(activity, 2) == (3, 0)
