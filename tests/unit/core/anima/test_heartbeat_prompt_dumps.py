"""Rendered heartbeat prompts for sakura-, natsume- and nagi-like animas.

Set ``ANIMAWORKS_WRITE_HB_DUMPS=1`` to refresh the example dumps in
``tests/fixtures/heartbeat_prompts/``.
"""

from __future__ import annotations

import json
import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from core.activity.logger import ActivityLogger
from core.anima.heartbeat import HeartbeatMixin
from core.anima.initiatives import InitiativeLedger
from core.tasks.queue import TaskQueueManager
from core.time_utils import now_local

_REPO = Path(__file__).resolve().parents[4]
_MODELS = json.loads((_REPO / "templates" / "_shared" / "config_defaults" / "models.json").read_text("utf-8"))
_DUMP_DIR = _REPO / "tests" / "fixtures" / "heartbeat_prompts"

SAKURA_HB = """# Heartbeat: sakura

## 活動時間
9:00 - 22:00

## 目標
1. 顧客の未解決を Issue につなぐ
   - 目的: 約束台帳と未解決シートの全件が Issue につながっている
   - 測る物: Issue の無い件数
   - データの場所: kotoha の約束台帳、未解決シート
   - してよい範囲: Issue の起票と担当の割り当て
   - 出し方: 下書き（既定）
2. 開発の流れを測る
   - 目的: 割当から merge までの日数と、段ごとの待ちの本数を週1回測る
   - 測る物: 中央値の日数、段ごとの本数
   - データの場所: GitHub の PR とラベル
   - してよい範囲: 測って組織設計書の直しを下書きする
   - 出し方: 下書き（木曜の振り返りへ）
3. Issue の無い本番の失敗を見つける
   - 目的: 週1件、Issue の無い失敗の種類を見つけて件数を測る
   - 測る物: 種類ごとの件数
   - データの場所: 本番の読み取り API
   - してよい範囲: 読むだけ。起票は下書き
   - 出し方: 聞く
"""

NATSUME_HB = """# Heartbeat: natsume

## 活動時間
24時間

## 目標
1. CI の失敗の上位1件を直す
   - 目的: 7日間の失敗の一番多い原因を直す PR を出す
   - 測る物: 失敗の回数
   - データの場所: `gh run list`
   - してよい範囲: 自分の draft PR
   - 出し方: 黙ってやる
2. 自分の外部待ちを減らす
   - 目的: merge 済みの待ちを閉じ、残りを task か time の待ちにする
   - 測る物: external の待ちの本数
   - データの場所: 自分のタスク台帳
   - してよい範囲: 自分のタスク
   - 出し方: 黙ってやる
3. dependabot を緑に保つ
   - 目的: 赤い dependabot PR を0にする
   - 測る物: 赤の本数
   - データの場所: GitHub
   - してよい範囲: 調べて rin に知らせる
   - 出し方: 知らせる

## 変化の材料
digest_command: scripts/my-pr-changes.sh
"""

NAGI_HB = """# Heartbeat: nagi

## 活動時間
24時間

## 目標
1. 競合の機能表を最新にする
   - 目的: クロールの差分から競合の機能表を更新し、週に1つ sakura に示唆を出す
   - 測る物: 表の更新日、出した示唆の数
   - データの場所: shared/research/
   - してよい範囲: 表の更新と下書き
   - 出し方: 下書き

## 変化の材料
digest_command: scripts/crawl-diff.sh --since-last
"""


def _host(anima_dir: Path, model: str, hb_config: str) -> HeartbeatMixin:
    host = HeartbeatMixin()
    host.anima_dir = anima_dir
    host.name = anima_dir.name
    host.memory = SimpleNamespace(read_heartbeat_config=lambda: hb_config)
    host.agent = SimpleNamespace(model_config=SimpleNamespace(model=model))
    host._activity = ActivityLogger(anima_dir)
    host._build_background_context_parts = lambda: []
    return host


def _seed_sakura(anima_dir: Path) -> dict:
    activity = ActivityLogger(anima_dir)
    activity.log("heartbeat_start")
    activity.log("message_received", from_person="kotoha", content="石川医院の続報、SLA を過ぎています")
    activity.log("message_received", from_person="kotoha", content="未解決シートに3件追加しました")
    activity.log("message_received", from_person="aoi", content="本番の 5xx が 10:20 に増えました")
    activity.log("message_received", from_person="taka", content="#9039 はこれで進めて", meta={"from_type": "human"})
    activity.log("human_notify", meta={"subject": "11/29 日次"})
    activity.log("heartbeat_start")
    tasks = TaskQueueManager(anima_dir)
    tasks.add_task(
        source="anima",
        original_instruction="x",
        assignee="sakura",
        summary="#8982 の kotoha の返事待ち",
        task_id="8982-reply",
    )
    (anima_dir / "state" / "heartbeat_digest_state.json").write_text(
        json.dumps(
            {"tasks": {"8982-reply": {"status": "pending", "summary": "#8982 の kotoha の返事待ち", "waiting": "x"}}}
        ),
        encoding="utf-8",
    )
    ledger = InitiativeLedger(anima_dir)
    open_one = ledger.open(
        objective="Issue の無い顧客の未解決を起票する",
        evidence="kotoha 約束台帳 2026-11-29",
        trigger="未解決シートに Issue の無い行がある",
        next_step="3件の Issue 下書きを作る",
    )
    ledger.record_step(open_one.id, step="Issue の無い行を4件見つけた", artifacts=["state/unlinked-rows.md"])
    done = ledger.open(objective="#8962 二重再生成の件数を測る")
    ledger.record_step(done.id, step="起票した", artifacts=["https://github.com/o/r/issues/8962"], state="done")
    ledger.evaluate(done.id, verdict="accepted", source="github", note="GitHub")
    return {"wake": {"kind": "interval", "minutes": 43}}


def _seed_natsume(anima_dir: Path) -> dict:
    activity = ActivityLogger(anima_dir)
    activity.log("heartbeat_start")
    activity.log("message_received", from_person="sumire", content="#9006 は CHANGES_REQUESTED です")
    activity.log("message_received", from_person="sora", content="#8736 の検証 PASS")
    activity.log("model_fallback", channel="task", meta={"primary": "codex/gpt-6.1-sol", "fallback": "x:grok/grok-4.7"})
    activity.log("heartbeat_start")
    ledger = InitiativeLedger(anima_dir)
    record = ledger.open(
        objective="CI の libasound2 404 を直す",
        evidence="https://github.com/o/r/actions/runs/1",
        trigger="7日間で最多の失敗",
        next_step="apt の取得先を固定する draft PR",
    )
    ledger.record_step(record.id, step="失敗の回数を数えた（12回）")
    return {
        "wake": {"kind": "self", "reason": "#9041 の CI が終わる頃"},
        "digest_command": {
            "exit_code": 0,
            "output": "#9041 CI: red -> green\n#9006 review: CHANGES_REQUESTED",
            "changed": True,
            "checked_at": now_local().isoformat(),
        },
    }


def _seed_nagi(anima_dir: Path) -> dict:
    activity = ActivityLogger(anima_dir)
    activity.log("heartbeat_start")
    activity.log("message_received", from_person="sakura", content="W49 の調査の範囲を広げてください")
    activity.log("heartbeat_start")
    InitiativeLedger(anima_dir).open(
        objective="競合の機能表に GMO ヘルステックを足す",
        evidence="shared/research/crawl/2026-11-29.md",
        trigger="クロールで新しい競合が出た",
        next_step="機能表の下書き",
    )
    return {
        "wake": {"kind": "interval", "minutes": 343},
        "digest_command": {
            "exit_code": 0,
            "output": "new pages: 0",
            "changed": False,
            "checked_at": (now_local() - timedelta(minutes=1)).isoformat(),
        },
    }


@pytest.mark.parametrize(
    ("name", "model", "hb_config", "seed", "profile"),
    [
        ("sakura", "claude-opus-5-5", SAKURA_HB, _seed_sakura, "lean"),
        ("natsume", "codex/gpt-6.1-sol", NATSUME_HB, _seed_natsume, "lean"),
        ("nagi", "openai/deepseek-v4.1-flash-1017", NAGI_HB, _seed_nagi, "full"),
    ],
)
async def test_heartbeat_prompt_dump(data_dir, make_anima, name, model, hb_config, seed, profile) -> None:
    anima_dir = make_anima(name)
    context = seed(anima_dir)
    host = _host(anima_dir, model, hb_config)
    with (
        patch("core.config.model_mode._load_models_json", return_value=_MODELS),
        patch("core.paths._get_locale", return_value="ja"),
    ):
        parts = await host._build_heartbeat_prompt(heartbeat_context=context)
    prompt = "\n\n".join(parts)

    assert prompt.startswith("ハートビートです。起きた理由: ")
    assert "## 前回からの変化" in prompt
    assert "## 目標（HEARTBEAT.md）" in prompt
    assert "## 自発案件（open の上位5件）" in prompt
    assert "## 残り" in prompt
    assert "9:00 - 22:00" not in prompt and "digest_command:" not in prompt
    assert "waiting_for" in prompt
    for removed in ("直近のハートビート結果", "部下管理", "[REFLECTION]", "整理提案", "【要整理】", "task board"):
        assert removed not in prompt
    if profile == "lean":
        assert "next_wake_minutes" in prompt
        assert "HEARTBEAT_OK" not in prompt
    else:
        assert "next_wake_minutes" not in prompt
        assert "HEARTBEAT_OK" in prompt
    if name == "sakura":
        assert "kotoha 2通" in prompt and "taka" in prompt
        assert "受け入れ: 1/1" in prompt
        assert "あと1通" in prompt
    if name == "natsume":
        assert "前回の自分の予約（#9041 の CI が終わる頃）" in prompt
        assert "#9041 CI: red -> green" in prompt
    if name == "nagi":
        assert "変わっていない: new pages: 0" in prompt

    if os.environ.get("ANIMAWORKS_WRITE_HB_DUMPS") == "1":
        _DUMP_DIR.mkdir(parents=True, exist_ok=True)
        (_DUMP_DIR / f"{name}.md").write_text(prompt + "\n", encoding="utf-8")
