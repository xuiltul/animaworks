# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.

"""Domain-specific i18n strings."""

from __future__ import annotations

STRINGS: dict[str, dict[str, str]] = {
    "memory.company_vision_summary_reference": {
        "ja": "（全文: {path}）",
        "en": "(Full vision: {path})",
        "ko": "(전체 비전: {path})",
    },
    "heartbeat.heartbeat_md_cleanup_required": {
        "ja": (
            "【要圧縮】HEARTBEAT.md が {current_kb}KB あり、上限 {max_kb}KB を超えています。"
            "このファイルは毎回の heartbeat プロンプトに丸ごと読み込まれるため、肥大すると毎回の巡回が重くなり、"
            "恒常の手順が経緯の中に埋もれます。本題に入る前に HEARTBEAT.md を自分で書き直してください: "
            "(1) 特定の PR 番号・日付に紐づく経緯や事例、終わった案件のゲート・観測項目は削除する"
            "（経緯は episodes と knowledge に残っている）、"
            "(2) 同じルールの重複は 1 か所にまとめる、"
            "(3) 毎回の巡回で使う判断と手順の要点だけを残す。詳しいコマンドや手順は procedures/ 配下のファイルに移し、"
            "HEARTBEAT.md にはその参照1行を残す、"
            "(4) 「## 活動時間」「## 通知ルール」セクションは変えない。"
            "{archive_notice}"
            '書き直し後は {target_kb}KB 以内を目安とし、write_memory_file(path="HEARTBEAT.md", mode="overwrite") で保存する。'
        ),
        "en": (
            "[Compaction required] Your HEARTBEAT.md is {current_kb}KB, over the {max_kb}KB limit. "
            "This file is loaded in full into every heartbeat prompt, so bloat makes every run heavier "
            "and buries the recurring steps under case history. Before the main task, rewrite HEARTBEAT.md yourself: "
            "(1) delete history and examples tied to specific PR numbers or dates, and gates/observation items "
            "for finished cases (their history remains in episodes and knowledge), "
            "(2) merge duplicated rules into one place, "
            "(3) keep only the decision and procedure essentials used on every run. Move detailed commands and procedures "
            "to files under procedures/ and leave a one-line pointer in HEARTBEAT.md, "
            "(4) leave the '## 活動時間' and '## 通知ルール' sections unchanged. "
            "{archive_notice} "
            'Aim for {target_kb}KB or less and save with write_memory_file(path="HEARTBEAT.md", mode="overwrite").'
        ),
        "ko": (
            "[압축 필요] HEARTBEAT.md가 {current_kb}KB이며 상한 {max_kb}KB를 초과했습니다. "
            "이 파일은 매 heartbeat 프롬프트에 전체 포함되므로 비대해지면 매번 실행이 무거워지고 반복 절차가 이력에 묻힙니다. "
            "주 작업 전에 HEARTBEAT.md를 직접 다시 작성하세요: "
            "(1) 특정 PR 번호·날짜에 연결된 이력·사례와 완료된 건의 게이트·관찰 항목은 삭제하세요 "
            "(이력은 episodes와 knowledge에 남아 있습니다). (2) 중복 규칙은 한곳으로 합치세요. "
            "(3) 매번 순회에서 사용하는 판단과 절차의 핵심만 남기세요. 자세한 명령과 절차는 procedures/ 아래 파일로 옮기고 "
            "HEARTBEAT.md에는 해당 참조를 한 줄 남기세요. "
            "(4) '## 活動時間' 및 '## 通知ルール' 섹션은 변경하지 마세요. {archive_notice} "
            '정리 후 {target_kb}KB 이내를 목표로 하고 write_memory_file(path="HEARTBEAT.md", mode="overwrite")로 저장하세요.'
        ),
    },
    "heartbeat.heartbeat_md_archive_notice": {
        "ja": "書き換え前の版は {path} に退避済みです。",
        "en": "The pre-edit version has been archived at {path}.",
        "ko": "수정 전 버전은 {path}에 보관했습니다.",
    },
    "handler.heartbeat_done_only_heartbeat": {
        "ja": "heartbeat_done はハートビートの中で使う。",
        "en": "heartbeat_done is for heartbeat sessions.",
    },
    "handler.heartbeat_done_needs_initiative": {
        "ja": "outcome=initiative には initiative_id（既存の案件）か objective（新しい案件）を書く。",
        "en": "outcome=initiative needs initiative_id (existing) or objective (new).",
    },
    "handler.review_initiative_self": {
        "ja": "自発案件の評価は上司か週次の評価が行う。自分の案件は heartbeat_done で状態を更新する。",
        "en": "Initiatives are evaluated by a supervisor or the weekly evaluator; update your own with heartbeat_done.",
    },
    "handler.review_initiative_not_subordinate": {
        "ja": "{anima} は自分の配下にいない。配下の自発案件を評価できる。",
        "en": "{anima} is not under you. You can evaluate initiatives of animas under you.",
    },
    "heartbeat.wake.interval": {
        "ja": "定時（{minutes}分ごと）",
        "en": "scheduled (every {minutes} min)",
    },
    "heartbeat.wake.self": {
        "ja": "前回の自分の予約（{reason}）",
        "en": "your own request last time ({reason})",
    },
    "heartbeat.wake.first": {
        "ja": "初回",
        "en": "first run",
    },
    "heartbeat.wake.manual": {
        "ja": "手動の起動",
        "en": "manual trigger",
    },
    "heartbeat.digest.none": {
        "ja": "（目立つ変化なし）",
        "en": "(no notable changes)",
    },
    "heartbeat.digest.unavailable": {
        "ja": "（変化を集められなかった）",
        "en": "(changes could not be collected)",
    },
    "heartbeat.digest.more": {
        "ja": "ほか{count}件",
        "en": "{count} more",
    },
    "heartbeat.digest.messages": {
        "ja": "- メッセージ（受信箱で処理済み）: {items}",
        "en": "- Messages (handled by the inbox): {items}",
    },
    "heartbeat.digest.message_item": {
        "ja": "{sender} {count}通（最後 {ts}「{preview}」）",
        "en": '{sender} {count} (last {ts} "{preview}")',
    },
    "heartbeat.digest.humans": {
        "ja": "- 人から: {items}",
        "en": "- From people: {items}",
    },
    "heartbeat.digest.human_item": {
        "ja": "{sender} {ts}「{preview}」",
        "en": '{sender} {ts} "{preview}"',
    },
    "heartbeat.digest.cron": {
        "ja": "- cron: 起動{fired}回（{tasks}本）・LLM {llm}回・失敗{failed}・スキップ{skipped}",
        "en": "- cron: {fired} fires ({tasks} jobs), {llm} LLM runs, {failed} failures, {skipped} skips",
    },
    "heartbeat.digest.cron_failed": {
        "ja": "  - 失敗: {items}",
        "en": "  - failed: {items}",
    },
    "heartbeat.digest.cron_skipped": {
        "ja": "  - スキップ: {items}",
        "en": "  - skipped: {items}",
    },
    "task_wait.inbox_matches": {
        "ja": "返信先が一致（タスクID・参照先・要約）{items}。内容を確かめ、条件がそろえば進める。",
        "en": "Matching replies (task ID, reference, summary) {items}. Check the reply before proceeding.",
        "ko": "회신 일치(작업 ID, 참조, 요약) {items}. 내용을 확인한 후 진행한다.",
    },
    "task_wait.sender_counts": {
        "ja": "相手名のみ一致（返事待ち件数）{counts}。関連する場合だけ list_tasks(waiting_ref=相手名) で確認。",
        "en": "Sender only (pending reply counts) {counts}. Use list_tasks(waiting_ref=sender) only if relevant.",
        "ko": "상대 이름만 일치(회신 대기 건수) {counts}. 관련된 경우만 list_tasks(waiting_ref=상대명)로 확인.",
    },
    "task_wait.invalid_pr": {
        "ja": "external の pr は対象のPRを1つだけ owner/repo#番号 または GitHub のPR URLで指定してください。ref と同じPRを指定します。",
        "en": "Use one owner/repo#number or GitHub pull request URL for external pr. It must agree with ref.",
        "ko": "external의 pr에는 ref와 일치하는 owner/repo#번호 또는 GitHub PR URL 하나를 지정하세요.",
    },
    "task_wait.invalid_thread": {
        "ja": "thread: の後に返信先のメッセージIDかスレッドIDを指定してください。",
        "en": "Provide a message ID or thread ID after thread:.",
        "ko": "thread: 뒤에 메시지 ID 또는 스레드 ID를 지정하세요.",
    },
    "task_wait.pr_change": {
        "ja": "{pr} に更新（{event}）。待機中の {ids} の条件を確認し、そろえば進める。",
        "en": "{pr} changed ({event}). Check the conditions for {ids} and proceed if met.",
    },
    "heartbeat.digest.follow_up": {
        "ja": "- 24時間以上変化なし。必要ならこの1件を確認 {id}「{summary}」({wait})",
        "en": "- Unchanged for 24h or more. Check this item if needed {id} “{summary}” ({wait})",
    },
    "heartbeat.digest.tasks": {
        "ja": "- タスク: {items}",
        "en": "- Tasks: {items}",
    },
    "heartbeat.digest.task_new": {
        "ja": "新規 {id}「{summary}」({status})",
        "en": 'new {id} "{summary}" ({status})',
    },
    "heartbeat.digest.task_changed": {
        "ja": "{id} {old}→{new}「{summary}」",
        "en": '{id} {old}→{new} "{summary}"',
    },
    "heartbeat.digest.waits": {
        "ja": "- 待ちが解けた: {items}",
        "en": "- Waits resolved: {items}",
    },
    "heartbeat.digest.wait_item": {
        "ja": "{id}「{summary}」（待ち: {wait}）",
        "en": '{id} "{summary}" (was waiting: {wait})',
    },
    "heartbeat.digest.fallbacks": {
        "ja": "- fallback: {items}",
        "en": "- Fallback: {items}",
    },
    "heartbeat.digest.fallback_item": {
        "ja": "{route} ×{count}（{channels}）",
        "en": "{route} ×{count} ({channels})",
    },
    "heartbeat.digest_command.changed": {
        "ja": "- digest_command の出力（確かめた時刻 {checked}）:",
        "en": "- digest_command output (checked {checked}):",
    },
    "heartbeat.digest_command.unchanged": {
        "ja": "- 変わっていない: {head}（確かめた時刻 {checked}）",
        "en": "- Unchanged: {head} (checked {checked})",
    },
    "heartbeat.digest_command.failed": {
        "ja": "- digest_command が失敗した（exit {code}・確かめた時刻 {checked}）: {stderr}",
        "en": "- digest_command failed (exit {code}, checked {checked}): {stderr}",
    },
    "heartbeat.initiatives.none": {
        "ja": "（open の自発案件は無い）",
        "en": "(no open initiatives)",
    },
    "heartbeat.initiatives.unevaluated": {
        "ja": "未評価",
        "en": "not evaluated",
    },
    "heartbeat.initiatives.detail": {
        "ja": "根拠: {evidence} / きっかけ: {trigger} / 前の一歩: {last} / 次の一歩: {next} / 評価: {verdict}",
        "en": "evidence: {evidence} / trigger: {trigger} / last step: {last} / next step: {next} / evaluation: {verdict}",
    },
    "heartbeat.human_quota": {
        "ja": "あと{remaining}通（1日{limit}通のうち{used}通を使った）",
        "en": "{remaining} left ({used} of {limit} used today)",
    },
    "heartbeat.since_label": {
        "ja": "{ts} 以降",
        "en": "since {ts}",
    },
    "heartbeat.no_previous": {
        "ja": "直近24時間",
        "en": "the last 24 hours",
    },
    "heartbeat.objectives_missing": {
        "ja": "（HEARTBEAT.md に目標が無い）",
        "en": "(HEARTBEAT.md has no objectives)",
    },
    "scheduler.cron_fallback_description": {
        "ja": "cron.mdの「{task_name}」の指示に従って処理してください。",
        "en": "Follow the instructions for '{task_name}' in cron.md.",
    },
}
