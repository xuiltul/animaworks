# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.

"""Domain-specific i18n strings (schema.* part 2)."""

from __future__ import annotations

STRINGS: dict[str, dict[str, str]] = {
    "schema.heartbeat_done.desc": {
        "ja": (
            "ハートビートの最後に1回呼ぶ。この回の成果・自発案件の一歩・出し方・次に起きたい時刻を記録する。"
            "新しい自発案件は initiative_id を空にして objective を書くと台帳に登録される。"
        ),
        "en": (
            "Call once at the end of a heartbeat. Records this run's outcome, the initiative step, the output kind, "
            "and when you want to wake next. Leave initiative_id empty and give objective to register a new initiative."
        ),
    },
    "schema.heartbeat_done.outcome": {
        "ja": "この回の成果（initiative=自発案件を進めた, followup=変化への対応, prep=下ごしらえ, none=何もなし）",
        "en": "This run's outcome (initiative, followup on a change, prep for upcoming work, none)",
    },
    "schema.heartbeat_done.step": {
        "ja": "この回にした一歩（1〜2文）",
        "en": "The step taken in this run (one or two sentences)",
    },
    "schema.heartbeat_done.artifacts": {
        "ja": "残した成果物のパスやURL（PR・Issue・ファイル・下書き）",
        "en": "Paths or URLs of what you left (PR, Issue, file, draft)",
    },
    "schema.heartbeat_done.output_kind": {
        "ja": "出し方（silent=黙ってやる, draft=下書き, notify=知らせる, ask=聞く）。既定は draft",
        "en": "Output kind (silent, draft, notify, ask). Default: draft",
    },
    "schema.heartbeat_done.empty_steps": {
        "ja": "この回で空だった段の番号（1〜5）",
        "en": "Numbers of the steps (1-5) that had nothing to do this run",
    },
    "schema.heartbeat_done.initiative_id": {
        "ja": "進めた自発案件の id",
        "en": "ID of the initiative you advanced",
    },
    "schema.heartbeat_done.objective": {
        "ja": "新しい自発案件の目標（initiative_id が空のとき登録する）",
        "en": "Objective of a new initiative (registered when initiative_id is empty)",
    },
    "schema.heartbeat_done.evidence": {
        "ja": "新しい自発案件の根拠のリンク",
        "en": "Evidence link for a new initiative",
    },
    "schema.heartbeat_done.trigger": {
        "ja": "次に動くきっかけ（そろったら進める条件）",
        "en": "What triggers the next step (the condition that lets it move)",
    },
    "schema.heartbeat_done.next_step": {
        "ja": "次の一歩",
        "en": "The next step",
    },
    "schema.heartbeat_done.initiative_state": {
        "ja": "自発案件の状態（open, waiting, done=済んだ, dropped=要らなくなった）",
        "en": "Initiative state (open, waiting, done, dropped)",
    },
    "schema.heartbeat_done.next_wake_minutes": {
        "ja": "次に起きたい分数。20分から今の間隔までに丸められる",
        "en": "Minutes until you want to wake next; clamped to 20 minutes up to the current interval",
    },
    "schema.heartbeat_done.wake_reason": {
        "ja": "その時刻に起きたい理由（次回の「起きた理由」に出る）",
        "en": "Why you want to wake then (shown as the next run's wake reason)",
    },
    "schema.review_initiative.desc": {
        "ja": "部下の自発案件を評価する（accepted=受け入れた, ignored=使われなかった, rejected=要らなかった）。評価は次の heartbeat の受け入れの割合に出る。",
        "en": "Evaluate a subordinate's initiative (accepted, ignored, rejected). The verdict feeds the acceptance rate shown in its next heartbeat.",
    },
    "schema.review_initiative.anima": {
        "ja": "評価する部下の名前",
        "en": "Name of the subordinate",
    },
    "schema.review_initiative.initiative_id": {
        "ja": "自発案件の id",
        "en": "Initiative ID",
    },
    "schema.review_initiative.verdict": {
        "ja": "評価",
        "en": "Verdict",
    },
    "schema.review_initiative.note": {
        "ja": "ひとこと（理由）",
        "en": "Short note (reason)",
    },
    "schema.task_tracker.desc": {
        "ja": (
            "delegate_task で委譲したタスクの進捗を追跡する。自分のタスクキューから delegated ステータスのエントリを取得し、部下側の最新ステータスと突き合わせて返す。"
        ),
        "en": (
            "Track progress of tasks delegated via delegate_task. Retrieves delegated-status entries from your task queue and cross-references them with the subordinate's latest status."
        ),
    },
    "schema.task_tracker.status": {
        "ja": "フィルタ（all: 全件, active: 進行中, completed: 完了済み）。デフォルト: active",
        "en": ("Filter (all: all tasks, active: in-progress, completed: finished). Default: active"),
    },
    "schema.update_task.desc": {
        "ja": (
            "タスクのステータスを更新する。完了時は status='done'、中断時は status='cancelled' に設定する。委譲したタスクには status='cancelled'（取り下げ）だけ指定できる。"
            "待ちは pending のまま持ち、waiting_for に、何がそろえば進むかを書く（タスク・時刻・返事・GitHub で確かめられる条件）。task と time は自動で再開し、返事と GitHub の条件は heartbeat で確かめる。"
            "範囲を狭める・広げる・分ける時は scope_note に書くと依頼元に伝わる。"
        ),
        "en": (
            "Update a task's status. Set status='done' on completion, status='cancelled' on abort. For a task you delegated, only status='cancelled' (withdraw the request) is allowed. "
            "Keep a wait as pending and write in waiting_for what must be true for it to move (a task, a time, a reply, or a condition you can check on GitHub). Task and time waits resume automatically; reply and GitHub conditions are checked in the heartbeat. "
            "When narrowing, widening, or splitting the scope, write it in scope_note to inform the requester."
        ),
        "ko": (
            "작업 상태를 업데이트한다. 완료 시 status='done', 중단 시 status='cancelled'로 설정한다. 위임한 작업에는 status='cancelled'(요청 철회)만 지정할 수 있다. "
            "대기는 pending으로 유지하고 waiting_for에 무엇이 갖춰지면 진행되는지 적는다(태스크·시각·회신·GitHub에서 확인할 수 있는 조건). task와 time은 자동으로 재개되고, 회신과 GitHub 조건은 heartbeat에서 확인한다. "
            "범위를 좁히거나 넓히거나 나눌 때는 scope_note에 적으면 요청자에게 전달된다."
        ),
    },
    "schema.update_task.waiting_for": {
        "ja": "何がそろえば進むか（kind=task/time/message/external）。task と time は自動で再開し、message と external は heartbeat で確かめる。",
        "en": "What must be true for the task to move (kind=task/time/message/external). Task and time waits resume automatically; message and external conditions are checked in the heartbeat.",
        "ko": "무엇이 갖춰지면 진행되는지(kind=task/time/message/external). task와 time은 자동으로 재개되고, message와 external은 heartbeat에서 확인한다.",
    },
    "schema.update_task.waiting_for_kind": {
        "ja": "待ちの種類（task=タスク完了, time=時刻, message=返事, external=GitHub などで確かめられる条件）",
        "en": "Wait kind (task=task finished, time=timestamp, message=reply, external=a condition you can check, e.g. on GitHub)",
        "ko": "대기 종류(task=태스크 완료, time=시각, message=회신, external=GitHub 등에서 확인할 수 있는 조건)",
    },
    "schema.update_task.waiting_for_ref": {
        "ja": "待つ対象（task はタスクID、message は相手、external は自由文字列）",
        "en": "What to wait for (task ID for task, person for message, free text for external)",
        "ko": "기다리는 대상(task는 태스크 ID, message는 상대, external은 자유 문자열)",
    },
    "schema.update_task.waiting_for_until": {
        "ja": "待つ期限の ISO8601 時刻（kind=time では必須）",
        "en": "ISO8601 timestamp to wait until (required for kind=time)",
        "ko": "대기 기한의 ISO8601 시각(kind=time에서 필수)",
    },
    "schema.update_task.scope_note": {
        "ja": "受け手が決めた範囲メモ（狭める・広げる・分ける内容）。履歴に追記され、依頼元に1通通知される。",
        "en": "The receiver's scope note (narrowing, widening, or splitting). Appended to history and sent once to the requester.",
        "ko": "수신자가 정한 범위 메모(좁히기·넓히기·나누기). 이력에 추가되고 요청자에게 한 번 알린다.",
    },
    "schema.update_task.status": {
        "ja": "新しいステータス",
        "en": "New status",
    },
    "schema.update_task.resume": {
        "ja": "保存済みの依頼文をそのまま使い、同じ task_id で実行待ちに戻す。status='pending' と一緒に指定する。",
        "en": "Requeue the task under the same task_id using its saved request, unchanged. Specify together with status='pending'.",
    },
    "schema.update_task.summary": {
        "ja": "更新後の要約（任意）",
        "en": "Updated summary (optional)",
        "ko": "업데이트 후 요약(선택 사항)",
    },
    "schema.update_task.result": {
        "ja": "完了時の成果要約（任意）",
        "en": "Completion result summary (optional)",
        "ko": "완료 결과 요약(선택 사항)",
    },
    "schema.update_task.task_id": {
        "ja": "タスクID（submit_tasks で付けたID、または list_tasks に出るID）",
        "en": "Task ID (the ID you gave in submit_tasks, or one shown by list_tasks)",
    },
    "schema.vault_get.desc": {
        "ja": (
            "暗号化されたクレデンシャルvaultから値を取得する。自分の名前空間とsharedのみ読み取り可能。section省略時は自分の名前空間、次にsharedを検索する。"
        ),
        "en": (
            "Retrieve a value from the encrypted credential vault. Only your own namespace and shared are readable. If section is omitted, your namespace is searched before shared."
        ),
    },
    "schema.vault_get.key": {
        "ja": "キー名（例: 'api_key', 'master_password'）",
        "en": "Key name (e.g. 'api_key', 'master_password')",
    },
    "schema.vault_get.section": {
        "ja": "自分の名前空間またはshared（省略時は両方を検索）",
        "en": "Your own namespace or shared (omit to search both)",
    },
    "schema.vault_list.desc": {
        "ja": "自分の名前空間とsharedにあるキー名だけを一覧表示する。他のAnimaの名前空間は表示されず、値も表示されない。",
        "en": ("List key names in your own namespace and shared. Other Animas' namespaces and all values are hidden."),
    },
    "schema.vault_list.section": {
        "ja": "自分の名前空間またはshared（省略時は両方を一覧表示）",
        "en": "Your own namespace or shared (omit to list both)",
    },
    "schema.vault_store.desc": {
        "ja": "自分の名前空間に値を暗号化して保存する。sharedや他のAnimaの名前空間には書き込めない。",
        "en": (
            "Encrypt and store a value in your own namespace. Animas cannot write to shared or another Anima's namespace."
        ),
    },
    "schema.vault_store.key": {
        "ja": "キー名（例: 'api_key', 'master_password'）",
        "en": "Key name (e.g. 'api_key', 'master_password')",
    },
    "schema.vault_store.section": {
        "ja": "自分の名前空間（省略時は自動選択）",
        "en": "Your own namespace (selected automatically when omitted)",
    },
    "schema.vault_store.value": {
        "ja": "保存する値（暗号化されて保存される）",
        "en": "Value to store (will be encrypted)",
    },
    "schema.todo_write.desc": {
        "ja": (
            "セッション内タスクチェックリストを作成・更新する。3ステップ以上の複雑なタスクで使用すること。"
            "merge=falseで全リスト置換、merge=trueで既存リストにマージ（idで照合）。"
            "in_progressは同時に1つのみ許可。最大20アイテム。"
        ),
        "en": (
            "Create or update a structured task checklist for the current session. "
            "Use when a task requires 3 or more distinct steps. "
            "merge=false replaces the entire list; merge=true merges by id. "
            "Only one task may be in_progress at a time. Maximum 20 items."
        ),
    },
    "schema.todo_write.todos": {
        "ja": "タスクアイテムの配列",
        "en": "Array of todo items",
    },
    "schema.todo_write.id": {
        "ja": "タスクの一意識別子",
        "en": "Unique identifier for the todo item",
    },
    "schema.todo_write.content": {
        "ja": "タスクの内容・説明",
        "en": "Description/content of the todo item",
    },
    "schema.todo_write.status": {
        "ja": "タスクの状態 (pending=未着手, in_progress=実行中, completed=完了)",
        "en": "Task status (pending=not started, in_progress=working on, completed=done)",
    },
    "schema.todo_write.merge": {
        "ja": "trueで既存リストにマージ（idで照合し、変更のあるフィールドのみ更新）。falseで全置換。デフォルトfalse",
        "en": (
            "If true, merge into existing todos by id (update only changed fields). "
            "If false, replace the entire list. Default false."
        ),
    },
}
