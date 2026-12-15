# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.

"""Domain-specific i18n strings."""

from __future__ import annotations

STRINGS: dict[str, dict[str, str]] = {
    "priming.peer_notes_header": {
        "ja": "## この人についてのメモ",
        "en": "## Notes about this person",
        "ko": "## 이 사람에 대한 메모",
    },
    "conversation.activity_context_header": {
        "ja": "## セッション中のその他の活動",
        "en": "## Other activity during session",
    },
    "conversation.ellipsis_omitted": {
        "ja": "...(前半省略)...",
        "en": "...(earlier omitted)...",
    },
    "conversation.existing_summary_header": {
        "ja": "## 既存の要約",
        "en": "## Existing summary",
    },
    "conversation.history_summary_header": {
        "ja": "### 会話の要約（{count}ターン分）",
        "en": "### Conversation summary ({count} turns)",
    },
    "conversation.integrate_instruction": {
        "ja": "上記を統合した新しい要約を作成してください。",
        "en": "Please create a new integrated summary of the above.",
    },
    "conversation.new_turns_header": {
        "ja": "## 新しい会話ターン",
        "en": "## New conversation turns",
    },
    "conversation.recent_conversation_header": {
        "ja": "### 直近の会話",
        "en": "### Recent conversation",
    },
    "conversation.resolution_summary": {
        "ja": "解決済み: {item}",
        "en": "Resolved: {item}",
    },
    "conversation.role_you": {
        "ja": "あなた",
        "en": "You",
    },
    "conversation.summary_ack": {
        "ja": "承知しました。これまでの会話内容を把握しました。",
        "en": "Understood. I have grasped the conversation so far.",
    },
    "conversation.summary_label": {
        "ja": "[会話の要約（{count}ターン分）]",
        "en": "[Conversation summary ({count} turns)]",
    },
    "conversation.title_fallback": {
        "ja": "会話",
        "en": "Conversation",
    },
    "conversation.tools_executed": {
        "ja": "[実行ツール: {tool_names}]",
        "en": "[Tools used: {tool_names}]",
    },
    "conversation.tools_used": {
        "ja": "[使用ツール: {tools}]",
        "en": "[Tools used: {tools}]",
    },
    "conversation.truncated_suffix": {
        "ja": ("\n[...truncated, original {length} chars]"),
        "en": ("\n[...truncated, original {length} chars]"),
    },
    # "dedup.messages_merged" removed: consolidate_messages() abolished in dedup overhaul
    "dedup.overflow_inbox_summary": {
        "ja": "⚠️ 未処理メッセージ {count}件（state/overflow_inbox/、read_memory_file で確認・処理後 archive_memory_file）",
        "en": "⚠️ {count} unprocessed messages (state/overflow_inbox/; review with read_memory_file and archive after processing)",
    },
    "manager.action_log_header": {
        "ja": ("# {date} 行動ログ\n\n"),
        "en": ("# {date} Action log\n\n"),
    },
    "priming.important_knowledge_header": {
        "ja": "### [IMPORTANT] 知識（要約ポインタ）",
        "en": "### [IMPORTANT] Knowledge (summary pointers)",
        "ko": "### [IMPORTANT] 지식（요약 포인터）",
    },
    "priming.pending_human_notifications_header": {
        "ja": "## 未処理の人間通知（直近24時間）",
        "en": "## Pending Human Notifications (last 24h)",
        "ko": "## 미처리 사람 알림（최근 24시간）",
    },
    "priming.timeline_header": {
        "ja": "## 進行タイムライン（直近24時間）",
        "en": "## Company Timeline (last 24h)",
    },
    "priming.timeline_activity_header": {
        "ja": "## 他の anima の活動（直近24時間）",
        "en": "## Other animas' activity (last 24h)",
    },
    "priming.timeline_line": {
        "ja": "- [{time_str}] {kind} {from_name}: {text}{marks}",
        "en": "- [{time_str}] {kind} {from_name}: {text}{marks}",
    },
    "priming.timeline_direction_line": {
        "ja": "- [{time_str}] {kind} {from_name}→{to_name}: {text}{marks}",
        "en": "- [{time_str}] {kind} {from_name}->{to_name}: {text}{marks}",
    },
    "priming.timeline_labeled_line": {
        "ja": "- [{time_str}] [{label}] {kind} {from_name}: {text}{marks}",
        "en": "- [{time_str}] [{label}] {kind} {from_name}: {text}{marks}",
    },
    "priming.timeline_unread_mark": {
        "ja": "（未読）",
        "en": " (unread)",
    },
    "priming.timeline_update_mark": {
        "ja": "（更新）",
        "en": " (update)",
    },
    "priming.about_sender": {
        "ja": "### {sender_name} について",
        "en": "### About {sender_name}",
    },
    "priming.completed_bg_tasks_header": {
        "ja": "## 完了済みバックグラウンドタスク",
        "en": "## Completed Background Tasks",
    },
    "priming.outbound_header": {
        "ja": "## 直近のアウトバウンド行動",
        "en": "## Recent Outbound Actions",
    },
    "priming.outbound_posted": {
        "ja": "- [{time_str}] #{ch} に投稿済み: 「{text_preview}」",
        "en": '- [{time_str}] Posted to #{ch}: "{text_preview}"',
    },
    "priming.outbound_sent": {
        "ja": "- [{time_str}] {to} にメッセージ送信済み: 「{text_preview}」",
        "en": '- [{time_str}] Message sent to {to}: "{text_preview}"',
    },
    "priming.human_notification_summary": {
        "ja": "[{time_str}] {summary}",
        "en": "[{time_str}] {summary}",
        "ko": "[{time_str}] {summary}",
    },
    "priming.pending_tasks_header": {
        "ja": "### 未完了タスク",
        "en": "### Pending Tasks",
    },
    "priming.board_unread": {
        "ja": "#{channel} 未読 {unread} 件（うちあなた宛て {to_me} 件）",
        "en": "#{channel}: {unread} unread ({to_me} addressed to you)",
        "ko": "#{channel} 미독 {unread}건（그중 내게 온 {to_me}건）",
        "zh": "#{channel} 未读 {unread} 条（其中 @你 {to_me} 条）",
    },
    "priming.section_intro": {
        "ja": "以下は、この会話に関連してあなたが自然に想起した記憶です。",
        "en": "Below are memories you naturally recalled relevant to this conversation.",
    },
    "priming.section_title": {
        "ja": "## あなたが思い出していること",
        "en": "## What you recall",
    },
    "shortterm.already_sent_note": {
        "ja": "**注意: 以下の内容は既にユーザーに送信済みです。繰り返さないでください。**",
        "en": ("**Note: The following content has already been sent to the user. Do NOT repeat it.**"),
    },
    "shortterm.context_usage": {
        "ja": "- コンテキスト使用率: {value}",
        "en": "- Context usage: {value}",
    },
    "shortterm.ellipsis_omitted": {
        "ja": ("...(前半省略)...\n"),
        "en": ("...(earlier omitted)...\n"),
    },
    "shortterm.meta_header": {
        "ja": "## メタ情報",
        "en": "## Meta",
    },
    "shortterm.none": {
        "ja": "(なし)",
        "en": "(none)",
    },
    "shortterm.notes_header": {
        "ja": "## 補足",
        "en": "## Notes",
    },
    "shortterm.original_request": {
        "ja": "## 元の依頼",
        "en": "## Original request",
    },
    "shortterm.session_id": {
        "ja": "- セッションID: {value}",
        "en": "- Session ID: {value}",
    },
    "shortterm.timestamp": {
        "ja": "- 時刻: {value}",
        "en": "- Timestamp: {value}",
    },
    "shortterm.title": {
        "ja": "# 短期記憶（セッション引き継ぎ）",
        "en": "# Short-term memory (session continuation)",
    },
    "shortterm.tools_used_recent": {
        "ja": "## 使用したツール（直近）",
        "en": "## Tools used (recent)",
    },
    "shortterm.trigger": {
        "ja": "- トリガー: {value}",
        "en": "- Trigger: {value}",
    },
    "shortterm.turn_count": {
        "ja": "- ターン数: {value}",
        "en": "- Turn count: {value}",
    },
    "shortterm.work_so_far": {
        "ja": "## これまでの作業内容",
        "en": "## Work so far",
    },
    "consolidation.no_errors": {
        "ja": "（エラーなし / No errors）",
        "en": "(No errors)",
    },
    "memory_hygiene.header": {
        "ja": "## 記憶衛生の整理対象",
        "en": "## Memory hygiene items to organize",
        "ko": "## 기억 위생 정리 대상",
    },
    "memory_hygiene.merged_leftovers": {
        "ja": (
            "### 統合遺物 (`_merged_*`)\n"
            "内容を確認し、既存のknowledgeファイルへ吸収するか正式名にリネームし、重複を削除してください。"
        ),
        "en": (
            "### Merge leftovers (`_merged_*`)\n"
            "Review the contents, absorb them into existing knowledge files or rename them formally, "
            "and remove duplicates."
        ),
        "ko": (
            "### 통합 잔재 (`_merged_*`)\n"
            "내용을 확인하고 기존 knowledge 파일에 흡수하거나 정식 이름으로 변경한 뒤 중복을 제거하세요."
        ),
    },
    "memory_hygiene.inherited_dirs": {
        "ja": (
            "### 継承ディレクトリ (`inherited-*/`)\n"
            "有効な内容は自分のknowledge体系へ移し、残骸は `archive_memory_file` でアーカイブしてください。"
        ),
        "en": (
            "### Inherited directories (`inherited-*/`)\n"
            "Move useful content into your knowledge structure and archive remnants with "
            "`archive_memory_file`."
        ),
        "ko": (
            "### 상속 디렉터리 (`inherited-*/`)\n"
            "유효한 내용은 자신의 knowledge 체계로 옮기고 잔재는 `archive_memory_file`로 아카이브하세요."
        ),
    },
    "memory_hygiene.mdc_files": {
        "ja": ("### `.mdc` ファイル\n内容を確認して `.md` として保存し直し、元ファイルをアーカイブしてください。"),
        "en": ("### `.mdc` files\nReview each file, save it again as `.md`, and archive the original."),
        "ko": ("### `.mdc` 파일\n내용을 확인하여 `.md`로 다시 저장하고 원본 파일을 아카이브하세요."),
    },
    "memory_hygiene.oversized_knowledge": {
        "ja": (
            "### 32KB超のknowledgeファイル\n"
            "テーマ別に分割してください。要約による圧縮は禁止です。"
            "固有名詞・数値・日付・ID・手順は必ず全て分割先ファイルに残してください。"
        ),
        "en": (
            "### Knowledge files over 32 KB\n"
            "Split them by topic. Compressing by summarization is forbidden: "
            "every proper noun, number, date, ID, and procedure must be preserved in the split files."
        ),
        "ko": (
            "### 32KB를 초과하는 knowledge 파일\n"
            "주제별로 분할하세요. 요약을 통한 압축은 금지입니다. "
            "고유명사·수치·날짜·ID·절차는 반드시 분할된 파일에 모두 남기세요."
        ),
    },
    "memory_hygiene.noncanonical_archive_dirs": {
        "ja": ("### 非標準のアーカイブディレクトリ\n内容を確認し、標準の `knowledge/archive/` へ整理してください。"),
        "en": (
            "### Non-canonical archive directories\n"
            "Review their contents and organize them under the canonical `knowledge/archive/`."
        ),
        "ko": ("### 비표준 아카이브 디렉터리\n내용을 확인하여 표준 `knowledge/archive/` 아래로 정리하세요."),
    },
    "memory_hygiene.remaining": {
        "ja": "- ほか {count}件",
        "en": "- {count} more item(s)",
        "ko": "- 그 외 {count}건",
    },
}
