from __future__ import annotations
# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.


"""Canonical tool schema definitions and format converters.

All tool schemas are defined once in a provider-neutral format and converted
to Anthropic or LiteLLM/OpenAI formats on demand.  This eliminates the
duplicate definitions that previously lived in ``_build_a2_tools()`` and
``_build_anthropic_tools()``.
"""

import logging
from typing import Any

from core.exceptions import ToolConfigError  # noqa: F401

logger = logging.getLogger("animaworks.tool_schemas")


# ── DB description overlay ──────────────────────────────────


def apply_db_descriptions(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Override tool descriptions from DB if available.

    Uses a single ``list_descriptions()`` call to avoid N+1 queries.
    """
    from core.tooling.prompt_db import get_prompt_store

    store = get_prompt_store()
    if store is None:
        return tools
    all_descs = store.list_descriptions()
    if not all_descs:
        return tools
    desc_map = {d["name"]: d["description"] for d in all_descs}
    result = []
    for t in tools:
        db_desc = desc_map.get(t["name"])
        if db_desc is not None:
            t = {**t, "description": db_desc}
        result.append(t)
    return result


# ── Canonical definitions ────────────────────────────────────
#
# Format: {"name", "description", "parameters"} where ``parameters`` is a
# standard JSON Schema object.  This is convertible to both Anthropic
# (``input_schema``) and OpenAI/LiteLLM (``function.parameters``) formats.

MEMORY_TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_memory",
        "description": (
            "Search the anima's long-term memory "
            "(knowledge, episodes, procedures) by keyword."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search keyword"},
                "scope": {
                    "type": "string",
                    "enum": ["knowledge", "episodes", "procedures", "common_knowledge", "all"],
                    "description": "Memory category to search",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_memory_file",
        "description": "Read a file from the anima's memory directory by relative path.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path within anima dir",
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_memory_file",
        "description": "Write or append to a file in the anima's memory directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "mode": {"type": "string", "enum": ["overwrite", "append"]},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "archive_memory_file",
        "description": (
            "Archive a memory file (knowledge, procedures) that is no longer needed. "
            "The file is moved to archive/ directory, not permanently deleted. "
            "Use this to clean up stale, outdated, or redundant memory files."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path within anima dir (e.g. 'knowledge/old-info.md')",
                },
                "reason": {
                    "type": "string",
                    "description": "Reason for archiving (e.g. 'superseded by new-info.md')",
                },
            },
            "required": ["path", "reason"],
        },
    },
    {
        "name": "send_message",
        "description": (
            "Send a direct message to another anima or a human user. "
            "DM is limited to max 2 recipients per run, 1 message each, "
            "with intent 'report', 'delegation', or 'question' only. "
            "For acknowledgments, FYI, or messages to 3+ people, "
            "use post_channel (Board) instead."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "to": {
                    "type": "string",
                    "description": (
                        "Recipient name. Can be an anima name (e.g. 'sakura') "
                        "or a human alias (e.g. 'user', 'owner'). "
                        "Messages to human aliases are automatically delivered "
                        "via the configured external channel."
                    ),
                },
                "content": {"type": "string", "description": "Message content"},
                "reply_to": {"type": "string", "description": "Message ID to reply to"},
                "thread_id": {"type": "string", "description": "Thread ID"},
                "intent": {
                    "type": "string",
                    "description": (
                        "Message intent (REQUIRED for DM). "
                        "Permitted values: 'report', 'delegation', 'question'. "
                        "'delegation' = task assignment to subordinate, "
                        "'report' = status/result to supervisor, "
                        "'question' = ask a specific question requiring a response. "
                        "Acknowledgments, thanks, and FYI must use "
                        "post_channel (Board) instead of DM."
                    ),
                },
            },
            "required": ["to", "content", "intent"],
        },
    },
]

CHANNEL_TOOLS: list[dict[str, Any]] = [
    {
        "name": "post_channel",
        "description": (
            "Boardの共有チャネルにメッセージを投稿する。"
            "チーム全体に共有すべき情報はgeneralチャネルに、"
            "運用・インフラ関連はopsチャネルに投稿する。"
            "全Animaが閲覧できるため、解決済み情報の共有や"
            "お知らせに使うこと。1対1の連絡にはsend_messageを使う。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "channel": {
                    "type": "string",
                    "description": "チャネル名 (general=全体共有, ops=運用系)",
                },
                "text": {
                    "type": "string",
                    "description": "投稿するメッセージ本文。@名前 でメンション可能（メンション先にDM通知される）。@all で起動中の全員にDM通知",
                },
            },
            "required": ["channel", "text"],
        },
    },
    {
        "name": "read_channel",
        "description": (
            "Boardの共有チャネルの直近メッセージを読む。"
            "他のAnimaやユーザーが共有した情報を確認できる。"
            "human_only=trueでユーザー発言のみフィルタリング可能。"
            "inbox はチャネルではないため指定不可（inbox はシステムが自動処理）。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "channel": {
                    "type": "string",
                    "description": "チャネル名 (general, ops)",
                },
                "limit": {
                    "type": "integer",
                    "description": "取得件数（デフォルト: 20）",
                },
                "human_only": {
                    "type": "boolean",
                    "description": "trueの場合、人間の発言のみ返す",
                },
            },
            "required": ["channel"],
        },
    },
    {
        "name": "read_dm_history",
        "description": (
            "特定の相手との過去のDM履歴を読む。"
            "send_messageで送受信したメッセージの履歴を時系列で確認できる。"
            "以前のやり取りの文脈を確認したいときに使う。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "peer": {
                    "type": "string",
                    "description": "DM相手の名前",
                },
                "limit": {
                    "type": "integer",
                    "description": "取得件数（デフォルト: 20）",
                },
            },
            "required": ["peer"],
        },
    },
    {
        "name": "manage_channel",
        "description": (
            "Boardチャネルのアクセス制御(ACL)を管理する。"
            "チャネルの作成、メンバーの追加・削除、チャネル情報の確認ができる。"
            "メンバーリストが空のチャネル（general, ops等）は全員アクセス可能。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["create", "add_member", "remove_member", "info"],
                    "description": (
                        "操作種別。create=チャネル作成, "
                        "add_member=メンバー追加, "
                        "remove_member=メンバー削除, "
                        "info=チャネル情報表示"
                    ),
                },
                "channel": {
                    "type": "string",
                    "description": "チャネル名（小文字英数字・ハイフン・アンダースコア）",
                },
                "members": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "対象メンバー名リスト（create時は初期メンバー、add/remove時は操作対象）",
                },
                "description": {
                    "type": "string",
                    "description": "チャネルの説明（create時のみ）",
                },
            },
            "required": ["action", "channel"],
        },
    },
]

FILE_TOOLS: list[dict[str, Any]] = [
    {
        "name": "read_file",
        "description": (
            "Read a file with line numbers. "
            "For large files, use offset and limit to read specific sections. "
            "Output lines are numbered in 'N|content' format."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute file path"},
                "offset": {
                    "type": "integer",
                    "description": "Starting line number (1-based, default: 1)",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of lines to read",
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write content to a file (subject to permissions).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute file path"},
                "content": {"type": "string", "description": "File content"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "edit_file",
        "description": "Replace a specific string in a file.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute file path"},
                "old_string": {"type": "string", "description": "Text to find"},
                "new_string": {"type": "string", "description": "Replacement text"},
            },
            "required": ["path", "old_string", "new_string"],
        },
    },
    {
        "name": "execute_command",
        "description": "Execute a shell command (subject to permissions allow-list).",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to run"},
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconds (default 30)",
                },
            },
            "required": ["command"],
        },
    },
]

SEARCH_TOOLS: list[dict[str, Any]] = [
    {
        "name": "web_fetch",
        "description": (
            "Fetch content from a URL and return it as markdown. "
            "Use this to read web pages, documentation, articles. "
            "Content is from external sources (untrusted). "
            "Results may be truncated for large pages."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The URL to fetch (must be fully-formed, HTTPS preferred)",
                },
            },
            "required": ["url"],
        },
    },
    {
        "name": "search_code",
        "description": (
            "Search for a text pattern in files using regex. "
            "Returns matching lines with file paths and line numbers. "
            "Use this instead of execute_command with grep."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Regex pattern to search for",
                },
                "path": {
                    "type": "string",
                    "description": "Directory or file path to search in (default: anima_dir)",
                },
                "glob": {
                    "type": "string",
                    "description": "File glob filter (e.g. '*.py', '*.md')",
                },
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "list_directory",
        "description": (
            "List files and directories at a given path. "
            "Supports glob patterns for filtering. "
            "Use this instead of execute_command with ls or find."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Directory path (default: anima_dir)",
                },
                "pattern": {
                    "type": "string",
                    "description": "Glob pattern filter (e.g. '**/*.py')",
                },
                "recursive": {
                    "type": "boolean",
                    "description": "Include subdirectories (default: false)",
                },
            },
        },
    },
]

NOTIFICATION_TOOLS: list[dict[str, Any]] = [
    {
        "name": "call_human",
        "description": (
            "人間の管理者に連絡します。"
            "重要な報告、問題のエスカレーション、判断が必要な事項がある場合に使用してください。"
            "チャット画面と外部通知チャネル（Slack等）の両方に届きます。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "subject": {
                    "type": "string",
                    "description": "通知の件名（簡潔に）",
                },
                "body": {
                    "type": "string",
                    "description": "通知の本文（詳細な報告内容）",
                },
                "priority": {
                    "type": "string",
                    "enum": ["low", "normal", "high", "urgent"],
                    "description": "通知の優先度（デフォルト: normal）",
                },
            },
            "required": ["subject", "body"],
        },
    },
]

DISCOVERY_TOOLS: list[dict[str, Any]] = []

USE_TOOL: list[dict[str, Any]] = [
    {
        "name": "use_tool",
        "description": (
            "Execute an external tool action. "
            "Combines tool_name and action to dispatch to the appropriate "
            "external tool module (e.g. chatwork + send → chatwork_send). "
            "Available tools depend on permissions.md settings. "
            "Use the 'skill' tool to look up detailed usage for each tool."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "tool_name": {
                    "type": "string",
                    "description": (
                        "External tool module name "
                        "(e.g. 'chatwork', 'slack', 'gmail', 'web_search', "
                        "'github', 'aws_collector', 'image_gen', 'x_search', "
                        "'transcribe', 'local_llm', 'google_calendar')"
                    ),
                },
                "action": {
                    "type": "string",
                    "description": (
                        "Action/subcommand to execute within the tool "
                        "(e.g. 'send', 'read', 'search', 'query', 'list')"
                    ),
                },
                "args": {
                    "type": "object",
                    "description": (
                        "Arguments to pass to the tool action. "
                        "Refer to the tool's skill documentation for "
                        "required and optional parameters."
                    ),
                },
            },
            "required": ["tool_name", "action"],
        },
    },
]

TOOL_MANAGEMENT_TOOLS: list[dict[str, Any]] = [
    {
        "name": "refresh_tools",
        "description": (
            "Re-scan personal and common tool directories to discover "
            "newly created tools. Call this after creating a new tool "
            "file to make it immediately available in the current session."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "share_tool",
        "description": (
            "Copy a personal tool to common_tools/ so all animas can use it. "
            "The tool file is copied from your tools/ directory to the shared "
            "common_tools/ directory."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "tool_name": {
                    "type": "string",
                    "description": "Tool file name without .py extension",
                },
            },
            "required": ["tool_name"],
        },
    },
]

ADMIN_TOOLS: list[dict[str, Any]] = [
    {
        "name": "create_anima",
        "description": (
            "Create a new Digital Anima from a character sheet. "
            "Pass the character sheet content directly via character_sheet_content, "
            "or specify a path via character_sheet_path. "
            "The factory creates the directory structure atomically, "
            "and the new anima self-configures via bootstrap on first startup."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "character_sheet_content": {
                    "type": "string",
                    "description": (
                        "Character sheet markdown content as a string. "
                        "Preferred over character_sheet_path. "
                        "Must include required sections: 基本情報, 人格, 役割・行動方針."
                    ),
                },
                "character_sheet_path": {
                    "type": "string",
                    "description": (
                        "Path to the character_sheet.md file "
                        "(absolute or relative to anima_dir). "
                        "Ignored if character_sheet_content is provided."
                    ),
                },
                "name": {
                    "type": "string",
                    "description": "Anima name (lowercase alphanumeric). If omitted, extracted from sheet.",
                },
                "supervisor": {
                    "type": "string",
                    "description": (
                        "Supervisor person name (lowercase). "
                        "Overrides the 上司 field in the character sheet. "
                        "If omitted, falls back to the sheet value, "
                        "then to the calling person."
                    ),
                },
                "role": {
                    "type": "string",
                    "enum": ["engineer", "researcher", "manager", "writer", "ops", "general"],
                    "description": (
                        "Role template to apply. Determines specialty prompt, "
                        "default model, and execution parameters. "
                        "Default: general."
                    ),
                },
            },
            "required": [],
        },
    },
]

SUPERVISOR_TOOLS: list[dict[str, Any]] = [
    {
        "name": "disable_subordinate",
        "description": (
            "部下のAnimaを休止させる（プロセス停止 + 自動復帰防止）。"
            "自分の直属部下のみ操作可能。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "休止させる部下のAnima名（例: hinata）",
                },
                "reason": {
                    "type": "string",
                    "description": "休止理由（activity_logに記録される）",
                },
            },
            "required": ["name"],
        },
    },
    {
        "name": "enable_subordinate",
        "description": (
            "休止中の部下のAnimaを復帰させる。"
            "自分の直属部下のみ操作可能。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "復帰させる部下のAnima名（例: hinata）",
                },
            },
            "required": ["name"],
        },
    },
    {
        "name": "set_subordinate_model",
        "description": (
            "部下のLLMモデルを変更する（直属部下のみ可能）。\n"
            "変更は即時 config.json に保存されるが、実行中プロセスへの反映には "
            "restart_subordinate を併用すること。\n\n"
            "指定するモデル名は provider/model_name 形式（Claude は prefix 不要）。\n"
            "KNOWN_MODELS 外の名前を指定した場合も警告のみで処理は続行する。\n\n"
            "主なモデル名:\n"
            "  [Mode S / Claude]\n"
            "  claude-opus-4-6            最高性能・推奨\n"
            "  claude-sonnet-4-6          バランス型・推奨\n"
            "  claude-haiku-4-5-20251001  軽量・高速（レガシー）\n"
            "  [Mode A / OpenAI]\n"
            "  openai/gpt-4.1             最新・コーディング強\n"
            "  openai/gpt-4.1-mini        高速・低コスト\n"
            "  openai/o4-mini-2025-04-16  推論・低コスト\n"
            "  [Mode A / Google]\n"
            "  google/gemini-2.5-pro      最高性能\n"
            "  google/gemini-2.5-flash    高速バランス\n"
            "  [Mode A / xAI]\n"
            "  xai/grok-4                 最新Grok\n"
            "  [Mode A / Ollama local]\n"
            "  ollama/glm-4.7             ローカル・tool_use対応\n"
            "  [Mode B / Ollama local]\n"
            "  ollama/gemma3:12b          中型ローカル\n"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "変更する部下のAnima名",
                },
                "model": {
                    "type": "string",
                    "description": "新しいモデル名（例: claude-sonnet-4-6, openai/gpt-4.1）",
                },
                "reason": {
                    "type": "string",
                    "description": "変更理由（activity_log に記録される）",
                },
            },
            "required": ["name", "model"],
        },
    },
    {
        "name": "set_subordinate_background_model",
        "description": (
            "部下のバックグラウンドモデル（heartbeat/cron用）を変更する（直属部下のみ可能）。\n"
            "変更は即時 status.json に保存される。反映には restart_subordinate を併用すること。\n\n"
            "バックグラウンドモデル未設定時はメインモデル（model）がそのまま使用される。\n"
            "クリアするには model に空文字 '' を指定する。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "対象の部下Anima名",
                },
                "model": {
                    "type": "string",
                    "description": "バックグラウンドモデル名（空文字でクリア）",
                },
                "credential": {
                    "type": "string",
                    "description": "credential名（省略可）",
                },
                "reason": {
                    "type": "string",
                    "description": "変更理由",
                },
            },
            "required": ["name", "model"],
        },
    },
    {
        "name": "restart_subordinate",
        "description": (
            "部下のAnimaプロセスを再起動する（直属部下のみ可能）。\n"
            "モデル変更（set_subordinate_model）後に呼び出すことで新モデルを即時反映できる。\n"
            "Reconciliation ループが 30 秒以内にプロセスを再起動する。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "再起動する部下のAnima名",
                },
                "reason": {
                    "type": "string",
                    "description": "再起動理由（activity_log に記録される）",
                },
            },
            "required": ["name"],
        },
    },
    {
        "name": "org_dashboard",
        "description": (
            "配下全体の組織ダッシュボードを表示する。"
            "各Animaのプロセス状態・最終アクティビティ時刻・現在タスク要約・タスク数を"
            "ツリー形式で一覧する。配下が多い場合も全員分を返す。"
        ),
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "ping_subordinate",
        "description": (
            "配下のAnimaの生存確認を行う。"
            "name を省略すると全配下を一括 ping する。"
            "指定すると単一Animaのみ確認する。"
            "プロセス状態・最終アクティビティ時刻・経過時間を返す。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "確認するAnima名（省略時は全配下）",
                },
            },
        },
    },
    {
        "name": "read_subordinate_state",
        "description": (
            "配下のAnimaの現在のタスク状態を読み取る。"
            "current_task.md（進行中タスク）と pending.md（保留タスク）の内容を返す。"
            "直属部下だけでなく孫以下の配下も指定可能。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "読み取る配下のAnima名",
                },
            },
            "required": ["name"],
        },
    },
    {
        "name": "delegate_task",
        "description": (
            "直属部下にタスクを委譲する。部下のタスクキューにタスクを追加し、"
            "同時にDMで指示を送信する。自分側にも追跡用エントリが作成される。"
            "直属部下のみ操作可能。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "委譲先の直属部下のAnima名",
                },
                "instruction": {
                    "type": "string",
                    "description": "タスクの指示内容",
                },
                "summary": {
                    "type": "string",
                    "description": "タスクの1行要約",
                },
                "deadline": {
                    "type": "string",
                    "description": "期限（相対形式: '30m', '2h', '1d' または ISO8601）",
                },
            },
            "required": ["name", "instruction", "deadline"],
        },
    },
    {
        "name": "task_tracker",
        "description": (
            "delegate_task で委譲したタスクの進捗を追跡する。"
            "自分のタスクキューから delegated ステータスのエントリを取得し、"
            "部下側の最新ステータスと突き合わせて返す。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["all", "active", "completed"],
                    "description": "フィルタ（all: 全件, active: 進行中, completed: 完了済み）。デフォルト: active",
                },
            },
        },
    },
    {
        "name": "audit_subordinate",
        "description": (
            "配下のAnimaの直近活動を包括的に監査する。"
            "活動サマリー・タスク状況・エラー頻度・ツール使用統計・通信パターンを"
            "構造化レポートとして返す。定期的なパフォーマンスレビューに使う。"
            "直属部下だけでなく孫以下の配下も指定可能。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "監査対象の配下Anima名",
                },
                "days": {
                    "type": "integer",
                    "description": "監査期間（日数、デフォルト: 1）",
                },
            },
            "required": ["name"],
        },
    },
]

CHECK_PERMISSIONS_TOOLS: list[dict[str, Any]] = [
    {
        "name": "check_permissions",
        "description": (
            "自分に現在許可されているツール・外部ツール・ファイルアクセスの一覧を確認する。"
            "何が使えて何が使えないかを事前に把握し、試行→失敗のサイクルを防ぐ。"
        ),
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
]

PROCEDURE_TOOLS: list[dict[str, Any]] = [
    {
        "name": "report_procedure_outcome",
        "description": (
            "Report the outcome of following a procedure or skill. "
            "Updates success/failure counts and confidence. "
            "Call this after completing a procedure to track its reliability."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Relative path to the procedure or skill file "
                        "(e.g. 'procedures/deploy.md' or 'skills/git-flow.md')"
                    ),
                },
                "success": {
                    "type": "boolean",
                    "description": "Whether the procedure succeeded",
                },
                "notes": {
                    "type": "string",
                    "description": "Optional notes on what worked or failed",
                },
            },
            "required": ["path", "success"],
        },
    },
]

KNOWLEDGE_TOOLS: list[dict[str, Any]] = [
    {
        "name": "report_knowledge_outcome",
        "description": (
            "Report the usefulness of a knowledge file. "
            "Updates success/failure counts and confidence. "
            "Call this after using knowledge that was helpful (success=true) "
            "or found to be inaccurate/irrelevant (success=false)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Relative path to the knowledge file "
                        "(e.g. 'knowledge/deployment-notes.md')"
                    ),
                },
                "success": {
                    "type": "boolean",
                    "description": (
                        "Whether the knowledge was useful/accurate (true) "
                        "or inaccurate/irrelevant (false)"
                    ),
                },
                "notes": {
                    "type": "string",
                    "description": "Optional notes on what was useful or inaccurate",
                },
            },
            "required": ["path", "success"],
        },
    },
]

VAULT_TOOLS: list[dict[str, Any]] = [
    {
        "name": "vault_get",
        "description": (
            "暗号化されたクレデンシャルvaultから値を取得する。"
            "APIキー、パスワード、トークンなどの秘密情報を安全に保管・取得できる。"
            "sectionとkeyを指定して値を取得する。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "section": {
                    "type": "string",
                    "description": "セクション名（例: 'shared', 'bitwarden', 'bank'）",
                },
                "key": {
                    "type": "string",
                    "description": "キー名（例: 'api_key', 'master_password'）",
                },
            },
            "required": ["section", "key"],
        },
    },
    {
        "name": "vault_store",
        "description": (
            "暗号化されたクレデンシャルvaultに値を保存する。"
            "APIキー、パスワード、トークンなどの秘密情報を暗号化して保管する。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "section": {
                    "type": "string",
                    "description": "セクション名（例: 'shared', 'bitwarden', 'bank'）",
                },
                "key": {
                    "type": "string",
                    "description": "キー名（例: 'api_key', 'master_password'）",
                },
                "value": {
                    "type": "string",
                    "description": "保存する値（暗号化されて保存される）",
                },
            },
            "required": ["section", "key", "value"],
        },
    },
    {
        "name": "vault_list",
        "description": (
            "暗号化されたクレデンシャルvaultのセクション・キー一覧を表示する。"
            "値は表示されない（セクション名とキー名のみ）。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "section": {
                    "type": "string",
                    "description": "セクション名（省略時は全セクション一覧）",
                },
            },
        },
    },
]

SKILL_TOOLS: list[dict[str, Any]] = [
    {
        "name": "skill",
        "description": "スキル・手順書を発動する。skill_nameで指定したスキルの全文を返す。",  # Enriched at runtime via build_skill_tool_description()
        "parameters": {
            "type": "object",
            "properties": {
                "skill_name": {
                    "type": "string",
                    "description": "発動するスキル名（個人スキル、共通スキル、手順書）",
                },
                "context": {
                    "type": "string",
                    "description": "スキルに渡す補足コンテキスト（任意）",
                },
            },
            "required": ["skill_name"],
        },
    },
    {
        "name": "create_skill",
        "description": (
            "スキルをディレクトリ構造で作成する。"
            "SKILL.md（frontmatter + 本文）を生成し、"
            "オプションでreferences/やtemplates/にファイルを配置する。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "skill_name": {
                    "type": "string",
                    "description": "スキル名（ケバブケース。例: my-skill）",
                },
                "description": {
                    "type": "string",
                    "description": "frontmatter description（トリガーキーワード含む）",
                },
                "body": {
                    "type": "string",
                    "description": "SKILL.md本文（Markdown）",
                },
                "location": {
                    "type": "string",
                    "enum": ["personal", "common"],
                    "description": "保存先。personal=個人スキル、common=共通スキル。デフォルト: personal",
                },
                "references": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "filename": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["filename", "content"],
                    },
                    "description": "references/ に配置するファイル群（任意）",
                },
                "templates": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "filename": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["filename", "content"],
                    },
                    "description": "templates/ に配置するファイル群（任意）",
                },
                "allowed_tools": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "frontmatter allowed_tools（任意）",
                },
            },
            "required": ["skill_name", "description", "body"],
        },
    },
]

BACKGROUND_TASK_TOOLS: list[dict[str, Any]] = [
    {
        "name": "check_background_task",
        "description": (
            "バックグラウンドタスクの状態を確認する。"
            "task_idを指定して、実行中・完了・失敗の状態と結果を取得する。"
            "ツール呼び出しが background ステータスで返された場合に使用する。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "確認するタスクのID（submit時に返されたID）",
                },
            },
            "required": ["task_id"],
        },
    },
    {
        "name": "list_background_tasks",
        "description": (
            "バックグラウンドタスクの一覧を取得する。"
            "ステータスでフィルタリング可能（running/completed/failed）。"
            "省略時は全件を返す。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["running", "completed", "failed", "pending"],
                    "description": "フィルタするステータス（省略時は全件）",
                },
            },
        },
    },
]

PLAN_TASKS_TOOLS: list[dict[str, Any]] = [
    {
        "name": "plan_tasks",
        "description": (
            "Submit multiple tasks as a DAG for parallel/serial execution. "
            "Independent tasks with parallel=true run concurrently. "
            "Tasks with depends_on wait for all listed tasks to complete. "
            "Results from completed dependencies are automatically injected "
            "into dependent task context."
        ),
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
                        },
                        "required": ["task_id", "title", "description"],
                    },
                    "minItems": 1,
                },
            },
            "required": ["batch_id", "tasks"],
        },
    },
]

TASK_TOOLS: list[dict[str, Any]] = [
    {
        "name": "add_task",
        "description": (
            "タスクキューに新しいタスクを追加する。"
            "人間からの指示は必ず source='human' で記録すること。"
            "Anima間の委任は source='anima' で記録する。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "enum": ["human", "anima"],
                    "description": "タスクの発生源 (human=人間からの指示, anima=Anima間委任)",
                },
                "original_instruction": {
                    "type": "string",
                    "description": "元の指示文（委任時は原文引用を含める）",
                },
                "assignee": {
                    "type": "string",
                    "description": "担当者名（自分自身または委任先のAnima名）",
                },
                "summary": {
                    "type": "string",
                    "description": "タスクの1行要約",
                },
                "deadline": {
                    "type": "string",
                    "description": "期限（必須）。相対形式 '30m','2h','1d' またはISO8601。例: '1h' = 1時間後",
                },
                "relay_chain": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "委任経路（例: ['owner', 'sakura', 'rin']）",
                },
            },
            "required": ["source", "original_instruction", "assignee", "summary", "deadline"],
        },
    },
    {
        "name": "update_task",
        "description": (
            "タスクのステータスを更新する。"
            "完了時は status='done'、中断時は status='cancelled' に設定する。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "タスクID（add_task時に返されたID）",
                },
                "status": {
                    "type": "string",
                    "enum": ["pending", "in_progress", "done", "cancelled", "blocked", "failed"],
                    "description": "新しいステータス",
                },
                "summary": {
                    "type": "string",
                    "description": "更新後の要約（任意）",
                },
            },
            "required": ["task_id", "status"],
        },
    },
    {
        "name": "list_tasks",
        "description": (
            "タスクキューの一覧を取得する。"
            "ステータスでフィルタリング可能。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["pending", "in_progress", "done", "cancelled", "blocked", "failed"],
                    "description": "フィルタするステータス（省略時は全件）",
                },
            },
        },
    },
]

# ── Format converters ────────────────────────────────────────


def to_anthropic_format(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert canonical schemas to Anthropic API format (``input_schema``)."""
    return [
        {
            "name": t["name"],
            "description": t["description"],
            "input_schema": t["parameters"],
        }
        for t in tools
    ]


def to_litellm_format(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert canonical schemas to LiteLLM/OpenAI function calling format."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            },
        }
        for t in tools
    ]


def to_text_format(
    schemas: list[dict[str, Any]],
    *,
    locale: str | None = None,
) -> str:
    """Convert canonical tool schemas to text specification for Mode B.

    Generates a markdown-formatted tool guide that instructs the LLM to
    output tool calls as JSON code blocks.  Used by ``AssistedExecutor``
    to inject tool specifications into the system prompt.

    Includes imperative instructions, few-shot examples, and
    anti-hallucination rules to maximise tool-call compliance from
    weaker models.
    """
    from core.tooling.prompt_db import _get_locale

    loc = locale or _get_locale()

    if loc == "ja":
        header = "## 利用可能なツール"
        instruction = (
            "外部情報の取得やコマンド実行が必要な場合は、"
            "**必ず**以下の形式で ```json コードブロックを出力してツールを呼び出してください:"
        )
        example = '{"tool": "ツール名", "arguments": {"引数名": "値"}}'
        rules = [
            "ツールの実行結果は次のメッセージで提供されます。結果を待ってから回答してください。",
            "ツールを使う必要がなければ、普通にテキストで返答してください。",
            "1回のメッセージでツール呼び出しは1つだけにしてください。",
            "**重要**: コマンド出力・ファイル内容・プロセス情報などを推測や想像で生成してはいけません。必ずツールで取得してください。",
            "「調べます」「確認します」とだけ言って終わらないでください。調べるならツールを呼び出してください。",
        ]
        fewshot_header = "### 使用例"
        fewshot_items = [
            (
                "ユーザー: docker ps して",
                '```json\n{"tool": "execute_command", "arguments": {"command": "docker ps"}}\n```',
            ),
            (
                "ユーザー: 今のメモリ使用量を教えて",
                '```json\n{"tool": "execute_command", "arguments": {"command": "free -h"}}\n```',
            ),
        ]
        args_label = "引数"
        required_label = "(必須)"
        tools_header = "### ツール一覧"
    else:
        header = "## Available Tools"
        instruction = (
            "When you need external information or command execution, "
            "you **MUST** output a ```json code block to invoke a tool:"
        )
        example = '{"tool": "tool_name", "arguments": {"arg_name": "value"}}'
        rules = [
            "Tool results will be provided in the next message. Wait for results before answering.",
            "If you don't need to use a tool, respond with plain text.",
            "Only one tool call per message.",
            "**Important**: NEVER fabricate command output, file contents, or system information. Always use a tool to retrieve real data.",
            "Do NOT just say \"I'll check\" without actually calling a tool.",
        ]
        fewshot_header = "### Examples"
        fewshot_items = [
            (
                "User: run docker ps",
                '```json\n{"tool": "execute_command", "arguments": {"command": "docker ps"}}\n```',
            ),
            (
                "User: show current memory usage",
                '```json\n{"tool": "execute_command", "arguments": {"command": "free -h"}}\n```',
            ),
        ]
        args_label = "Args"
        required_label = "(required)"
        tools_header = "### Tool List"

    lines = [
        header,
        "",
        instruction,
        "",
        "```json",
        example,
        "```",
        "",
    ]
    for rule in rules:
        lines.append(f"- {rule}")
    lines.append("")

    # Few-shot examples
    lines.append(fewshot_header)
    lines.append("")
    for prompt_ex, call_ex in fewshot_items:
        lines.append(prompt_ex)
        lines.append("")
        lines.append(call_ex)
        lines.append("")

    # Tool list
    lines.append(tools_header)
    lines.append("")
    for schema in schemas:
        name = schema["name"]
        desc = schema.get("description", "")
        params = schema.get("parameters", {}).get("properties", {})
        required = set(schema.get("parameters", {}).get("required", []))
        args_parts = []
        for k, v in params.items():
            type_str = v.get("type", "?")
            req_str = f" {required_label}" if k in required else ""
            args_parts.append(f"{k}: {type_str}{req_str}")
        args_desc = ", ".join(args_parts)
        lines.append(f"- **{name}**: {desc}")
        if args_desc:
            lines.append(f"  - {args_label}: {args_desc}")
    return "\n".join(lines)


# ── Builder helpers ──────────────────────────────────────────


def build_tool_list(
    *,
    include_file_tools: bool = False,
    include_search_tools: bool = False,
    include_discovery_tools: bool = False,
    include_use_tool: bool = False,
    include_notification_tools: bool = False,
    include_admin_tools: bool = False,
    include_supervisor_tools: bool = False,
    include_tool_management: bool = False,
    include_task_tools: bool = False,
    include_plan_tasks: bool = False,
    include_background_task_tools: bool = False,
    include_vault_tools: bool = False,
    include_skill_tools: bool = False,
    skill_metas: list[Any] | None = None,
    common_skill_metas: list[Any] | None = None,
    procedure_metas: list[Any] | None = None,
    external_schemas: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Assemble a tool list from canonical definitions.

    Args:
        include_file_tools: Include file/command operation tools (for Mode A).
        include_search_tools: Include search_code/list_directory tools.
        include_discovery_tools: Include discover_tools tool (deprecated, now empty).
        include_use_tool: Include use_tool unified external tool dispatcher.
        include_notification_tools: Include call_human tool (for top-level Animas).
        include_admin_tools: Include admin tools (create_anima etc.).
        include_supervisor_tools: Include supervisor tools (disable/enable subordinate).
        include_tool_management: Include refresh_tools/share_tool tools.
        include_task_tools: Include task queue tools (add_task, update_task, list_tasks).
        include_plan_tasks: Include plan_tasks DAG batch submission tool.
        include_background_task_tools: Include background task check/list tools.
        include_vault_tools: Include credential vault tools (get/store/list).
        include_skill_tools: Include skill on-demand loading tool.
        skill_metas: Personal skill metadata for dynamic description generation.
        common_skill_metas: Common skill metadata for dynamic description generation.
        procedure_metas: Procedure metadata for dynamic description generation.
        external_schemas: Additional tool schemas in canonical format.

    Returns:
        Combined list in canonical format.
    """
    tools: list[dict[str, Any]] = list(MEMORY_TOOLS)
    # Channel tools are always included (shared messaging)
    tools.extend(CHANNEL_TOOLS)
    # Procedure outcome reporting is always included
    tools.extend(PROCEDURE_TOOLS)
    # Knowledge outcome reporting is always included
    tools.extend(KNOWLEDGE_TOOLS)
    # check_permissions is always available (all Animas can check their own permissions)
    tools.extend(CHECK_PERMISSIONS_TOOLS)
    if include_file_tools:
        tools.extend(FILE_TOOLS)
    if include_search_tools:
        tools.extend(SEARCH_TOOLS)
    if include_discovery_tools:
        tools.extend(DISCOVERY_TOOLS)
    if include_use_tool:
        tools.extend(USE_TOOL)
    if include_notification_tools:
        tools.extend(NOTIFICATION_TOOLS)
    if include_admin_tools:
        tools.extend(ADMIN_TOOLS)
    if include_supervisor_tools:
        tools.extend(SUPERVISOR_TOOLS)
    if include_tool_management:
        tools.extend(TOOL_MANAGEMENT_TOOLS)
    if include_task_tools:
        tools.extend(TASK_TOOLS)
    if include_plan_tasks:
        tools.extend(PLAN_TASKS_TOOLS)
    if include_background_task_tools:
        tools.extend(BACKGROUND_TASK_TOOLS)
    if include_vault_tools:
        tools.extend(VAULT_TOOLS)
    if external_schemas:
        tools.extend(external_schemas)
    tools = apply_db_descriptions(tools)

    # Skill tool description is dynamically generated — append AFTER
    # apply_db_descriptions to prevent DB overwrite of <available_skills>.
    if include_skill_tools:
        from core.tooling.skill_tool import build_skill_tool_description

        desc = build_skill_tool_description(
            skill_metas or [],
            common_skill_metas or [],
            procedure_metas or [],
        )
        skill_tool_schema = {**SKILL_TOOLS[0], "description": desc}
        tools.append(skill_tool_schema)
        # create_skill has static description; append remaining SKILL_TOOLS
        for st in SKILL_TOOLS[1:]:
            tools.append(st)
    return tools


# ── Schema loading ───────────────────────────────────────────


def _normalise_schema(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalise a single tool schema to canonical format."""
    return {
        "name": raw["name"],
        "description": raw.get("description", ""),
        "parameters": raw.get("input_schema", raw.get("parameters", {})),
    }


def load_external_schemas(tool_registry: list[str]) -> list[dict[str, Any]]:
    """Load schemas from external tool modules, normalised to canonical format."""
    if not tool_registry:
        return []

    import importlib

    from core.tools import TOOL_MODULES

    schemas: list[dict[str, Any]] = []
    for tool_name in tool_registry:
        if tool_name not in TOOL_MODULES:
            continue
        try:
            mod = importlib.import_module(TOOL_MODULES[tool_name])
            if not hasattr(mod, "get_tool_schemas"):
                continue
            for s in mod.get_tool_schemas():
                schemas.append(_normalise_schema(s))
        except Exception:
            logger.debug("Failed to load schemas for %s", tool_name, exc_info=True)
    return schemas


def load_personal_tool_schemas(
    personal_tools: dict[str, str],
) -> list[dict[str, Any]]:
    """Load schemas from personal tool modules, normalised to canonical format."""
    import importlib.util

    schemas: list[dict[str, Any]] = []
    for tool_name, file_path in personal_tools.items():
        try:
            spec = importlib.util.spec_from_file_location(
                f"animaworks_personal_tool_{tool_name}", file_path,
            )
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            if not hasattr(mod, "get_tool_schemas"):
                continue
            for s in mod.get_tool_schemas():
                schemas.append(_normalise_schema(s))
        except Exception:
            logger.debug(
                "Failed to load personal tool schemas: %s",
                tool_name, exc_info=True,
            )
    return schemas


def load_external_schemas_by_category(
    categories: set[str],
) -> list[dict[str, Any]]:
    """Load external tool schemas filtered by permitted categories.

    *categories* is a set of tool module names (e.g. ``{"chatwork", "slack"}``).
    Only schemas belonging to those modules are returned.
    """
    from core.tools import TOOL_MODULES

    filtered_registry = [name for name in TOOL_MODULES if name in categories]
    return load_external_schemas(filtered_registry)


def load_all_tool_schemas(
    tool_registry: list[str] | None = None,
    personal_tools: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Load and normalise tool schemas from all enabled modules."""
    schemas = load_external_schemas(tool_registry or [])
    if personal_tools:
        schemas.extend(load_personal_tool_schemas(personal_tools))
    return schemas
