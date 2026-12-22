# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import os

from core.i18n import t
from core.platform.env import get_env


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="animaworks", description="AnimaWorks - Digital Anima Framework")
    parser.add_argument("--gateway-url", default=None, help="Gateway URL")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Override runtime data directory (default: ~/.animaworks or ANIMAWORKS_DATA_DIR)",
    )
    sub = parser.add_subparsers(dest="command")

    # ── Demo ───────────────────────────────────────────────
    from cli.demo import setup_demo_command

    setup_demo_command(sub)

    # ── Init ──────────────────────────────────────────────
    p_init = sub.add_parser("init", help="Initialize runtime directory from templates")
    init_mode = p_init.add_mutually_exclusive_group()
    init_mode.add_argument(
        "--force",
        action="store_true",
        help="Merge missing template files into existing runtime",
    )
    init_mode.add_argument(
        "--template",
        metavar="NAME",
        help="Non-interactive: create anima from named template",
    )
    init_mode.add_argument(
        "--from-md",
        metavar="PATH",
        help="Non-interactive: create anima from MD file",
    )
    init_mode.add_argument(
        "--blank",
        metavar="NAME",
        help="Non-interactive: create blank anima with given name",
    )
    init_mode.add_argument(
        "--skip-anima",
        action="store_true",
        help="Initialize infrastructure only, skip anima creation",
    )
    p_init.add_argument(
        "--name",
        default=None,
        help="Override anima name (used with --from-md)",
    )
    p_init.set_defaults(func=_lazy_init)

    # ── Start ─────────────────────────────────────────────
    p_start = sub.add_parser("start", help="Start the AnimaWorks server")
    p_start.add_argument("--host", default="0.0.0.0")
    p_start.add_argument("--port", type=int, default=18500)
    p_start.add_argument(
        "--foreground",
        "-f",
        action="store_true",
        help="Run in foreground with log output (default: daemonize)",
    )
    p_start.set_defaults(func=_lazy_start)

    # ── Serve (alias) ─────────────────────────────────────
    p_serve = sub.add_parser("serve", help="Start the server (alias for start)")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=18500)
    p_serve.add_argument(
        "--foreground",
        "-f",
        action="store_true",
        help="Run in foreground with log output (default: daemonize)",
    )
    p_serve.set_defaults(func=_lazy_serve)

    # ── Stop ──────────────────────────────────────────────
    p_stop = sub.add_parser("stop", help="Stop the running server")
    p_stop.add_argument(
        "--force",
        action="store_true",
        help="Immediately send SIGKILL without draining active work",
    )
    p_stop.set_defaults(func=_lazy_stop)

    # ── Reset ─────────────────────────────────────────────
    p_reset = sub.add_parser(
        "reset",
        help="Stop server, delete runtime directory, and re-initialize",
    )
    p_reset.add_argument(
        "--restart",
        action="store_true",
        help="Start the server after reset",
    )
    p_reset.set_defaults(func=_lazy_reset)

    # ── Restart ───────────────────────────────────────────
    p_restart = sub.add_parser("restart", help="Restart the server (stop then start)")
    p_restart.add_argument("--host", default="0.0.0.0")
    p_restart.add_argument("--port", type=int, default=18500)
    p_restart.add_argument(
        "--foreground",
        "-f",
        action="store_true",
        help="Run in foreground with log output (default: daemonize)",
    )
    p_restart.add_argument(
        "--force",
        action="store_true",
        help="Immediately send SIGKILL without draining active work",
    )
    p_restart.set_defaults(func=_lazy_restart)

    # ── Chat ──────────────────────────────────────────────
    p_chat = sub.add_parser("chat", help="Chat with an anima")
    p_chat.add_argument("anima", nargs="?", default=None, help="Anima name")
    p_chat.add_argument(
        "message",
        nargs="?",
        default=None,
        help="Message to send (omit to open the interactive TUI)",
    )
    p_chat.add_argument("--local", action="store_true", help="(deprecated) Direct mode (no gateway)")
    p_chat.add_argument(
        "--from",
        "--as",
        dest="from_person",
        default="human",
        help="Sender name (default: human)",
    )
    p_chat.add_argument(
        "--thread",
        dest="thread_id",
        default="default",
        help="Thread ID (default: default)",
    )
    p_chat.add_argument(
        "--no-tui",
        action="store_true",
        help="Do not open the TUI when no message is given; read stdin instead",
    )
    p_chat.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        default=None,
        metavar="SESSION_ID",
        help="Resume a previous TUI session (optional SESSION_ID; default latest)",
    )
    p_chat.add_argument(
        "--sessions",
        action="store_true",
        help="List saved TUI sessions and exit",
    )
    p_chat.add_argument("--user", default=None, help="Username for authenticated gateways")
    p_chat.add_argument(
        "--password", default=None, help="Password for authenticated gateways (visible in process list)"
    )
    p_chat.add_argument(
        "--no-reattach",
        action="store_true",
        help="Do not re-attach to an in-flight stream on startup",
    )
    p_chat.set_defaults(func=_lazy_chat)

    # ── Heartbeat ─────────────────────────────────────────
    p_hb = sub.add_parser("heartbeat", help="Trigger heartbeat")
    p_hb.add_argument("anima", help="Anima name")
    p_hb.add_argument("--local", action="store_true", help="(deprecated) Direct mode (no gateway)")
    p_hb.set_defaults(func=_lazy_heartbeat)

    # ── Send ──────────────────────────────────────────────
    p_send = sub.add_parser("send", help="Send message to an anima (sender may be an anima or a human user)")
    p_send.add_argument("from_person", help="Sender name (non-anima names are sent as human)")
    p_send.add_argument("to_person", help="Recipient name")
    p_send.add_argument("message", help="Message content")
    p_send.add_argument("--thread-id", default=None, help="Thread ID")
    p_send.add_argument("--reply-to", default=None, help="Reply to message ID")
    p_send.add_argument(
        "--intent",
        default="",
        help="Message intent: delegation, report, question, or empty",
    )
    p_send.set_defaults(func=_lazy_send)

    # ── Board ─────────────────────────────────────────────
    p_board = sub.add_parser("board", help="Board shared channel operations")
    board_sub = p_board.add_subparsers(dest="board_command")

    # board read
    p_board_read = board_sub.add_parser("read", help="Read channel messages")
    p_board_read.add_argument("channel", help="Channel name (e.g. general, ops)")
    p_board_read.add_argument("--limit", type=int, default=20, help="Max messages")
    p_board_read.add_argument(
        "--human-only",
        action="store_true",
        help="Show human messages only",
    )
    p_board_read.add_argument(
        "--latest",
        action="store_true",
        help="Show only the latest messages and keep the read position unchanged",
    )
    p_board_read.set_defaults(func=_lazy_board_read)

    # board post
    p_board_post = board_sub.add_parser(
        "post",
        help=t("cli.board_post_parser_help"),
        description=t("cli.board_post_parser_description"),
    )
    p_board_post.add_argument(
        "post_args",
        nargs="+",
        metavar="ARG",
        help=t("cli.board_post_parser_args_help"),
    )
    p_board_post.add_argument("--as", dest="as_name", default=None, metavar="NAME", help=t("cli.board_post_as_help"))
    p_board_post.set_defaults(func=_lazy_board_post)

    # board dm-history
    p_board_dm = board_sub.add_parser("dm-history", help="Read DM history with peer")
    p_board_dm.add_argument("from_anima", help="Self anima name")
    p_board_dm.add_argument("peer", help="Peer anima name")
    p_board_dm.add_argument("--limit", type=int, default=20, help="Max messages")
    p_board_dm.add_argument(
        "--direction",
        choices=("sent", "received", "both"),
        default="both",
        help="Filter by message direction (default: both)",
    )
    p_board_dm.add_argument("--hours", type=int, default=None, help="Only include messages from the last N hours")
    p_board_dm.add_argument("--keyword", default=None, help="Only include messages containing this keyword")
    p_board_dm.set_defaults(func=_lazy_board_dm_history)

    # ── Timeline ──────────────────────────────────────────
    p_timeline = sub.add_parser("timeline", help=t("cli.timeline_add_parser_help"))
    timeline_sub = p_timeline.add_subparsers(dest="timeline_command")

    p_timeline_add = timeline_sub.add_parser(
        "add",
        help=t("cli.timeline_add_parser_help"),
        description=t("cli.timeline_add_parser_help"),
    )
    p_timeline_add.add_argument(
        "--kind",
        choices=("done", "decided"),
        required=True,
        help=t("cli.timeline_add_kind_help"),
    )
    p_timeline_add.add_argument("--text", required=True, help=t("cli.timeline_add_text_help"))
    p_timeline_add.add_argument("--about", default=None, help=t("cli.timeline_add_about_help"))
    p_timeline_add.add_argument("--ref", default=None, help=t("cli.timeline_add_ref_help"))
    p_timeline_add.add_argument(
        "--from",
        dest="from_name",
        default=None,
        metavar="NAME",
        help=t("cli.timeline_add_from_help"),
    )
    p_timeline_add.set_defaults(func=_lazy_timeline_add)

    p_timeline_read = timeline_sub.add_parser(
        "read",
        help=t("cli.timeline_read_parser_help"),
        description=t("cli.timeline_read_parser_help"),
    )
    p_timeline_read.add_argument("--limit", type=int, default=20, help=t("cli.timeline_read_limit_help"))
    p_timeline_read.set_defaults(func=_lazy_timeline_read)

    # ── Hub ───────────────────────────────────────────────
    p_hub = sub.add_parser("hub", help=t("cli.hub_parser_help"))
    hub_sub = p_hub.add_subparsers(dest="hub_command")

    p_hub_setup_prompt = hub_sub.add_parser(
        "setup-prompt",
        help=t("cli.hub_setup_prompt_help"),
        description=t("cli.hub_setup_prompt_help"),
    )
    p_hub_setup_prompt.add_argument("member_id", metavar="ID", help=t("cli.hub_member_add_id_help"))
    p_hub_setup_prompt.add_argument("--url", default=None, help=t("cli.hub_setup_prompt_url_help"))
    p_hub_setup_prompt.set_defaults(func=_lazy_hub_setup_prompt)

    p_hub_member = hub_sub.add_parser("member", help=t("cli.hub_member_parser_help"))
    hub_member_sub = p_hub_member.add_subparsers(dest="hub_member_command")

    p_hub_member_add = hub_member_sub.add_parser(
        "add",
        help=t("cli.hub_member_add_help"),
        description=t("cli.hub_member_add_help"),
    )
    p_hub_member_add.add_argument("member_id", metavar="ID", help=t("cli.hub_member_add_id_help"))
    p_hub_member_add.add_argument("--company", required=True, help=t("cli.hub_member_add_company_help"))
    p_hub_member_add.add_argument(
        "--route",
        required=True,
        choices=("webhook", "poll"),
        help=t("cli.hub_member_add_route_help"),
    )
    p_hub_member_add.add_argument("--url-ref", default=None, help=t("cli.hub_member_add_url_ref_help"))
    p_hub_member_add.add_argument("--key-ref", default=None, help=t("cli.hub_member_add_key_ref_help"))
    p_hub_member_add.add_argument(
        "--expect-every",
        default=None,
        help=t("cli.hub_member_add_expect_every_help"),
    )
    p_hub_member_add.add_argument(
        "--display-name",
        default=None,
        help=t("cli.hub_member_add_display_name_help"),
    )
    p_hub_member_add.add_argument("--kind", default="vendor_bot", help=t("cli.hub_member_add_kind_help"))
    p_hub_member_add.set_defaults(func=_lazy_hub_member_add)

    p_hub_member_list = hub_member_sub.add_parser(
        "list",
        help=t("cli.hub_member_list_help"),
        description=t("cli.hub_member_list_help"),
    )
    p_hub_member_list.set_defaults(func=_lazy_hub_member_list)

    p_hub_member_set_token = hub_member_sub.add_parser(
        "set-token",
        help=t("cli.hub_member_set_token_help"),
        description=t("cli.hub_member_set_token_help"),
    )
    p_hub_member_set_token.add_argument("member_id", metavar="ID", help=t("cli.hub_member_add_id_help"))
    p_hub_member_set_token.add_argument(
        "--from-env",
        required=True,
        metavar="VAR",
        help=t("cli.hub_member_set_token_from_env_help"),
    )
    p_hub_member_set_token.set_defaults(func=_lazy_hub_member_set_token)

    p_hub_member_disable = hub_member_sub.add_parser(
        "disable",
        help=t("cli.hub_member_disable_help"),
        description=t("cli.hub_member_disable_help"),
    )
    p_hub_member_disable.add_argument("member_id", metavar="ID", help=t("cli.hub_member_add_id_help"))
    p_hub_member_disable.set_defaults(func=_lazy_hub_member_disable)

    p_hub_member_enable = hub_member_sub.add_parser(
        "enable",
        help=t("cli.hub_member_enable_help"),
        description=t("cli.hub_member_enable_help"),
    )
    p_hub_member_enable.add_argument("member_id", metavar="ID", help=t("cli.hub_member_add_id_help"))
    p_hub_member_enable.set_defaults(func=_lazy_hub_member_enable)

    p_hub_member_set_avatar = hub_member_sub.add_parser(
        "set-avatar",
        help=t("cli.hub_member_set_avatar_help"),
        description=t("cli.hub_member_set_avatar_help"),
    )
    p_hub_member_set_avatar.add_argument("member_id", metavar="ID", help=t("cli.hub_member_add_id_help"))
    p_hub_member_set_avatar.add_argument("file", nargs="?", default=None, help=t("cli.hub_member_set_avatar_file_help"))
    p_hub_member_set_avatar.add_argument(
        "--clear",
        action="store_true",
        help=t("cli.hub_member_set_avatar_clear_help"),
    )
    p_hub_member_set_avatar.set_defaults(func=_lazy_hub_member_set_avatar)

    # ── Status ────────────────────────────────────────────
    p_status = sub.add_parser("status", help="Show system status from gateway")
    p_status.set_defaults(func=_lazy_status)

    # ── Enclave operations ────────────────────────────────
    from cli.commands.enclave_cmd import register_enclave_command

    register_enclave_command(sub)

    # ── MCP stdio server ──────────────────────────────────
    from cli.commands.mcp_cmd import setup_mcp_command

    setup_mcp_command(sub)

    # ── Skills ────────────────────────────────────────────
    from cli.commands.skills import register_skills_command

    register_skills_command(sub)

    # ── External Agent Import ─────────────────────────────
    from cli.commands.import_cmd import register_import_command

    register_import_command(sub)

    # ── Company Management ────────────────────────────────
    from cli.commands.company_cmd import register_company_command

    register_company_command(sub)

    # ── Config ────────────────────────────────────────────
    from cli.commands.config_cmd import (
        cmd_config_dispatch,
        cmd_config_get,
        cmd_config_list,
        cmd_config_set,
    )

    p_config = sub.add_parser("config", help="Manage configuration")
    p_config.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Interactive setup wizard",
    )
    p_config.set_defaults(func=cmd_config_dispatch, config_parser=p_config)
    config_sub = p_config.add_subparsers(dest="config_command")

    p_cfg_get = config_sub.add_parser("get", help="Get a config value")
    p_cfg_get.add_argument("key", help="Dot-notation key (e.g. system.timezone)")
    p_cfg_get.add_argument(
        "--show-secrets",
        action="store_true",
        help="Show API key values",
    )
    p_cfg_get.set_defaults(func=cmd_config_get)

    p_cfg_set = config_sub.add_parser("set", help="Set a config value")
    p_cfg_set.add_argument("key", help="Dot-notation key")
    p_cfg_set.add_argument("value", help="Value to set")
    p_cfg_set.set_defaults(func=cmd_config_set)

    p_cfg_list = config_sub.add_parser("list", help="List all config values")
    p_cfg_list.add_argument("--section", default=None, help="Filter by section")
    p_cfg_list.add_argument(
        "--show-secrets",
        action="store_true",
        help="Show API key values",
    )
    p_cfg_list.set_defaults(func=cmd_config_list)

    # ── Anima Management ─────────────────────────────────────
    p_anima = sub.add_parser("anima", help="Manage anima processes")
    anima_sub = p_anima.add_subparsers(dest="anima_command")

    # anima restart
    p_anima_restart = anima_sub.add_parser("restart", help="Restart an anima process")
    p_anima_restart.add_argument("anima", help="Anima name")
    p_anima_restart.set_defaults(func=_lazy_anima_restart)

    # anima status
    p_anima_status = anima_sub.add_parser("status", help="Show anima process status")
    p_anima_status.add_argument("anima", nargs="?", default=None, help="Anima name (omit for all animas)")
    p_anima_status.set_defaults(func=_lazy_anima_status)

    # anima create
    p_anima_create = anima_sub.add_parser("create", help="Create a new anima")
    p_anima_create.add_argument(
        "--name",
        default=None,
        help="Anima name (required for blank, optional for template/md)",
    )
    p_anima_create.add_argument(
        "--template",
        default=None,
        help="Create from a named template",
    )
    p_anima_create.add_argument(
        "--from-md",
        default=None,
        metavar="PATH",
        help="Create from an MD file",
    )
    p_anima_create.add_argument(
        "--supervisor",
        default=None,
        help="Supervisor anima name (overrides character sheet)",
    )
    p_anima_create.add_argument(
        "--role",
        default=None,
        choices=["engineer", "researcher", "manager", "writer", "ops", "general"],
        help="Role template to apply (default: general)",
    )
    p_anima_create.set_defaults(func=_lazy_anima_create)

    # anima export
    p_anima_export = anima_sub.add_parser("export", help=t("cli.export_help"))
    p_anima_export.add_argument("anima", help="Anima name to export")
    p_anima_export.add_argument(
        "--format",
        required=True,
        choices=["openclaw", "hermes"],
        help="Target workspace format",
    )
    p_anima_export.add_argument("--out", required=True, metavar="DIR", help="Output directory")
    p_anima_export.set_defaults(func=_lazy_anima_export)

    # anima delete
    p_anima_delete = anima_sub.add_parser("delete", help="Delete an anima (with optional archive)")
    p_anima_delete.add_argument("anima", help="Anima name to delete")
    p_anima_delete.add_argument(
        "--no-archive",
        action="store_true",
        help="Skip creating a ZIP archive before deletion",
    )
    p_anima_delete.add_argument(
        "--force",
        action="store_true",
        help="Skip confirmation prompt",
    )
    p_anima_delete.set_defaults(func=_lazy_anima_delete)

    # anima disable
    p_anima_disable = anima_sub.add_parser("disable", help=t("cli.disable_help"))
    p_anima_disable.add_argument("anima", help="Anima name to disable")
    p_anima_disable.set_defaults(func=_lazy_anima_disable)

    # anima enable
    p_anima_enable = anima_sub.add_parser("enable", help=t("cli.enable_help"))
    p_anima_enable.add_argument("anima", help="Anima name to enable")
    p_anima_enable.set_defaults(func=_lazy_anima_enable)

    # anima list
    p_anima_list = anima_sub.add_parser("list", help="List all animas with status")
    p_anima_list.add_argument("--local", action="store_true", help="Scan filesystem directly")
    p_anima_list.set_defaults(func=_lazy_anima_list)

    # anima info
    p_anima_info = anima_sub.add_parser(
        "info",
        help="Show detailed configuration for an anima",
    )
    p_anima_info.add_argument("anima", help="Anima name")
    p_anima_info.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Output as JSON",
    )
    p_anima_info.set_defaults(func=_lazy_anima_info)

    # anima permissions
    p_anima_permissions = anima_sub.add_parser(
        "permissions",
        help=t("cli.permissions_help"),
    )
    p_anima_permissions.add_argument("anima", help="Anima name")
    p_anima_permissions.set_defaults(func=_lazy_anima_permissions)

    # anima set-model
    p_anima_set_model = anima_sub.add_parser("set-model", help="Change an anima's model")
    p_anima_set_model.add_argument(
        "anima",
        nargs="?",
        default=None,
        help="Anima name (not required with --all)",
    )
    p_anima_set_model.add_argument(
        "model",
        nargs="?",
        default=None,
        help="Model name (e.g. azure/gpt-4.1-mini)",
    )
    p_anima_set_model.add_argument(
        "--credential",
        default=None,
        help="Credential name",
    )
    p_anima_set_model.add_argument(
        "--all",
        action="store_true",
        help="Apply to all enabled animas",
    )
    p_anima_set_model.set_defaults(func=_lazy_anima_set_model)

    # anima set-background-model
    p_bg = anima_sub.add_parser("set-background-model", help="Set heartbeat/cron model")
    p_bg.add_argument("anima", nargs="?", default=None, help="Anima name")
    p_bg.add_argument("model", nargs="?", default=None, help="Background model name")
    p_bg.add_argument("--credential", default=None, help="Credential name")
    p_bg.add_argument("--all", action="store_true", help="Apply to all enabled animas")
    p_bg.add_argument("--clear", action="store_true", help="Remove background model override")
    p_bg.set_defaults(func=_lazy_anima_set_background_model)

    # anima set-effort
    p_effort = anima_sub.add_parser("set-effort", help="Set thinking effort for one model of an anima")
    p_effort.add_argument("anima", help="Anima name")
    p_effort.add_argument("model", help="Model name or pattern (e.g. codex/gpt-6.3-astra, openai/deepseek-*)")
    p_effort.add_argument("effort", nargs="?", default=None, help="Effort level the model accepts")
    p_effort.add_argument("--clear", action="store_true", help="Remove the setting for this model")
    p_effort.set_defaults(func=_lazy_anima_set_effort)

    # anima reload
    p_anima_reload = anima_sub.add_parser("reload", help="Hot-reload anima config from status.json")
    p_anima_reload.add_argument(
        "anima",
        nargs="?",
        default=None,
        help="Anima name (not required with --all)",
    )
    p_anima_reload.add_argument(
        "--all",
        action="store_true",
        help="Reload config for all running animas",
    )
    p_anima_reload.set_defaults(func=_lazy_anima_reload)

    # anima set-role
    p_anima_set_role = anima_sub.add_parser("set-role", help="Change an anima's role")
    p_anima_set_role.add_argument("anima", help="Anima name")
    p_anima_set_role.add_argument(
        "role",
        choices=["engineer", "researcher", "manager", "writer", "ops", "general"],
        help="New role to assign",
    )
    p_anima_set_role.add_argument(
        "--status-only",
        action="store_true",
        help="Update status.json role field only; skip template file re-application",
    )
    p_anima_set_role.add_argument(
        "--no-restart",
        action="store_true",
        help="Skip automatic restart after role change",
    )
    p_anima_set_role.set_defaults(func=_lazy_anima_set_role)

    # anima rename
    p_anima_rename = anima_sub.add_parser("rename", help="Rename an anima")
    p_anima_rename.add_argument("old_name", help="Current anima name")
    p_anima_rename.add_argument("new_name", help="New anima name")
    p_anima_rename.add_argument(
        "--force",
        action="store_true",
        help="Skip confirmation prompt",
    )
    p_anima_rename.set_defaults(func=_lazy_anima_rename)

    # anima audit
    p_anima_audit = anima_sub.add_parser(
        "audit",
        help="Audit a subordinate anima's recent activity",
    )
    p_anima_audit.add_argument("anima", nargs="?", default=None, help="Target anima name (omit with --all for all)")
    p_anima_audit.add_argument("--all", action="store_true", dest="audit_all", help="Audit all animas")
    p_anima_audit.add_argument(
        "--days",
        type=int,
        default=1,
        help="Number of days to audit (default: 1, max: 30)",
    )
    p_anima_audit.add_argument(
        "--since",
        type=str,
        default=None,
        help="Start time in HH:MM format (today, JST). Overrides --days when specified",
    )
    p_anima_audit.add_argument(
        "--date",
        type=str,
        default=None,
        help="Specific date (YYYY-MM-DD, 'today', or 'yesterday'). Shows only that day's activity",
    )
    p_anima_audit.set_defaults(func=_lazy_anima_audit)

    # ── Logs ──────────────────────────────────────────────────
    p_logs = sub.add_parser("logs", help="View anima logs")
    p_logs.add_argument("anima", nargs="?", default=None, help="Anima name (required unless --all)")
    p_logs.add_argument("--all", action="store_true", help="Show all logs (server + all animas)")
    p_logs.add_argument("--lines", type=int, default=50, help="Number of lines to show (default: 50)")
    p_logs.add_argument("--date", default=None, help="Specific date (YYYYMMDD format)")
    p_logs.set_defaults(func=_lazy_logs)

    # ── Cost ──────────────────────────────────────────────────
    p_cost = sub.add_parser("cost", help=t("cli.cost_help", fallback="Show token usage and estimated cost"))
    p_cost.add_argument(
        "anima",
        nargs="?",
        default=None,
        help="Anima name (omit for all animas)",
    )
    p_cost.add_argument(
        "--days",
        type=int,
        default=30,
        help="Number of days to aggregate (default: 30)",
    )
    p_cost.add_argument(
        "--today",
        action="store_true",
        help="Show today only",
    )
    p_cost.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Output as JSON",
    )
    p_cost.set_defaults(func=_lazy_cost)

    # ── Migrate ────────────────────────────────────────────────
    from cli.commands.migrate_cmd import register_migrate_command

    register_migrate_command(sub)

    # ── Tmp ───────────────────────────────────────────────────
    from cli.commands.tmp_cmd import register_tmp_command

    register_tmp_command(sub)

    # ── Optimize Assets ──────────────────────────────────────
    from cli.commands import optimize_assets

    optimize_assets.register(sub)

    # ── Remake Assets ─────────────────────────────────────────
    from cli.commands import remake_cmd

    remake_cmd.register(sub)

    # ── Task Queue ───────────────────────────────────────────
    from cli.commands.task_cmd import register_task_command

    register_task_command(sub)

    from cli.commands.task_store_cmd import register_task_store_command

    register_task_store_command(sub)

    # ── Internal (animaworks-tool internal) ───────────────────
    from cli.commands.internal_cmd import register_internal_command

    register_internal_command(sub)

    # ── Supervisor ───────────────────────────────────────────
    from cli.commands.supervisor_cmd import register_supervisor_command

    register_supervisor_command(sub)

    # ── Vault ─────────────────────────────────────────────────
    from cli.commands.vault_cmd import register_vault_command

    register_vault_command(sub)

    # ── Models ────────────────────────────────────────────────
    from cli.commands.models_cmd import register_models_command

    register_models_command(sub)

    # ── Profile ───────────────────────────────────────────────
    from cli.commands.profile import register_profile_command

    register_profile_command(sub)

    return parser


def cli_main() -> None:
    from core.runtime.process_role import set_process_role

    set_process_role("cli")

    from dotenv import load_dotenv

    load_dotenv()

    from core.config import load_config
    from core.infra.logging_config import setup_logging
    from core.paths import get_data_dir
    from core.time_utils import configure_timezone

    # Fail-open: a corrupt config must not crash before logging is even set up
    # (mirrors runner.py). Fall back to the secure default (redaction on).
    config_path = get_data_dir() / "config.json"
    try:
        _cfg = load_config(config_path) if config_path.exists() else None
    except Exception:
        _cfg = None

    setup_logging(
        level=get_env("ANIMAWORKS_LOG_LEVEL", "INFO"),
        log_dir=get_data_dir() / "logs",
        redaction_enabled=_cfg.logging.redaction_enabled if _cfg else True,
    )

    configure_timezone(_cfg.system.timezone if _cfg else "")

    parser = build_parser()

    # Fallback: if first arg looks like an external tool name, forward to cli_dispatch
    import sys as _sys

    _first_arg = _sys.argv[1] if len(_sys.argv) > 1 else None
    if _first_arg and not _first_arg.startswith("-"):
        from core.integrations import TOOL_MODULES

        # Real subcommands win over same-named tool modules (e.g. "enclave").
        _subcommands = next(
            (action.choices for action in parser._actions if isinstance(action, argparse._SubParsersAction)),
            {},
        )
        if _first_arg not in _subcommands and (_first_arg in TOOL_MODULES or _first_arg == "submit"):
            _sys.argv[0] = "animaworks-tool"
            from cli.tool_dispatch import cli_dispatch

            cli_dispatch()
            return

    args = parser.parse_args()

    # Apply --data-dir override before any command
    if args.data_dir:
        os.environ["ANIMAWORKS_DATA_DIR"] = args.data_dir

    if not hasattr(args, "func"):
        # Bare ``animaworks`` opens a chat with the default (head) anima.
        args = parser.parse_args([*_sys.argv[1:], "chat"])
        if args.data_dir:
            os.environ["ANIMAWORKS_DATA_DIR"] = args.data_dir

    args.func(args)


# ── Lazy import wrappers ──────────────────────────────────


def _lazy_init(args: argparse.Namespace) -> None:
    from cli.commands.init_cmd import cmd_init

    cmd_init(args)


def _lazy_start(args: argparse.Namespace) -> None:
    from cli.commands.server import cmd_start

    cmd_start(args)


def _lazy_serve(args: argparse.Namespace) -> None:
    from cli.commands.server import cmd_serve

    cmd_serve(args)


def _lazy_stop(args: argparse.Namespace) -> None:
    from cli.commands.server import cmd_stop

    cmd_stop(args)


def _lazy_restart(args: argparse.Namespace) -> None:
    from cli.commands.server import cmd_restart

    cmd_restart(args)


def _lazy_reset(args: argparse.Namespace) -> None:
    from cli.commands.init_cmd import cmd_reset

    cmd_reset(args)


def _lazy_chat(args: argparse.Namespace) -> None:
    from cli.commands.anima import cmd_chat

    cmd_chat(args)


def _lazy_heartbeat(args: argparse.Namespace) -> None:
    from cli.commands.anima import cmd_heartbeat

    cmd_heartbeat(args)


def _lazy_send(args: argparse.Namespace) -> None:
    from cli.commands.messaging import cmd_send

    cmd_send(args)


def _lazy_anima_restart(args: argparse.Namespace) -> None:
    from cli.commands.anima_mgmt import cmd_anima_restart

    cmd_anima_restart(args)


def _lazy_anima_status(args: argparse.Namespace) -> None:
    from cli.commands.anima_mgmt import cmd_anima_status

    cmd_anima_status(args)


def _lazy_logs(args: argparse.Namespace) -> None:
    from cli.commands.logs import cmd_logs

    cmd_logs(args)


def _lazy_cost(args: argparse.Namespace) -> None:
    from cli.commands.cost_cmd import cmd_cost

    cmd_cost(args)


def _lazy_status(args: argparse.Namespace) -> None:
    from cli.commands.messaging import cmd_status

    cmd_status(args)


def _lazy_anima_create(args: argparse.Namespace) -> None:
    from cli.commands.anima import cmd_create_anima

    cmd_create_anima(args)


def _lazy_anima_export(args: argparse.Namespace) -> None:
    from cli.commands.anima_export_cmd import cmd_anima_export

    cmd_anima_export(args)


def _lazy_anima_delete(args: argparse.Namespace) -> None:
    from cli.commands.anima_mgmt import cmd_anima_delete

    cmd_anima_delete(args)


def _lazy_anima_disable(args: argparse.Namespace) -> None:
    from cli.commands.anima_mgmt import cmd_anima_disable

    cmd_anima_disable(args)


def _lazy_anima_enable(args: argparse.Namespace) -> None:
    from cli.commands.anima_mgmt import cmd_anima_enable

    cmd_anima_enable(args)


def _lazy_anima_list(args: argparse.Namespace) -> None:
    from cli.commands.anima_mgmt import cmd_anima_list

    cmd_anima_list(args)


def _lazy_anima_info(args: argparse.Namespace) -> None:
    from cli.commands.anima_mgmt import cmd_anima_info

    cmd_anima_info(args)


def _lazy_anima_permissions(args: argparse.Namespace) -> None:
    from cli.commands.anima_mgmt import cmd_anima_permissions

    cmd_anima_permissions(args)


def _lazy_anima_set_role(args: argparse.Namespace) -> None:
    from cli.commands.anima_mgmt import cmd_anima_set_role

    cmd_anima_set_role(args)


def _lazy_anima_set_model(args: argparse.Namespace) -> None:
    from cli.commands.anima_mgmt import cmd_anima_set_model

    cmd_anima_set_model(args)


def _lazy_anima_set_effort(args: argparse.Namespace) -> None:
    from cli.commands.anima_mgmt import cmd_anima_set_effort

    cmd_anima_set_effort(args)


def _lazy_anima_set_background_model(args: argparse.Namespace) -> None:
    from cli.commands.anima_mgmt import cmd_anima_set_background_model

    cmd_anima_set_background_model(args)


def _lazy_anima_reload(args: argparse.Namespace) -> None:
    from cli.commands.anima_mgmt import cmd_anima_reload

    cmd_anima_reload(args)


def _lazy_anima_rename(args: argparse.Namespace) -> None:
    from cli.commands.anima_mgmt import cmd_anima_rename

    cmd_anima_rename(args)


def _lazy_anima_audit(args: argparse.Namespace) -> None:
    from cli.commands.anima_mgmt import cmd_anima_audit

    cmd_anima_audit(args)


def _lazy_board_read(args: argparse.Namespace) -> None:
    from cli.commands.board import cmd_board_read

    cmd_board_read(args)


def _lazy_board_post(args: argparse.Namespace) -> None:
    from cli.commands.board import cmd_board_post

    cmd_board_post(args)


def _lazy_board_dm_history(args: argparse.Namespace) -> None:
    from cli.commands.board import cmd_board_dm_history

    cmd_board_dm_history(args)


def _lazy_hub_member_add(args: argparse.Namespace) -> None:
    from cli.commands.hub import cmd_hub_member_add

    cmd_hub_member_add(args)


def _lazy_hub_member_list(args: argparse.Namespace) -> None:
    from cli.commands.hub import cmd_hub_member_list

    cmd_hub_member_list(args)


def _lazy_hub_member_set_token(args: argparse.Namespace) -> None:
    from cli.commands.hub import cmd_hub_member_set_token

    cmd_hub_member_set_token(args)


def _lazy_hub_member_disable(args: argparse.Namespace) -> None:
    from cli.commands.hub import cmd_hub_member_disable

    cmd_hub_member_disable(args)


def _lazy_hub_member_enable(args: argparse.Namespace) -> None:
    from cli.commands.hub import cmd_hub_member_enable

    cmd_hub_member_enable(args)


def _lazy_hub_member_set_avatar(args: argparse.Namespace) -> None:
    from cli.commands.hub import cmd_hub_member_set_avatar

    cmd_hub_member_set_avatar(args)


def _lazy_hub_setup_prompt(args: argparse.Namespace) -> None:
    from cli.commands.hub import cmd_hub_setup_prompt

    cmd_hub_setup_prompt(args)


def _lazy_timeline_add(args: argparse.Namespace) -> None:
    from cli.commands.timeline import cmd_timeline_add

    cmd_timeline_add(args)


def _lazy_timeline_read(args: argparse.Namespace) -> None:
    from cli.commands.timeline import cmd_timeline_read

    cmd_timeline_read(args)
