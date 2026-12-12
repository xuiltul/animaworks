<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/reference/modules.md -->
<!-- i18n: source-sha256=12266efc975baee220bcd3352a6bb2efe99df0b6cb2b0377566b3a720bd6e1ad generated=2026-12-08 engine=local model=deepseek-v4.1-flash-1017-abl translator=2 -->

# Module List

The Python files tracked in `git ls-files core cli server` are listed here. Private modules are marked.

## `cli`

—

| Module | Lines | docstring 1st line |
|---|---:|---|
| `cli` | 9 | — |
| `cli.__main__（非公開）` | 9 | — |
| `cli._anima_tool（非公開）` | 33 | — |
| `cli._gateway（非公開）` | 93 | — |
| `cli.codex_command_hook` | 64 | CLI adapter for Codex's ``PreToolUse`` command-policy hook. |
| `cli.demo` | 409 | Native ``animaworks demo`` command. |
| `cli.parser` | 1082 | — |
| `cli.tool_dispatch` | 414 | CLI dispatch for external tools, submit tasks, and command aliases. |

## `cli.commands`

—

| Module | Lines | docstring first line |
|---|---:|---|
| `cli.commands` | 5 | — |
| `cli.commands.anima` | 303 | — |
| `cli.commands.anima_export_cmd` | 67 | — |
| `cli.commands.anima_mgmt` | 1160 | CLI commands for anima process management. |
| `cli.commands.board` | 216 | — |
| `cli.commands.company_cmd` | 272 | — |
| `cli.commands.config_cmd` | 238 | CLI handlers and interactive wizard for ``animaworks config``. |
| `cli.commands.cost_cmd` | 326 | — |
| `cli.commands.enclave_cmd` | 345 | Operational commands for enclave runtimes. |
| `cli.commands.hub` | 178 | — |
| `cli.commands.import_cmd` | 88 | — |
| `cli.commands.index_cmd` | 376 | — |
| `cli.commands.init_cmd` | 155 | — |
| `cli.commands.internal_cmd` | 156 | — |
| `cli.commands.logs` | 209 | CLI commands for viewing anima logs. |
| `cli.commands.mcp_cmd` | 66 | — |
| `cli.commands.memory_cmd` | 56 | — |
| `cli.commands.messaging` | 86 | — |
| `cli.commands.migrate_cmd` | 157 | — |
| `cli.commands.models_cmd` | 304 | CLI commands for model information and management. |
| `cli.commands.optimize_assets` | 189 | — |
| `cli.commands.profile` | 332 | — |
| `cli.commands.rag_repair_status` | 147 | Status reporting for persistent RAG repair state. |
| `cli.commands.remake_cmd` | 279 | — |
| `cli.commands.repair_rag_cmd` | 135 | — |
| `cli.commands.server` | 903 | — |
| `cli.commands.skills` | 211 | — |
| `cli.commands.supervisor_cmd` | 91 | — |
| `cli.commands.task_cmd` | 667 | — |
| `cli.commands.task_store_cmd` | 259 | Operator-only, cohort-scoped task migration and current-state export. |
| `cli.commands.timeline` | 81 | — |
| `cli.commands.tmp_cmd` | 173 | — |
| `cli.commands.vault_cmd` | 626 | — |

## `cli.tui`

—

| Module | Lines | docstring 1st line |
|---|---:|---|
| `cli.tui` | 207 | — |
| `cli.tui.app` | 1936 | — |
| `cli.tui.client` | 395 | — |
| `cli.tui.commands` | 251 | — |
| `cli.tui.keybindings` | 90 | Keybinding configuration for the TUI. |
| `cli.tui.markdown` | 535 | Markdown → Rich renderables, tuned for a terminal transcript. |
| `cli.tui.session` | 219 | Session persistence for the TUI. |
| `cli.tui.sse` | 98 | — |
| `cli.tui.state` | 280 | Pure client-side UI state for the TUI sidebar, activity feed and palette. |
| `cli.tui.widgets.call_human` | 85 | A call_human notification card rendered in the transcript. |
| `cli.tui.widgets.chat_input` | 152 | — |
| `cli.tui.widgets.palette` | 115 | Slash-command completion palette. |
| `cli.tui.widgets.response_status` | 63 | — |
| `cli.tui.widgets.sidebar` | 248 | Sidebar widget: list of animas + activity feed. |
| `cli.tui.widgets.status_bar` | 160 | — |
| `cli.tui.widgets.thinking` | 98 | — |
| `cli.tui.widgets.tool_card` | 140 | — |
| `cli.tui.widgets.transcript` | 293 | — |

## `cli.tui.widgets`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `cli.tui.widgets` | 32 | — |

## `core`

—

| Module | Lines | docstring 1st line |
|---|---:|---|
| `core` | 7 | — |
| `core.credentials` | 276 | — |
| `core.exceptions` | 157 | — |
| `core.host_api` | 88 | — |
| `core.internal_api` | 51 | — |
| `core.paths` | 235 | Centralized path resolution for AnimaWorks. |
| `core.schemas` | 241 | — |
| `core.time_utils` | 103 | — |
| `core.trust` | 446 | — |

## `core.activity`

Activity log recording, replay, and timeline display.

| Module | Lines | docstring 1st line |
|---|---:|---|
| `core.activity` | 24 | — |
| `core.activity.audit` | 290 | — |
| `core.activity.conversation` | 1422 | — |
| `core.activity.event_export` | 33 | — |
| `core.activity.format` | 571 | — |
| `core.activity.logger` | 584 | — |
| `core.activity.models` | 202 | — |
| `core.activity.replay` | 537 | — |
| `core.activity.rotation` | 187 | — |
| `core.activity.runtime_context` | 30 | — |
| `core.activity.slack_mirror` | 601 | — |
| `core.activity.timeline` | 348 | — |

## `core.agent`

LLM agent execution, conversation control, and engine integration.

| Module | Lines | docstring 1st line |
|---|---:|---|
| `core.agent` | 23 | — |
| `core.agent.agent_core` | 325 | — |
| `core.agent.cycle` | 1533 | — |
| `core.agent.executor_factory` | 180 | — |
| `core.agent.priming` | 510 | — |
| `core.agent.prompt_log` | 151 | — |
| `core.agent.session_compactor` | 566 | Per-Anima × per-thread_id idle compaction timer management. |

## `core.anima`

Digital Anima lifecycle and runtime objects.

| Module | Lines | docstring 1st line |
|---|---:|---|
| `core.anima` | 23 | — |
| `core.anima._mixin_protocols（非公開）` | 124 | Structural host protocols for the compositional mixins. |
| `core.anima.admin` | 144 | — |
| `core.anima.asset_reconciler` | 787 | — |
| `core.anima.bootstrap_state` | 592 | — |
| `core.anima.chat_attachments` | 253 | — |
| `core.anima.digital_anima` | 702 | — |
| `core.anima.emotion_tag` | 84 | Shared emotion-tag extraction for LLM responses. |
| `core.anima.export` | 234 | Export an Anima workspace in OpenClaw or Hermes Agent layout. |
| `core.anima.factory` | 876 | Anima creation factory: create new Digital Animas from templates, blank, or MD files. |
| `core.anima.heartbeat` | 970 | — |
| `core.anima.heartbeat_inputs` | 522 | — |
| `core.anima.heartbeat_pacing` | 192 | — |
| `core.anima.image_artifacts` | 219 | — |
| `core.anima.inbox` | 1130 | — |
| `core.anima.inbox_overflow` | 100 | — |
| `core.anima.initiatives` | 476 | — |
| `core.anima.lifecycle` | 1693 | — |
| `core.anima.messaging` | 1332 | — |
| `core.anima.response_normalize` | 150 | — |
| `core.anima.roster` | 83 | — |
| `core.anima.settings_store` | 111 | — |
| `core.anima.skills_check` | 15 | — |
| `core.anima.workspace_files` | 178 | — |

## `core.auth`

Management of user authentication, sessions, and credentials.

| Module | Lines | docstring 1st line |
|---|---:|---|
| `core.auth` | 7 | — |
| `core.auth.manager` | 304 | — |
| `core.auth.models` | 45 | — |

## `core.channels`

Shared send clients and token resolution for Slack, Discord, and Chatwork.

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.channels` | 1 | Shared clients and token resolution for external communication channels. |
| `core.channels.chatwork` | 33 | Central Chatwork message send client. |
| `core.channels.discord` | 346 | Central Discord REST API v10 client for channel messaging. |
| `core.channels.slack` | 97 | Central Slack Web API and incoming-webhook send client. |
| `core.channels.tokens` | 102 | Per-Anima external-channel token resolution. |

## `core.config`

Application configuration schema, loading, validation, and migration.

| Module | Lines | docstring 1st line |
|---|---:|---|
| `core.config` | 42 | — |
| `core.config.anima_registry` | 314 | Anima registration in config.json: register, unregister, rename. |
| `core.config.env_slots` | 92 | — |
| `core.config.file_access_policy` | 608 | — |
| `core.config.global_permissions` | 259 | — |
| `core.config.helper_models` | 619 | — |
| `core.config.io` | 530 | Configuration I/O: singleton cache, load, and save. |
| `core.config.local_llm` | 69 | Helpers for local Ollama-backed model defaults and role presets. |
| `core.config.migrate` | 201 | — |
| `core.config.model_catalog` | 197 | Static model catalog and per-request model override validation. |
| `core.config.model_config` | 885 | Model configuration resolution: load_model_config, penalties, max_tokens. |
| `core.config.model_discovery` | 581 | Dynamic discovery of the "mode + model" catalog from the installed CLIs. |
| `core.config.model_mode` | 489 | Model execution mode resolution for canonical S/C/D/G/X/Y/A modes. |
| `core.config.models` | 101 | Central configuration module — facade re-exporting split modules. |
| `core.config.onepassword` | 126 | Thin wrapper around the 1Password ``op`` CLI. |
| `core.config.ops` | 203 | Application operations for reading and updating AnimaWorks configuration. |
| `core.config.resolver` | 160 | Configuration resolution: status.json merge with anima_defaults. |
| `core.config.schemas` | 1643 | Pydantic configuration schemas for AnimaWorks. |
| `core.config.vault` | 476 | Credential vault with PyNaCl SealedBox encryption. |
| `core.config.vault_ops` | 615 | Core operator operations for the vault and its 1Password mapping. |
| `core.config.vault_sources` | 219 | Mapping between vault keys and 1Password references. |

## `core.enclave`

Configuration models and startup security guards for isolated enclave mode.

| Module | Lines | docstring first line |
|---|---:|---|
| `core.enclave` | 54 | Enclave mode: an isolated runtime instance that bind to a dedicated socket. |
| `core.enclave.config` | 207 | Configuration models for enclave mode. |
| `core.enclave.egress.audit` | 62 | Audit logging for the egress pipeline. |
| `core.enclave.egress.config` | 113 | Configuration model for the egress pipeline. |
| `core.enclave.egress.fs` | 38 | Small filesystem helpers enforcing enclave file/directory permissions. |
| `core.enclave.egress.masker.dispatch` | 40 | Profile dispatch for the built-in masker. |
| `core.enclave.egress.masker.facts` | 162 | Rule-based masking of record facts. |
| `core.enclave.egress.masker.log_pii` | 115 | Masking of log/audit PII. |
| `core.enclave.egress.masker.ner` | 97 | Named-entity recognition masking using MeCab (fugashi + IPADIC). |
| `core.enclave.egress.models` | 57 | Data structures for the egress pipeline. |
| `core.enclave.egress.pipeline` | 96 | Egress pipeline: apply configured stages and fail closed on any error. |
| `core.enclave.egress.stages` | 236 | Stage implementations for the egress pipeline. |
| `core.enclave.gateway` | 521 | Gateway: the ingress point of an enclave instance. |
| `core.enclave.gateway_server` | 219 | Lifecycle and Unix-socket wiring for the enclave gateway. |
| `core.enclave.guards` | 274 | Startup guards for enclave mode. |
| `core.enclave.jobs` | 254 | Persistent query jobs for the enclave gateway. |
| `core.enclave.laravel_crypt` | 115 | Helpers for decrypting Laravel ``Crypt::encryptString`` payloads. |
| `core.enclave.ops` | 78 | Operational helpers for enclave health checks and audit summaries. |
| `core.enclave.raw_store` | 150 | Private storage for unmodified results read by enclave tools. |
| `core.enclave.secrets` | 150 | Read secrets from the enclave credentials store. |
| `core.enclave.ssm_tunnel` | 615 | SSM Session Manager port-forward tunnels for enclave SQL sources. |

## `core.enclave.egress`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.enclave.egress` | 29 | Egress pipeline: mask outgoing answers before they leave an enclave. |

## `core.enclave.egress.masker`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.enclave.egress.masker` | 19 | Built-in masker for the egress pipeline. |

## `core.execution`

Tool execution, command execution, and safety controls.

| Module | Lines | docstring first line |
|---|---:|---|
| `core.execution` | 60 | — |
| `core.execution._shortterm_handoff（非公開）` | 145 | — |
| `core.execution._streaming（非公開）` | 303 | — |
| `core.execution._tool_summary（非公開）` | 99 | — |
| `core.execution.base` | 934 | — |
| `core.execution.busy_probe` | 99 | Congestion probe for self-hosted fallback models (vLLM ``/metrics`` or llm-gate). |
| `core.execution.cli_stream` | 328 | — |
| `core.execution.engine_base` | 76 | — |
| `core.execution.engines.agy.executor` | 795 | — |
| `core.execution.engines.claude._sdk_hooks（非公開）` | 632 | — |
| `core.execution.engines.claude._sdk_interrupt（非公開）` | 112 | — |
| `core.execution.engines.claude._sdk_options（非公開）` | 573 | — |
| `core.execution.engines.claude._sdk_patch（非公開）` | 261 | — |
| `core.execution.engines.claude._sdk_security（非公開）` | 314 | — |
| `core.execution.engines.claude._sdk_session（非公開）` | 586 | — |
| `core.execution.engines.claude._sdk_stream（非公開）` | 503 | — |
| `core.execution.engines.claude.executor` | 867 | — |
| `core.execution.engines.codex.events` | 664 | — |
| `core.execution.engines.codex.executor` | 844 | — |
| `core.execution.engines.codex.setup` | 964 | — |
| `core.execution.engines.cursor.executor` | 682 | — |
| `core.execution.engines.gemini.executor` | 461 | — |
| `core.execution.engines.grok.executor` | 1033 | — |
| `core.execution.engines.litellm._litellm_context（非公開）` | 528 | — |
| `core.execution.engines.litellm._litellm_tools（非公開）` | 404 | — |
| `core.execution.engines.litellm._llm_call（非公開）` | 326 | — |
| `core.execution.engines.litellm.executor` | 1068 | — |
| `core.execution.events` | 255 | — |
| `core.execution.fallback_activity` | 296 | Activity-log integration for ephemeral runtime model fallback. |
| `core.execution.github_identity` | 162 | GitHub identity resolution for executor environments. |
| `core.execution.loop_guards` | 411 | In-loop guard mechanisms for the self-hosted execution loops (Mode A/B). |
| `core.execution.mcp_env` | 39 | — |
| `core.execution.process_runner` | 184 | — |
| `core.execution.reminder` | 128 | — |
| `core.execution.session.board_reply` | 100 | — |
| `core.execution.session.engine_session` | 160 | — |
| `core.execution.session.session_context` | 117 | — |
| `core.execution.session.session_ids` | 116 | — |
| `core.execution.session.session_store` | 139 | — |
| `core.execution.session.session_types` | 73 | — |
| `core.execution.tool_evidence` | 182 | — |
| `core.execution.watchdog` | 139 | — |
| `core.execution.workspace_env` | 75 | — |

## `core.execution.engines`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.execution.engines` | 6 | — |

## `core.execution.engines.agy`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.execution.engines.agy` | 6 | — |

## `core.execution.engines.claude`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.execution.engines.claude` | 18 | — |

## `core.execution.engines.codex`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.execution.engines.codex` | 6 | — |

## `core.execution.engines.cursor`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.execution.engines.cursor` | 6 | — |

## `core.execution.engines.gemini`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.execution.engines.gemini` | 6 | — |

## `core.execution.engines.grok`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.execution.engines.grok` | 6 | — |

## `core.execution.engines.litellm`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.execution.engines.litellm` | 6 | — |

## `core.execution.session`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.execution.session` | 7 | — |

## `core.hub`

Company timeline storage and read positions.

| Module | Lines | docstring first line |
|---|---:|---|
| `core.hub` | 41 | — |
| `core.hub.avatar` | 167 | — |
| `core.hub.boards` | 61 | — |
| `core.hub.mcp_app` | 722 | — |
| `core.hub.members` | 328 | — |
| `core.hub.setup_prompt` | 186 | — |
| `core.hub.silence` | 123 | — |
| `core.hub.timeline` | 361 | — |
| `core.hub.timeline_activity` | 159 | — |
| `core.hub.timeline_human` | 297 | — |
| `core.hub.wake` | 378 | — |

## `core.i18n`

Translation catalogs and language selection.

| Module | Lines | docstring 1st line |
|---|---:|---|
| `core.i18n` | 135 | Lightweight i18n support for runtime strings. |
| `core.i18n.strings.communication` | 46 | Domain-specific i18n strings. |
| `core.i18n.strings.company` | 18 | Localized strings for company management. |
| `core.i18n.strings.config` | 840 | Domain-specific i18n strings. |
| `core.i18n.strings.discord` | 28 | — |
| `core.i18n.strings.execution` | 219 | Domain-specific i18n strings. |
| `core.i18n.strings.handler` | 862 | Domain-specific i18n strings (handler part 1). |
| `core.i18n.strings.handler_ext` | 415 | Domain-specific i18n strings (handler part 2). |
| `core.i18n.strings.lifecycle` | 214 | Domain-specific i18n strings. |
| `core.i18n.strings.memory` | 444 | Domain-specific i18n strings. |
| `core.i18n.strings.migrate` | 124 | — |
| `core.i18n.strings.misc` | 538 | Domain-specific i18n strings. |
| `core.i18n.strings.misc_routes` | 21 | Domain-specific i18n strings (legacy route modules). |
| `core.i18n.strings.models` | 70 | Localized CLI messages for model inspection. |
| `core.i18n.strings.phone` | 127 | — |
| `core.i18n.strings.server` | 411 | Domain-specific i18n strings. |
| `core.i18n.strings.supervisor` | 140 | Domain-specific i18n strings. |
| `core.i18n.strings.tmp` | 74 | — |
| `core.i18n.strings.tooling` | 175 | Domain-specific i18n strings (tool prompts and tooling). |
| `core.i18n.strings.tooling_schema` | 542 | Domain-specific i18n strings (schema.*). |
| `core.i18n.strings.tooling_schema_ext` | 249 | Domain-specific i18n strings (schema.* part 2). |
| `core.i18n.strings.vault` | 103 | Domain-specific i18n strings for vault and 1Password operations. |
| `core.i18n.strings.zoom` | 239 | — |

## `core.i18n.strings`

—

| Module | Lines | docstring first line |
|---|---:|---|
| `core.i18n.strings` | 65 | Merge all domain string modules into a single dict. |

## `core.infra`

Infrastructure functions such as logs, databases, and caches.

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.infra` | 6 | — |
| `core.infra.event_export` | 389 | — |
| `core.infra.execution_sdk_preflight` | 126 | — |
| `core.infra.gpu` | 238 | — |
| `core.infra.inference` | 127 | — |
| `core.infra.log_queue` | 394 | Non-blocking log delivery for the server process. |
| `core.infra.logging_config` | 542 | Centralized logging configuration for AnimaWorks. |
| `core.infra.runtime_init` | 447 | First-launch initialization: copy templates to runtime data directory. |
| `core.infra.startup_progress` | 191 | — |
| `core.infra.tmp_cleanup` | 254 | — |

## `core.integrations`

Implementation of external service integrations and animaworks-tool.

| Module | Lines | docstring 1st line |
|---|---:|---|
| `core.integrations` | 79 | Core integration tool discovery and registry. |
| `core.integrations._anima_icon_url（非公開）` | 322 | Anima icon URL resolution — dashboard, outbound, Slack, notifications, tools, etc. |
| `core.integrations._async_compat（非公開）` | 41 | Async compatibility helpers for tools with synchronous HTTP clients. |
| `core.integrations._base（非公開）` | 200 | — |
| `core.integrations._cache（非公開）` | 172 | Shared SQLite message cache base class for communication tools. |
| `core.integrations._chatwork_cache（非公開）` | 329 | SQLite message cache for Chatwork offline search and unreplied detection. |
| `core.integrations._chatwork_client（非公開）` | 240 | HTTP client for the Chatwork v2 API. |
| `core.integrations._chatwork_cli（非公開）` | 633 | Standalone CLI entry point for the Chatwork tool. |
| `core.integrations._chatwork_identity（非公開）` | 76 | Chatwork identity and delegation resolution. |
| `core.integrations._chatwork_markdown（非公開）` | 162 | Markdown-to-Chatwork format conversion utilities. |
| `core.integrations._chatwork_redact（非公開）` | 51 | Mask shared-device certificate passwords in Chatwork message bodies. |
| `core.integrations._comm_cli（非公開）` | 64 | — |
| `core.integrations._discord_cache（非公開）` | 293 | SQLite message cache for Discord (offline search, sync state). |
| `core.integrations._discord_client（非公開）` | 47 | Backward-compatible Discord client import path. |
| `core.integrations._discord_cli（非公開）` | 297 | Standalone CLI entry point for Discord tools. |
| `core.integrations._discord_markdown（非公開）` | 138 | Discord markup helpers: plain-text cleanup and length limits. |
| `core.integrations._google_auth（非公開）` | 240 | Shared OAuth2 credential handling for Google integrations. |
| `core.integrations._image_clients（非公開）` | 93 | API clients and shared constants for image/3D generation. |
| `core.integrations._image_cli（非公開）` | 371 | CLI entry point for ``animaworks-tool image_gen``. |
| `core.integrations._image_glb（非公開）` | 473 | GLB/FBX asset conversion, optimisation, and compression. |
| `core.integrations._image_pipeline（非公開）` | 939 | ImageGenPipeline – orchestrates the full character asset generation. |
| `core.integrations._image_pixel（非公開）` | 624 | Generate a Pixel Workspace character sheet from an approved base sheet. |
| `core.integrations._image_schemas（非公開）` | 42 | Tool schemas and CLI guide for image generation. |
| `core.integrations._retry（非公開）` | 170 | Shared retry/backoff utility for AnimaWorks tools. |
| `core.integrations._slack_cache（非公開）` | 435 | SQLite message cache for Slack (offline search, unreplied detection). |
| `core.integrations._slack_client（非公開）` | 308 | Slack Web API client with rate-limit retry and pagination. |
| `core.integrations._slack_cli（非公開）` | 315 | Standalone CLI entry point for Slack tools. |
| `core.integrations._slack_markdown（非公開）` | 240 | Slack markdown conversion and formatting utilities. |
| `core.integrations.aws_collector` | 408 | AnimaWorks AWS collector tool — ECS status, CloudWatch logs & metrics. |
| `core.integrations.call_human` | 113 | — |
| `core.integrations.chatwork` | 281 | Chatwork integration for AnimaWorks. |
| `core.integrations.discord` | 284 | Discord integration for AnimaWorks. |
| `core.integrations.enclave` | 554 | Host-side tools for submitting and managing enclave ask jobs. |
| `core.integrations.enclave_aws` | 866 | Read-only AWS data tools for the enclave runtime. |
| `core.integrations.enclave_progress` | 111 | Tool for an anima to write interim progress onto an enclave ask job. |
| `core.integrations.enclave_records` | 222 | Read configured JSONL datasets from inside an enclave runtime. |
| `core.integrations.enclave_sql` | 397 | Read-only MySQL query tools for the enclave runtime. |
| `core.integrations.github` | 418 | AnimaWorks GitHub tool — gh CLI wrapper. |
| `core.integrations.gmail` | 1262 | AnimaWorks Gmail tool -- direct Gmail API access. |
| `core.integrations.google_calendar` | 615 | — |
| `core.integrations.google_sheets` | 470 | — |
| `core.integrations.google_tasks` | 445 | AnimaWorks Google Tasks tool -- Google Tasks API access. |
| `core.integrations.image.codex` | 370 | Codex CLI image generation client (image_gen tool via local codex). |
| `core.integrations.image.constants` | 57 | URL constants, timeouts, and execution profiles for image/3D generation. |
| `core.integrations.image.diffusers_local` | 905 | Local Diffusers-backed image generation helpers. |
| `core.integrations.image.fal` | 243 | Fal.ai Flux Kontext and Flux Pro text-to-image API clients. |
| `core.integrations.image.meshy` | 311 | Meshy Image-to-3D, Rigging, and Animation API client. |
| `core.integrations.image.novelai` | 193 | NovelAI V4.5 API client for anime full-body image generation. |
| `core.integrations.image.prompts` | 279 | Prompt constants for bustup, chibi, and expression variants. |
| `core.integrations.image.utils` | 169 | Shared utilities for image/3D generation clients. |
| `core.integrations.image_gen` | 420 | Character image & 3-D model generation tool for AnimaWorks. |
| `core.integrations.local_llm` | 552 | AnimaWorks local LLM tool -- Ollama API client. |
| `core.integrations.meeting` | 130 | Tools for an Anima attending a meeting through its bridge page: the board, the chat, leaving. |
| `core.integrations.notion` | 862 | Notion integration for AnimaWorks. |
| `core.integrations.slack` | 352 | Slack integration for AnimaWorks. |
| `core.integrations.transcribe` | 429 | AnimaWorks transcribe tool -- Whisper speech-to-text with LLM refinement. |
| `core.integrations.web_search` | 408 | Web Search tool for AnimaWorks. |
| `core.integrations.x_search` | 348 | X (Twitter) Search tool for AnimaWorks. |

## `core.integrations.image`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.integrations.image` | 85 | Image and 3D generation API clients and shared constants. |

## `core.lifecycle`

Anima startup, shutdown, and initialization lifecycle.

| Module | Lines | docstring first line |
|---|---:|---|
| `core.lifecycle` | 16 | — |
| `core.lifecycle.system_consolidation` | 225 | — |

## `core.llm`

Common functionality for LLM error classification, rate control, and retry.

| Module | Lines | docstring first line |
|---|---:|---|
| `core.llm` | 1 | LLM-related core utilities. |
| `core.llm.guard.backoff` | 42 | Backoff timing helpers for coordinated LLM retry. |
| `core.llm.guard.error_classifier` | 818 | Centralized LLM API error classification for coordinated recovery. |
| `core.llm.guard.rate_guard` | 341 | Cross-process LLM rate guard (fleet-wide circuit breaker). |
| `core.llm.helper_completion` | 145 | — |
| `core.llm.oneshot` | 990 | Shared LLM helper utilities for memory-management modules. |

## `core.llm.guard`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.llm.guard` | 1 | Provider-independent LLM retry and failure guards. |

## `core.mcp`

Model Context Protocol server and client.

| Module | Lines | docstring 1st line |
|---|---:|---|
| `core.mcp` | 0 | — |
| `core.mcp.server` | 738 | — |

## `core.memory`

Storage, search, and organization of conversation and episode memory.

| Module | Lines | docstring first line |
|---|---:|---|
| `core.memory` | 20 | — |
| `core.memory._llm_parse（非公開）` | 162 | Shared LLM-output parsing helpers for the memory pipeline. |
| `core.memory.config_reader` | 31 | — |
| `core.memory.conversation.compression` | 324 | Compression logic for conversation memory. |
| `core.memory.conversation.finalize` | 493 | Session finalization for conversation memory. |
| `core.memory.conversation.memory` | 349 | Conversation memory (会話記憶 / working memory) management. |
| `core.memory.conversation.models` | 149 | Data classes and constants for conversation memory. |
| `core.memory.conversation.prompt` | 270 | Prompt building functions for conversation memory. |
| `core.memory.conversation.shortterm` | 313 | Short-term memory (短期記憶) management. |
| `core.memory.conversation.state_update` | 55 | State update functions for conversation memory finalization. |
| `core.memory.conversation.streaming_journal` | 473 | — |
| `core.memory.facts.chunking` | 91 | — |
| `core.memory.facts.config` | 85 | — |
| `core.memory.facts.connections` | 544 | — |
| `core.memory.facts.entity_index` | 452 | — |
| `core.memory.facts.extraction` | 529 | — |
| `core.memory.facts.extractor` | 431 | LLM-based entity and fact extraction pipeline. |
| `core.memory.facts.invalidation` | 515 | — |
| `core.memory.facts.invalidation_llm` | 154 | — |
| `core.memory.facts.live` | 578 | — |
| `core.memory.facts.observability` | 41 | — |
| `core.memory.facts.ontology` | 247 | Pydantic models for entity / fact extraction results. |
| `core.memory.facts.prompts.en` | 133 | English prompts for entity / fact extraction. |
| `core.memory.facts.prompts.ja` | 135 | Japanese prompts for entity / fact extraction. |
| `core.memory.facts.store` | 460 | — |
| `core.memory.frontmatter` | 430 | — |
| `core.memory.importance` | 44 | — |
| `core.memory.io` | 59 | — |
| `core.memory.maintenance.activity_compaction` | 479 | — |
| `core.memory.maintenance.background_review` | 565 | — |
| `core.memory.maintenance.consolidation` | 1190 | — |
| `core.memory.maintenance.cron_logger` | 159 | — |
| `core.memory.maintenance.cron_noop` | 325 | — |
| `core.memory.maintenance.forgetting` | 587 | — |
| `core.memory.maintenance.housekeeping` | 1952 | — |
| `core.memory.maintenance.hygiene` | 75 | — |
| `core.memory.maintenance.resolution_tracker` | 60 | — |
| `core.memory.manager` | 693 | — |
| `core.memory.peer_profiles` | 37 | — |
| `core.memory.priming.channel_a` | 70 | — |
| `core.memory.priming.channel_b` | 610 | — |
| `core.memory.priming.channel_c` | 610 | — |
| `core.memory.priming.channel_e` | 205 | — |
| `core.memory.priming.channel_f` | 215 | — |
| `core.memory.priming.channel_g` | 113 | — |
| `core.memory.priming.constants` | 92 | — |
| `core.memory.priming.engine` | 503 | — |
| `core.memory.priming.format` | 124 | — |
| `core.memory.priming.items` | 59 | — |
| `core.memory.priming.outbound` | 245 | — |
| `core.memory.priming.policy` | 25 | — |
| `core.memory.priming.result` | 76 | — |
| `core.memory.priming.utils` | 284 | — |
| `core.memory.rag.cli_access` | 228 | CLI access to phase3 vector stores through the active owner or server. |
| `core.memory.rag.contextual_header` | 163 | — |
| `core.memory.rag.direct_access` | 24 | — |
| `core.memory.rag.embedding` | 432 | — |
| `core.memory.rag.endpoints` | 79 | — |
| `core.memory.rag.episode_time` | 46 | — |
| `core.memory.rag.exclusion` | 38 | — |
| `core.memory.rag.facts_chunker` | 100 | — |
| `core.memory.rag.index_signature` | 27 | Compatibility diagnostics for an existing embedding index signature. |
| `core.memory.rag.indexer` | 1591 | — |
| `core.memory.rag.indexer_delete` | 135 | — |
| `core.memory.rag.owner_lock` | 84 | Exclusive ownership lock for an anima's native vector database. |
| `core.memory.rag.repair.detect` | 744 | — |
| `core.memory.rag.repair.rebuild` | 401 | — |
| `core.memory.rag.repair.state` | 191 | Persistent repair-state helpers for RAG auto-repair. |
| `core.memory.rag.repair.types` | 27 | — |
| `core.memory.rag.retriever` | 802 | — |
| `core.memory.rag.shared_check_registry` | 140 | — |
| `core.memory.rag.shared_meta` | 162 | — |
| `core.memory.rag.sqlite_health` | 359 | — |
| `core.memory.rag.store` | 808 | — |
| `core.memory.rag.vector_client` | 497 | — |
| `core.memory.rag.vector_ops` | 88 | Conversion between vector API requests and the MemoryService wire format. |
| `core.memory.rag.vector_registry` | 160 | — |
| `core.memory.retrieval.bm25` | 1326 | — |
| `core.memory.retrieval.code_index` | 221 | — |
| `core.memory.retrieval.confidence_gate` | 39 | — |
| `core.memory.retrieval.entity` | 192 | — |
| `core.memory.retrieval.pipeline` | 92 | — |
| `core.memory.retrieval.query_expansion` | 496 | — |
| `core.memory.retrieval.rag_search` | 1149 | — |
| `core.memory.retrieval.reranker` | 280 | — |
| `core.memory.retrieval.rrf` | 107 | — |
| `core.memory.retrieval.search_metadata` | 108 | — |
| `core.memory.retrieval.time_expr` | 230 | — |
| `core.memory.retrieval.types` | 38 | — |
| `core.memory.retrieval.unified_search` | 722 | — |
| `core.memory.skill_metadata` | 49 | — |
| `core.memory.state_lock` | 96 | Process-safe locking for ``state/current_state.md`` updates. |

## `core.memory.conversation`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.memory.conversation` | 23 | — |

## `core.memory.facts`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.memory.facts` | 37 | — |

## `core.memory.facts.prompts`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.memory.facts.prompts` | 3 | — |

## `core.memory.maintenance`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.memory.maintenance` | 6 | — |

## `core.memory.priming`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.memory.priming` | 54 | Priming layer - automatic memory retrieval (automatic recall). |

## `core.memory.rag`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.memory.rag` | 23 | — |

## `core.memory.rag.repair`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.memory.rag.repair` | 31 | — |

## `core.memory.retrieval`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.memory.retrieval` | 1 | Memory retrieval pipeline; import specific modules directly. |

## `core.messaging`

Message delivery between animas and with the outside world.

| Module | Lines | docstring first line |
|---|---:|---|
| `core.messaging` | 6 | — |
| `core.messaging.board` | 502 | — |
| `core.messaging.board_client` | 55 | — |
| `core.messaging.board_deliveries` | 137 | — |
| `core.messaging.board_fanout` | 228 | — |
| `core.messaging.board_reads` | 306 | — |
| `core.messaging.discord_webhooks` | 296 | — |
| `core.messaging.flows` | 676 | — |
| `core.messaging.inbox_quiet_window` | 38 | — |
| `core.messaging.mentions` | 32 | — |
| `core.messaging.messenger` | 1070 | — |
| `core.messaging.outbound` | 408 | — |
| `core.messaging.outbound_auto` | 390 | — |
| `core.messaging.recipient_status` | 79 | — |
| `core.messaging.reply_grants` | 253 | — |
| `core.messaging.sender` | 34 | — |

## `core.migrations`

Gradual migration of runtime data formats.

| Module | Lines | docstring first line |
|---|---:|---|
| `core.migrations` | 1 | Runtime migration framework; import specific modules directly. |
| `core.migrations.registry` | 149 | — |
| `core.migrations.standard_files_rollback` | 161 | Rollback support for the standard workspace-file migration (A2). |
| `core.migrations.steps` | 1562 | Migration step implementations for AnimaWorks runtime data. |
| `core.migrations.template_sync` | 144 | — |
| `core.migrations.tracker` | 157 | — |

## `core.notification`

Notification generation and delivery.

| Module | Lines | docstring first line |
|---|---:|---|
| `core.notification` | 40 | — |
| `core.notification.channels.chatwork` | 79 | — |
| `core.notification.channels.discord` | 251 | — |
| `core.notification.channels.line` | 86 | — |
| `core.notification.channels.ntfy` | 87 | — |
| `core.notification.channels.slack` | 263 | — |
| `core.notification.channels.telegram` | 91 | — |
| `core.notification.channels.web` | 65 | — |
| `core.notification.interactive` | 630 | — |
| `core.notification.notifier` | 385 | — |
| `core.notification.reply_routing` | 584 | — |
| `core.notification.slack_names` | 67 | — |

## `core.notification.channels`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.notification.channels` | 7 | — |

## `core.org`

Organization models such as companies, departments, and roles.

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.org` | 6 | — |
| `core.org.company` | 1212 | Company membership and cross-company boundary helpers. |
| `core.org.company_resources` | 86 | — |
| `core.org.hierarchy` | 39 | — |
| `core.org.org_sync` | 483 | — |
| `core.org.workspace` | 232 | — |

## `core.phone`

Speech synthesis, call status, and Webhook management for the Twilio phone channel.

| Module | Lines | docstring 1st line |
|---|---:|---|
| `core.phone` | 7 | — |
| `core.phone.alert` | 235 | — |
| `core.phone.audio_store` | 81 | — |
| `core.phone.session` | 66 | — |
| `core.phone.speech` | 96 | — |
| `core.phone.stream_tokens` | 101 | — |
| `core.phone.stream_transport` | 120 | — |
| `core.phone.twilio_client` | 227 | — |
| `core.phone.urgent` | 46 | — |

## `core.platform`

Integration layer that absorbs differences between execution engines and OSes.

| Module | Lines | docstring 1st line |
|---|---:|---|
| `core.platform` | 4 | — |
| `core.platform.agy` | 32 | — |
| `core.platform.atomic_io` | 217 | — |
| `core.platform.claude_code` | 194 | — |
| `core.platform.codex` | 245 | — |
| `core.platform.cursor` | 60 | — |
| `core.platform.env` | 93 | — |
| `core.platform.fd_limits` | 60 | — |
| `core.platform.gemini` | 42 | — |
| `core.platform.grok` | 40 | — |
| `core.platform.locks` | 125 | — |
| `core.platform.pid` | 46 | — |
| `core.platform.process` | 379 | — |
| `core.platform.process_role` | 68 | Low-level environment access for process-role metadata. |
| `core.platform.processing_lease` | 344 | — |
| `core.platform.scratch` | 99 | — |
| `core.platform.state_writer` | 1038 | — |
| `core.platform.status_store` | 60 | — |
| `core.platform.subprocess_entries` | 23 | — |
| `core.platform.tasks` | 35 | — |

## `core.prompt`

System prompt and context construction.

| Module | Lines | docstring first line |
|---|---:|---|
| `core.prompt` | 1 | Prompt construction package; import specific modules directly. |
| `core.prompt.assembler` | 307 | — |
| `core.prompt.builder` | 1319 | — |
| `core.prompt.context` | 490 | Context window usage tracker. |
| `core.prompt.messaging` | 150 | — |
| `core.prompt.org_context` | 379 | — |
| `core.prompt.sections` | 52 | — |

## `core.runtime`

Runtime components for the anima main, inter-process communication, and task execution.

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.runtime` | 1 | Runtime components owned by an individual Anima process. |
| `core.runtime.cron_diagnostics` | 85 | Registration-time diagnostics for cron schedules that waste LLM runs. |
| `core.runtime.cron_followup` | 169 | Shared command-cron follow-up policy for legacy and isolated runners. |
| `core.runtime.event_bus` | 88 | In-process event buffer for events emitted by an Anima main runner. |
| `core.runtime.inbox_rate_limiter` | 371 | Event-driven inbox wakeups and deferred trigger management. |
| `core.runtime.ipc` | 508 | IPC communication layer using JSON Lines over a platform-specific transport. |
| `core.runtime.ipc_v2` | 414 | Persistent duplex IPC v2 used between an Anima main and task runners. |
| `core.runtime.memory_service` | 774 | Anima-main-owned vector memory service. |
| `core.runtime.process_role` | 25 | Process role metadata shared by AnimaWorks process entry points. |
| `core.runtime.runner` | 1409 | Child process entry point for Anima subprocess. |
| `core.runtime.schedule_parser` | 484 | — |
| `core.runtime.scheduler_manager` | 1107 | APScheduler management for heartbeat and cron tasks. |
| `core.runtime.state_writer` | 27 | — |
| `core.runtime.streaming_handler` | 445 | Streaming IPC message handler. |
| `core.runtime.task_runner` | 1121 | Disposable task runner entry point. |
| `core.runtime.task_runner_supervisor` | 1524 | Anima-main-side lifecycle manager for disposable task runner processes. |
| `core.runtime.transport` | 240 | Transport helpers for IPC server/client communication. |

## `core.skills`

Skill discovery, loading, and execution support.

| Module | Lines | docstring first line |
|---|---:|---|
| `core.skills` | 20 | — |
| `core.skills.activation` | 459 | — |
| `core.skills.activation_render` | 56 | — |
| `core.skills.activation_state` | 89 | — |
| `core.skills.cron_context` | 251 | — |
| `core.skills.curator` | 555 | — |
| `core.skills.dense` | 251 | — |
| `core.skills.guard` | 430 | — |
| `core.skills.hub` | 551 | — |
| `core.skills.hub_storage` | 63 | — |
| `core.skills.index` | 613 | — |
| `core.skills.ledger` | 404 | — |
| `core.skills.loader` | 176 | — |
| `core.skills.migration._common（非公開）` | 179 | — |
| `core.skills.migration.hermes` | 560 | — |
| `core.skills.migration.hermes_format` | 170 | — |
| `core.skills.migration.openclaw` | 269 | — |
| `core.skills.migration.report` | 125 | — |
| `core.skills.models` | 384 | — |
| `core.skills.pointer_rewriter` | 221 | — |
| `core.skills.policy` | 84 | — |
| `core.skills.promotion` | 583 | — |
| `core.skills.promotion_approval` | 85 | — |
| `core.skills.promotion_utils` | 148 | — |
| `core.skills.reference_rewriter` | 422 | — |
| `core.skills.router` | 504 | — |
| `core.skills.router_metadata` | 85 | — |
| `core.skills.sources.github` | 152 | — |
| `core.skills.sources.local` | 81 | — |
| `core.skills.sources.url` | 51 | — |
| `core.skills.trust` | 143 | — |
| `core.skills.trust_gate` | 22 | — |
| `core.skills.usage` | 202 | — |

## `core.skills.migration`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.skills.migration` | 14 | — |

## `core.skills.sources`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.skills.sources` | 1 | Skill source adapters; import specific modules directly. |

## `core.tasks`

Task registration, status management, and execution control.

| Module | Lines | docstring 1st line |
|---|---:|---|
| `core.tasks` | 1 | Task queue, task board, delegated/background task execution and external task sources. |
| `core.tasks.autonomy_report` | 475 | — |
| `core.tasks.background` | 521 | — |
| `core.tasks.board.board_actions` | 260 | — |
| `core.tasks.board.housekeeping` | 188 | — |
| `core.tasks.board.models` | 39 | Pydantic models for the single TaskBoard view (read straight from TaskStore). |
| `core.tasks.board.notices` | 120 | — |
| `core.tasks.board.readiness` | 31 | Read-only boundary between legacy task files and canonical execution. |
| `core.tasks.board.tasks` | 1619 | Durable execution records; the single source of truth for the TaskBoard. |
| `core.tasks.board.view` | 119 | Single TaskBoard view built directly from the canonical TaskStore. |
| `core.tasks.dispatch` | 521 | — |
| `core.tasks.external.collector` | 211 | Multi-source external tasks collector with per-source fault isolation. |
| `core.tasks.external.models` | 47 | Data models for the external tasks snapshot store. |
| `core.tasks.external.sources.chatwork` | 228 | Chatwork external tasks collector (open my-tasks + unreplied To). |
| `core.tasks.external.sources.github` | 182 | GitHub external tasks collector via ``gh`` CLI. |
| `core.tasks.external.sources.gmail` | 124 | Gmail external tasks collector (unread inbox, last 7 days). |
| `core.tasks.external.sources.slack` | 184 | Slack external tasks collector (unreplied mentions via message cache). |
| `core.tasks.external.store` | 51 | Atomic JSON snapshot store for external tasks. |
| `core.tasks.pending_executor` | 1719 | Execute claimed TaskStore work in background lanes. |
| `core.tasks.queue` | 516 | — |
| `core.tasks.waiting` | 81 | — |
| `core.tasks.wake` | 70 | Cross-process wake fan-out for the PendingTaskExecutor. |

## `core.tasks.board`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.tasks.board` | 1 | Task board package; import specific modules directly. |

## `core.tasks.external`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.tasks.external` | 1 | External task collection package; import specific modules directly. |

## `core.tasks.external.sources`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.tasks.external.sources` | 8 | Per-source collectors for external tasks (stubs in this phase). |

## `core.text`

Text token estimation and truncation to fit within budget.

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.text` | 1 | Shared text processing utilities. |
| `core.text.tokens` | 92 | — |

## `core.tooling`

Tool schemas, permissions, and execution infrastructure.

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.tooling` | 1 | Tooling package; import specific modules to avoid eager handler loading. |
| `core.tooling._handler_protocols（非公開）` | 230 | Structural host protocols for the compositional mixins. |
| `core.tooling.codex_command_hook` | 31 | Core command-policy decision for Codex's PreToolUse hook. |
| `core.tooling.dispatch` | 256 | — |
| `core.tooling.handler` | 895 | — |
| `core.tooling.handler_base` | 292 | — |
| `core.tooling.handler_chat_files` | 87 | — |
| `core.tooling.handler_comms` | 1046 | — |
| `core.tooling.handler_create_anima` | 101 | — |
| `core.tooling.handler_delegation` | 310 | — |
| `core.tooling.handler_exec` | 374 | — |
| `core.tooling.handler_files` | 906 | — |
| `core.tooling.handler_heartbeat` | 197 | — |
| `core.tooling.handler_memory` | 1572 | — |
| `core.tooling.handler_org` | 39 | — |
| `core.tooling.handler_org_dashboard` | 203 | — |
| `core.tooling.handler_perms` | 448 | — |
| `core.tooling.handler_skills` | 864 | — |
| `core.tooling.handler_subordinate_control` | 457 | — |
| `core.tooling.handler_workspace` | 279 | — |
| `core.tooling.org_helpers` | 158 | — |
| `core.tooling.permissions` | 344 | — |
| `core.tooling.policy.action_gate` | 201 | — |
| `core.tooling.policy.command_policy` | 496 | — |
| `core.tooling.policy.registry` | 65 | — |
| `core.tooling.policy.schemas.admin` | 221 | — |
| `core.tooling.policy.schemas.builder` | 80 | — |
| `core.tooling.policy.schemas.channel` | 122 | — |
| `core.tooling.policy.schemas.chat_files` | 42 | — |
| `core.tooling.policy.schemas.converters` | 27 | — |
| `core.tooling.policy.schemas.loader` | 101 | — |
| `core.tooling.policy.schemas.memory` | 238 | — |
| `core.tooling.policy.schemas.notification` | 71 | — |
| `core.tooling.policy.schemas.session_todo` | 62 | — |
| `core.tooling.policy.schemas.skill` | 306 | — |
| `core.tooling.policy.schemas.supervisor` | 348 | — |
| `core.tooling.policy.schemas.task` | 275 | — |
| `core.tooling.policy.schemas.workspace` | 46 | — |
| `core.tooling.policy.submit_tasks` | 91 | — |
| `core.tooling.policy.surface` | 271 | — |
| `core.tooling.policy.tool_content` | 42 | — |
| `core.tooling.skill_creator` | 120 | — |
| `core.tooling.skill_promotion_tool` | 176 | — |
| `core.tooling.standalone` | 320 | — |
| `core.tooling.tool_context` | 17 | Shared runtime state passed to ToolHandler mixin delegates. |
| `core.tooling.truncation_markers` | 71 | — |

## `core.tooling.policy`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.tooling.policy` | 1 | Tool schemas and policy primitives shared by execution and tooling. |

## `core.tooling.policy.schemas`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.tooling.policy.schemas` | 74 | Canonical tool schema definitions and format converters. |

## `core.usage`

Logging and aggregation of LLM usage and costs.

| Module | Lines | First line of docstring |
|---|---:|---|
| `core.usage` | 1 | Token usage accounting and per-Anima token budgets. |
| `core.usage.token_budget` | 73 | — |
| `core.usage.token_usage` | 605 | — |

## `core.voice`

Voice input/output and voice dialogue.

| Module | Lines | docstring first line |
|---|---:|---|
| `core.voice` | 7 | Voice chat subsystem — STT, TTS, and session orchestration. |
| `core.voice.audio_codec` | 183 | — |
| `core.voice.emotion_style` | 141 | — |
| `core.voice.front` | 400 | Voice front lane — lightweight speech-first chat path via a local LLM. |
| `core.voice.front_conversation` | 707 | Transport-agnostic front-lane conversation and delegation handling. |
| `core.voice.meeting` | 1059 | — |
| `core.voice.meeting_speakers` | 237 | — |
| `core.voice.sentence_splitter` | 92 | Japanese-aware sentence splitting for streaming TTS. |
| `core.voice.session` | 2244 | Voice session — STT -> Chat -> TTS orchestration. |
| `core.voice.session_factory` | 68 | — |
| `core.voice.speech_text` | 338 | — |
| `core.voice.stt` | 145 | Voice STT — in-memory PCM transcription via faster-whisper. |
| `core.voice.stt_elevenlabs` | 142 | — |
| `core.voice.stt_stream` | 300 | Streaming STT — rolling buffer + LocalAgreement-2 prefix commitment. |
| `core.voice.transport` | 21 | Transport protocol for voice-session output. |
| `core.voice.tts_base` | 63 | TTS abstract base — provider interface and config. |
| `core.voice.tts_elevenlabs` | 172 | ElevenLabs TTS provider — REST API streaming. |
| `core.voice.tts_factory` | 49 | TTS provider factory. |
| `core.voice.tts_gemini` | 220 | Gemini TTS provider — Gemini API ``streamGenerateContent`` (SSE streaming). |
| `core.voice.tts_irodori` | 79 | Irodori-TTS provider — HTTP API. |
| `core.voice.tts_sbv2` | 112 | Style-BERT-VITS2 / AivisSpeech TTS provider. |
| `core.voice.tts_silero` | 132 | Silero TTS provider for AnimaWorks. |
| `core.voice.tts_voicevox` | 110 | VOICEVOX TTS provider — Engine HTTP API. |
| `core.voice.turn_detector` | 398 | — |
| `core.voice.voice_config` | 76 | — |

## `server`

—

| Module | Lines | docstring first line |
|---|---:|---|
| `server` | 7 | — |
| `server.app` | 1649 | — |
| `server.board_hooks` | 168 | — |
| `server.enclave_delivery` | 327 | Collect completed enclave ask jobs and deliver them to host inboxes. |
| `server.events` | 56 | — |
| `server.internal_auth` | 232 | — |
| `server.localhost` | 86 | — |
| `server.loop_watchdog` | 102 | Report event loop stalls in the log, with the stack that caused them. |
| `server.reload_manager` | 115 | — |
| `server.stream_registry` | 489 | — |
| `server.websocket` | 165 | — |

## `server.gateways`

—

| Module | Lines | docstring 1st line |
|---|---:|---|
| `server.gateways` | 1 | Inbound chat/meeting gateways (Slack, Discord, Zoom, GitHub) run by the server. |
| `server.gateways.discord_channel_sync` | 278 | — |
| `server.gateways.discord_gateway` | 753 | — |
| `server.gateways.github_gateway` | 534 | — |
| `server.gateways.slack_channel_sync` | 515 | — |
| `server.gateways.slack_interactive` | 239 | — |
| `server.gateways.slack_socket` | 1243 | — |
| `server.gateways.zoom_gateway` | 700 | — |

## `server.routes`

—

| Module | Lines | docstring first line |
|---|---:|---|
| `server.routes` | 67 | — |
| `server.routes.animas` | 1299 | — |
| `server.routes.approve` | 89 | — |
| `server.routes.assets` | 1738 | — |
| `server.routes.attachment_preview` | 741 | — |
| `server.routes.auth` | 147 | — |
| `server.routes.channels` | 971 | — |
| `server.routes.chat` | 496 | — |
| `server.routes.chat_chunk_handler` | 265 | — |
| `server.routes.chat_emotion` | 8 | — |
| `server.routes.chat_files` | 99 | — |
| `server.routes.chat_images` | 80 | — |
| `server.routes.chat_models` | 60 | — |
| `server.routes.chat_producer` | 364 | — |
| `server.routes.chat_resume` | 114 | — |
| `server.routes.chat_ui_state` | 101 | — |
| `server.routes.chat_ws_effects` | 55 | — |
| `server.routes.config_routes` | 450 | — |
| `server.routes.external_tasks` | 261 | — |
| `server.routes.hub` | 102 | — |
| `server.routes.internal` | 1676 | — |
| `server.routes.logs_routes` | 217 | — |
| `server.routes.media_proxy` | 186 | — |
| `server.routes.memory_routes` | 532 | — |
| `server.routes.phone` | 419 | — |
| `server.routes.phone_stream` | 258 | — |
| `server.routes.sessions` | 951 | — |
| `server.routes.setup` | 604 | — |
| `server.routes.skills` | 132 | — |
| `server.routes.system` | 1217 | — |
| `server.routes.taskboard` | 237 | — |
| `server.routes.timeline` | 249 | — |
| `server.routes.usage_routes` | 844 | — |
| `server.routes.users` | 299 | — |
| `server.routes.vault_routes` | 536 | — |
| `server.routes.voice` | 334 | Voice chat WebSocket endpoint; per-Anima status.json settings use shared helpers. |
| `server.routes.webhooks` | 519 | — |
| `server.routes.websocket_route` | 50 | — |

## `server.services`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `server.services` | 5 | Server application services. |
| `server.services.anima_admin` | 7 | — |

## `server.supervisor`

—

| Module | Lines | First line of docstring |
|---|---:|---|
| `server.supervisor` | 23 | Server-level supervision APIs for managing Anima processes. |
| `server.supervisor._manager_protocols（非公開）` | 85 | Structural host protocols for the compositional mixins. |
| `server.supervisor._mgr_health（非公開）` | 470 | Health check mixin for ProcessSupervisor. |
| `server.supervisor._mgr_rag_repair（非公開）` | 278 | Supervised RAG repair mixin for ProcessSupervisor. |
| `server.supervisor._mgr_reconcile（非公開）` | 335 | Reconciliation mixin for ProcessSupervisor. |
| `server.supervisor._mgr_scheduler（非公開）` | 1310 | System scheduler mixin for ProcessSupervisor. |
| `server.supervisor.activity_schedule` | 100 | — |
| `server.supervisor.auto_updater` | 198 | — |
| `server.supervisor.manager` | 1308 | Process Supervisor - Manages lifecycle of Anima child processes. |
| `server.supervisor.process_handle` | 772 | Process handle for managing child Anima processes. |
| `server.supervisor.restart_state` | 169 | Unified restart state machine for ProcessSupervisor. |
