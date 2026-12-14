<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/reference/api.md -->
<!-- i18n: source-sha256=9705e0f357b841ace75c4ac597a60b41a3f94350b0b4f5d1739f4b69531e0ea6 generated=2026-12-14 engine=codex model=gpt-6 translator=2 -->

# API Reference

Generated from FastAPI’s OpenAPI definitions, WebSocket, and handwritten routes in `server/app.py`.


## `server/app.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| GET | `/` | None | — | `server/app.py:_serve_index` |
| GET | `/_v/{version}/{path:path}` | None | — | `server/app.py:_serve_versioned_static` |
| GET | `/api/workspace/pixel/assets/{path:path}` | Session required unless local_trust or localhost trust applies | — | `server/app.py:_pixel_workspace_asset` |
| GET | `/api/workspace/pixel/scene` | Session required unless local_trust or localhost trust applies | — | `server/app.py:_pixel_workspace_scene` |
| GET | `/battle` | None | — | `server/app.py:_serve_battle_index` |
| GET | `/battle/` | None | — | `server/app.py:_serve_battle_index` |
| GET | `/health` | Exempt | — | `server/app.py:_health` |
| GET | `/setup` | None | — | `server/app.py:_serve_setup_index` |
| GET | `/setup/` | None | — | `server/app.py:_serve_setup_index` |
| GET | `/startup-status` | None | — | `server/app.py:_startup_status` |
| GET | `/workspace` | None | — | `server/app.py:_serve_workspace_index` |
| GET | `/workspace/` | None | — | `server/app.py:_serve_workspace_index` |
| GET | `/workspace/pixel` | None | — | `server/app.py:_redirect_pixel_workspace` |
| GET | `/workspace/pixel/` | None | — | `server/app.py:_serve_pixel_workspace_index` |

## `server/routes/animas.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| GET | `/api/animas` | Session required unless local_trust or localhost trust applies | List available Animas. | `server/routes/animas.py:list_animas` |
| POST | `/api/animas/reload-all` | Session required unless local_trust or localhost trust applies | Hot-reload ModelConfig for all running animas. | `server/routes/animas.py:reload_all_anima_configs` |
| DELETE | `/api/animas/{name}` | Session required unless local_trust or localhost trust applies | Stop and delete an anima entirely (process + files). | `server/routes/animas.py:delete_anima` |
| GET | `/api/animas/{name}` | Session required unless local_trust or localhost trust applies | — | `server/routes/animas.py:get_anima_detail` |
| GET | `/api/animas/{name}/aliases` | Session required unless local_trust or localhost trust applies | Return aliases for an anima from config.json. | `server/routes/animas.py:get_anima_aliases` |
| PUT | `/api/animas/{name}/aliases` | Session required unless local_trust or localhost trust applies | Update aliases for an anima in config.json. | `server/routes/animas.py:update_anima_aliases` |
| PUT | `/api/animas/{name}/background-model` | Session required unless local_trust or localhost trust applies | Update heartbeat/cron model settings in root-owned status.json. | `server/routes/animas.py:update_anima_background_model` |
| GET | `/api/animas/{name}/background-tasks` | Session required unless local_trust or localhost trust applies | List background tasks for an anima (reads from state dir). | `server/routes/animas.py:list_background_tasks` |
| GET | `/api/animas/{name}/background-tasks/{task_id}` | Session required unless local_trust or localhost trust applies | Get a specific background task by ID. | `server/routes/animas.py:get_background_task` |
| POST | `/api/animas/{name}/bootstrap/repair` | Session required unless local_trust or localhost trust applies | Recover an Anima whose first-run setup stopped in needs_repair. | `server/routes/animas.py:repair_anima_bootstrap` |
| GET | `/api/animas/{name}/config` | Session required unless local_trust or localhost trust applies | Return resolved model configuration for an anima. | `server/routes/animas.py:get_anima_config` |
| GET | `/api/animas/{name}/cron` | Session required unless local_trust or localhost trust applies | Return the raw cron.md content for an anima. | `server/routes/animas.py:get_anima_cron` |
| POST | `/api/animas/{name}/disable` | Session required unless local_trust or localhost trust applies | Disable an Anima (set status.json to enabled: false and stop process). | `server/routes/animas.py:disable_anima` |
| POST | `/api/animas/{name}/enable` | Session required unless local_trust or localhost trust applies | Enable an Anima (set status.json to enabled: true). | `server/routes/animas.py:enable_anima` |
| GET | `/api/animas/{name}/heartbeat` | Session required unless local_trust or localhost trust applies | Return the raw HEARTBEAT.md content for an anima. | `server/routes/animas.py:get_anima_heartbeat` |
| PUT | `/api/animas/{name}/identity` | Session required unless local_trust or localhost trust applies | Update the IDENTITY.md content for an anima. | `server/routes/animas.py:update_anima_identity` |
| PUT | `/api/animas/{name}/injection` | Session required unless local_trust or localhost trust applies | Update the AGENTS.md content for an anima. | `server/routes/animas.py:update_anima_injection` |
| POST | `/api/animas/{name}/interactions/{callback_id}/resolve` | Session required unless local_trust or localhost trust applies | Resolve an interactive call_human request from the main chat UI. | `server/routes/animas.py:resolve_interaction` |
| POST | `/api/animas/{name}/interrupt` | Session required unless local_trust or localhost trust applies | Interrupt the current LLM session without stopping the process. | `server/routes/animas.py:interrupt_anima` |
| PUT | `/api/animas/{name}/model` | Session required unless local_trust or localhost trust applies | Update the model setting in status.json for an anima. | `server/routes/animas.py:update_anima_model` |
| GET | `/api/animas/{name}/permissions` | Session required unless local_trust or localhost trust applies | Return permissions.json for an anima. | `server/routes/animas.py:get_anima_permissions` |
| PUT | `/api/animas/{name}/permissions` | Session required unless local_trust or localhost trust applies | Update permissions.json for an anima. | `server/routes/animas.py:update_anima_permissions` |
| POST | `/api/animas/{name}/reload` | Session required unless local_trust or localhost trust applies | Hot-reload ModelConfig from status.json without process restart. | `server/routes/animas.py:reload_anima_config` |
| POST | `/api/animas/{name}/rename` | Session required unless local_trust or localhost trust applies | Rename an Anima on root so the CLI never moves owned settings itself. | `server/routes/animas.py:rename_anima` |
| POST | `/api/animas/{name}/restart` | Session required unless local_trust or localhost trust applies | Restart a specific anima process. | `server/routes/animas.py:restart_anima` |
| PUT | `/api/animas/{name}/role` | Session required unless local_trust or localhost trust applies | Update role settings and role permission template through root writers. | `server/routes/animas.py:update_anima_role` |
| POST | `/api/animas/{name}/start` | Session required unless local_trust or localhost trust applies | Start a stopped anima process. | `server/routes/animas.py:start_anima` |
| GET | `/api/animas/{name}/state` | Session required unless local_trust or localhost trust applies | Read only the current-state document for the chat information pane. | `server/routes/animas.py:get_anima_state` |
| POST | `/api/animas/{name}/stop` | Session required unless local_trust or localhost trust applies | Stop a specific anima process. | `server/routes/animas.py:stop_anima` |
| GET | `/api/animas/{name}/summary` | Session required unless local_trust or localhost trust applies | Return only the small set of Anima fields needed by chat selection. | `server/routes/animas.py:get_anima_summary` |
| POST | `/api/animas/{name}/trigger` | Session required unless local_trust or localhost trust applies | — | `server/routes/animas.py:trigger_heartbeat` |
| GET | `/api/org/chart` | Session required unless local_trust or localhost trust applies | Return the organisation chart as a tree-structured JSON. | `server/routes/animas.py:get_org_chart` |

## `server/routes/approve.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| GET | `/api/approve/{callback_id}` | Exempt | Serve the approval page for a given callback_id. | `server/routes/approve.py:get_approval_page` |
| POST | `/api/approve/{callback_id}` | Exempt | Process an approval decision from the web page. | `server/routes/approve.py:submit_approval` |

## `server/routes/assets.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| GET | `/api/animas/{name}/assets` | Session required unless local_trust or localhost trust applies | List available assets for an anima. | `server/routes/assets.py:list_assets` |
| GET | `/api/animas/{name}/assets/face/{emotion}` | Session required unless local_trust or localhost trust applies | Serve a cached square crop of an Anima's bustup expression. | `server/routes/assets.py:get_face_asset` |
| POST | `/api/animas/{name}/assets/generate` | Session required unless local_trust or localhost trust applies | Trigger character asset generation pipeline. | `server/routes/assets.py:generate_assets` |
| POST | `/api/animas/{name}/assets/generate-expression` | Session required unless local_trust or localhost trust applies | Generate a specific bustup expression variant on demand. | `server/routes/assets.py:generate_expression_on_demand` |
| GET | `/api/animas/{name}/assets/metadata` | Session required unless local_trust or localhost trust applies | Return structured metadata about a anima's available assets. | `server/routes/assets.py:get_asset_metadata` |
| POST | `/api/animas/{name}/assets/regenerate-step` | Session required unless local_trust or localhost trust applies | Regenerate one pipeline step (fullbody, bustup, icon, chibi, pixel, 3d, rigging, animations). | `server/routes/assets.py:regenerate_asset_step` |
| POST | `/api/animas/{name}/assets/remake-confirm` | Session required unless local_trust or localhost trust applies | Accept the preview and cascade-rebuild all remaining assets. | `server/routes/assets.py:remake_confirm` |
| DELETE | `/api/animas/{name}/assets/remake-preview` | Session required unless local_trust or localhost trust applies | Cancel a remake preview by restoring from the most recent backup. | `server/routes/assets.py:cancel_remake_preview` |
| GET | `/api/animas/{name}/assets/remake-preview` | Session required unless local_trust or localhost trust applies | List generated preview files. | `server/routes/assets.py:list_remake_previews` |
| POST | `/api/animas/{name}/assets/remake-preview` | Session required unless local_trust or localhost trust applies | Generate a fullbody preview, optionally using Vibe Transfer. | `server/routes/assets.py:remake_preview` |
| POST | `/api/animas/{name}/assets/upload-fullbody` | Session required unless local_trust or localhost trust applies | Upload a PNG/JPEG to overwrite the anima's full-body reference image. | `server/routes/assets.py:upload_fullbody_asset` |
| GET | `/api/animas/{name}/assets/{filename}` | Session required unless local_trust or localhost trust applies | Serve a static asset file from a anima's assets directory. | `server/routes/assets.py:get_asset` |
| HEAD | `/api/animas/{name}/assets/{filename}` | Session required unless local_trust or localhost trust applies | Serve a static asset file from a anima's assets directory. | `server/routes/assets.py:get_asset` |
| GET | `/api/animas/{name}/attachments/{filename}` | Session required unless local_trust or localhost trust applies | Serve a user-uploaded attachment from a anima's attachments directory. | `server/routes/assets.py:get_attachment` |
| HEAD | `/api/animas/{name}/attachments/{filename}` | Session required unless local_trust or localhost trust applies | Serve a user-uploaded attachment from a anima's attachments directory. | `server/routes/assets.py:get_attachment` |
| GET | `/api/animas/{name}/attachments/{filename}/preview` | Session required unless local_trust or localhost trust applies | Return a structure-only JSON preview of a chat attachment. | `server/routes/assets.py:get_attachment_preview` |
| GET | `/api/media/proxy` | Session required unless local_trust or localhost trust applies | — | `server/routes/assets.py:media_proxy` |

## `server/routes/auth.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| POST | `/api/auth/login` | Exempt | Verify credentials and start a session. | `server/routes/auth.py:login` |
| POST | `/api/auth/logout` | Session required unless local_trust or localhost trust applies | — | `server/routes/auth.py:logout` |
| GET | `/api/auth/me` | Session required unless local_trust or localhost trust applies | — | `server/routes/auth.py:me` |

## `server/routes/channels.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| GET | `/api/channels` | Session required unless local_trust or localhost trust applies | List all shared channels with metadata including ACL info. | `server/routes/channels.py:list_channels` |
| GET | `/api/channels/{name}` | Session required unless local_trust or localhost trust applies | Get messages from a specific channel. | `server/routes/channels.py:get_channel_messages` |
| POST | `/api/channels/{name}` | Session required unless local_trust or localhost trust applies | Post a message to a channel (human-originated). | `server/routes/channels.py:post_to_channel` |
| GET | `/api/channels/{name}/info` | Session required unless local_trust or localhost trust applies | Return the informational panel for one Board channel. | `server/routes/channels.py:get_channel_info` |
| GET | `/api/channels/{name}/mentions/{anima}` | Session required unless local_trust or localhost trust applies | Get messages mentioning a specific anima in a channel. | `server/routes/channels.py:get_channel_mentions` |
| POST | `/api/channels/{name}/read` | Session required unless local_trust or localhost trust applies | Advance the requesting human's stored read position in one channel. | `server/routes/channels.py:mark_channel_read` |
| GET | `/api/channels/{name}/reads` | Session required unless local_trust or localhost trust applies | Return the stored read positions for one Board channel. | `server/routes/channels.py:get_channel_reads` |
| PUT | `/api/channels/{name}/settings` | Session required unless local_trust or localhost trust applies | Update a Board's description, visibility, and members (owner/admin only). | `server/routes/channels.py:update_channel_settings` |
| GET | `/api/dm` | Session required unless local_trust or localhost trust applies | List all DM conversation pairs with metadata. | `server/routes/channels.py:list_dm_pairs` |
| GET | `/api/dm/{pair}` | Session required unless local_trust or localhost trust applies | Get DM history for a specific pair. | `server/routes/channels.py:get_dm_history` |
| GET | `/api/flows` | Session required unless local_trust or localhost trust applies | Return Board/DM calls and their summary for the flow view. | `server/routes/channels.py:list_flows` |

## `server/routes/chat.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| POST | `/api/animas/{name}/chat` | Session required unless local_trust or localhost trust applies | — | `server/routes/chat.py:chat` |
| POST | `/api/animas/{name}/chat/compact` | Session required unless local_trust or localhost trust applies | Manually compact a chat thread's context on demand. | `server/routes/chat.py:compact_session` |
| POST | `/api/animas/{name}/chat/stream` | Session required unless local_trust or localhost trust applies | Stream chat response via SSE over IPC. | `server/routes/chat.py:chat_stream` |
| POST | `/api/animas/{name}/greet` | Session required unless local_trust or localhost trust applies | Generate a greeting when user clicks the character. | `server/routes/chat.py:greet` |
| GET | `/api/animas/{name}/stream/active` | Session required unless local_trust or localhost trust applies | Return the active (or most recent) stream for an anima. | `server/routes/chat.py:get_active_stream` |
| GET | `/api/animas/{name}/stream/{response_id}/progress` | Session required unless local_trust or localhost trust applies | Return progress of a specific stream. | `server/routes/chat.py:get_stream_progress` |

## `server/routes/chat_ui_state.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| GET | `/api/chat/ui-state` | Session required unless local_trust or localhost trust applies | Get persisted dashboard chat UI state for current user. | `server/routes/chat_ui_state.py:get_chat_ui_state` |
| PUT | `/api/chat/ui-state` | Session required unless local_trust or localhost trust applies | Persist dashboard chat UI state for current user. | `server/routes/chat_ui_state.py:put_chat_ui_state` |

## `server/routes/config_routes.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| GET | `/api/discord/channel-members` | Session required unless local_trust or localhost trust applies | Return all Discord channel membership mappings. | `server/routes/config_routes.py:get_discord_channel_members` |
| PUT | `/api/discord/channel-members/{channel_id}` | Session required unless local_trust or localhost trust applies | Update Anima members for a Discord channel. | `server/routes/config_routes.py:put_discord_channel_members` |
| GET | `/api/discord/channels` | Session required unless local_trust or localhost trust applies | List Discord guild channels with membership info. | `server/routes/config_routes.py:get_discord_channels` |
| GET | `/api/settings/anthropic-auth` | Session required unless local_trust or localhost trust applies | Return current Anthropic auth mode and runtime availability. | `server/routes/config_routes.py:get_anthropic_auth` |
| PUT | `/api/settings/anthropic-auth` | Session required unless local_trust or localhost trust applies | Persist Anthropic auth mode in config.json for the settings UI. | `server/routes/config_routes.py:update_anthropic_auth` |
| GET | `/api/settings/openai-auth` | Session required unless local_trust or localhost trust applies | Return current OpenAI auth mode and runtime availability. | `server/routes/config_routes.py:get_openai_auth` |
| PUT | `/api/settings/openai-auth` | Session required unless local_trust or localhost trust applies | Persist OpenAI auth mode in config.json for the settings UI. | `server/routes/config_routes.py:update_openai_auth` |
| GET | `/api/system/available-models` | Session required unless local_trust or localhost trust applies | Return all available models (cloud + local) for UI dropdowns. | `server/routes/config_routes.py:get_available_models` |
| GET | `/api/system/available-tools` | Session required unless local_trust or localhost trust applies | Return available external tool module names (minus disabled services). | `server/routes/config_routes.py:get_available_tools` |
| GET | `/api/system/config` | Session required unless local_trust or localhost trust applies | Read and return the AnimaWorks config with masked secrets. | `server/routes/config_routes.py:get_config` |
| PUT | `/api/system/config/value` | Session required unless local_trust or localhost trust applies | Apply one validated CLI config-set operation through the root server. | `server/routes/config_routes.py:update_config_value` |
| PUT | `/api/system/config/wizard` | Session required unless local_trust or localhost trust applies | Apply the interactive CLI wizard changes on the root server. | `server/routes/config_routes.py:save_config_wizard` |

## `server/routes/external_tasks.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| GET | `/api/external-tasks` | Session required unless local_trust or localhost trust applies | Get external tasks for the widget from the snapshot store. | `server/routes/external_tasks.py:get_external_tasks` |

## `server/routes/hub.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| GET | `/api/hub/info` | Session required unless local_trust or localhost trust applies | — | `server/routes/hub.py:hub_info` |
| GET | `/api/hub/members` | Session required unless local_trust or localhost trust applies | — | `server/routes/hub.py:list_hub_members` |
| GET | `/api/hub/members/{member_id}/avatar` | Session required unless local_trust or localhost trust applies | — | `server/routes/hub.py:hub_member_avatar` |

## `server/routes/internal.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| POST | `/api/internal/anima/create` | Internal | Create an anima outside sandbox EROFS constraints. | `server/routes/internal.py:internal_anima_create` |
| POST | `/api/internal/animas/{target}/control` | Internal | Persist subordinate control settings after verifying the token owner. | `server/routes/internal.py:internal_anima_control` |
| POST | `/api/internal/animas/{target}/prompt-settings` | Internal | Apply an authorized IDENTITY/SOUL/AGENTS change through the root owner. | `server/routes/internal.py:internal_update_anima_prompt_setting` |
| POST | `/api/internal/call-human/confirm` | Internal | Check the CLI ``call_human`` confirmation key; keys live in server memory only. | `server/routes/internal.py:internal_call_human_confirm` |
| POST | `/api/internal/company/assign` | Internal | Apply CLI company assignments through the root-owned status writer. | `server/routes/internal.py:internal_company_assign` |
| GET | `/api/internal/company/boundary` | Internal | Resolve company membership on the host for sandboxed handlers. | `server/routes/internal.py:internal_company_boundary` |
| POST | `/api/internal/company/split` | Internal | Run a CLI company split on root when it mutates status/settings. | `server/routes/internal.py:internal_company_split` |
| POST | `/api/internal/delegate-task` | Internal | Persist a delegated task outside sandbox EROFS constraints. | `server/routes/internal.py:internal_delegate_task` |
| POST | `/api/internal/embed` | Internal | Centralized embedding inference for child processes. | `server/routes/internal.py:internal_embed` |
| POST | `/api/internal/interaction/create` | Internal | — | `server/routes/internal.py:internal_interaction_create` |
| POST | `/api/internal/interaction/message-ts` | Internal | — | `server/routes/internal.py:internal_interaction_message_ts` |
| POST | `/api/internal/message-sent` | Internal | Notify the server that a message was sent via CLI. | `server/routes/internal.py:internal_message_sent` |
| POST | `/api/internal/notification-mapping` | Internal | — | `server/routes/internal.py:internal_notification_mapping` |
| POST | `/api/internal/notify-web` | Internal | Push a call_human notification into connected Web UI clients. | `server/routes/internal.py:internal_notify_web` |
| POST | `/api/internal/phone/alert` | Internal | Start an urgent phone alert for the configured Anima. | `server/routes/internal.py:internal_phone_alert` |
| POST | `/api/internal/post-channel` | Internal | Post to a shared channel through the centralized Board writer. | `server/routes/internal.py:internal_post_channel` |
| POST | `/api/internal/rerank` | Internal | Centralized cross-encoder reranking for child processes. | `server/routes/internal.py:internal_rerank` |
| POST | `/api/internal/send-message` | Internal | Persist a DM outside sandbox EROFS constraints. | `server/routes/internal.py:internal_send_message` |
| POST | `/api/internal/settings/anima-icon-template` | Internal | Persist icon-template defaults on behalf of an authenticated worker. | `server/routes/internal.py:internal_persist_anima_icon_template` |
| POST | `/api/internal/submit-tasks` | Internal | Publish a complete batch on the host; no sandbox DB grant is needed. | `server/routes/internal.py:internal_submit_tasks` |
| POST | `/api/internal/task-board-action` | Internal | Run a lease-guarded task board write for a sandboxed anima CLI. | `server/routes/internal.py:internal_task_board_action` |
| GET | `/api/internal/tasks` | Internal | Read a task snapshot for workers without direct database access. | `server/routes/internal.py:internal_tasks` |
| POST | `/api/internal/update-task` | Internal | Persist a task update outside sandbox EROFS constraints. | `server/routes/internal.py:internal_update_task` |
| POST | `/api/internal/vector/count` | Internal | — | `server/routes/internal.py:vector_count` |
| POST | `/api/internal/vector/create-collection` | Internal | — | `server/routes/internal.py:vector_create_collection` |
| POST | `/api/internal/vector/delete-collection` | Internal | — | `server/routes/internal.py:vector_delete_collection` |
| POST | `/api/internal/vector/delete-documents` | Internal | — | `server/routes/internal.py:vector_delete_documents` |
| POST | `/api/internal/vector/get-all` | Internal | — | `server/routes/internal.py:vector_get_all` |
| POST | `/api/internal/vector/get-by-ids` | Internal | — | `server/routes/internal.py:vector_get_by_ids` |
| POST | `/api/internal/vector/get-by-metadata` | Internal | — | `server/routes/internal.py:vector_get_by_metadata` |
| POST | `/api/internal/vector/list-collections` | Internal | — | `server/routes/internal.py:vector_list_collections` |
| POST | `/api/internal/vector/query` | Internal | Run vector search for internal services. | `server/routes/internal.py:vector_query` |
| POST | `/api/internal/vector/update-metadata` | Internal | — | `server/routes/internal.py:vector_update_metadata` |
| POST | `/api/internal/vector/upsert` | Internal | — | `server/routes/internal.py:vector_upsert` |
| POST | `/api/internal/voice/meeting-board` | Internal | Put Markdown on the board the calling Anima's meeting sees through screen sharing ("" takes it down). | `server/routes/internal.py:internal_meeting_board` |
| POST | `/api/internal/voice/meeting-chat` | Internal | Write in the chat of the meeting the calling Anima attends (through its meeting bridge page). | `server/routes/internal.py:internal_meeting_chat` |
| POST | `/api/internal/voice/meeting-leave` | Internal | Leave the meeting the calling Anima attends, once its voice has finished (through its bridge page). | `server/routes/internal.py:internal_meeting_leave` |
| POST | `/api/internal/workspace/grant` | Internal | Apply a human-origin workspace grant through root-owned writers. | `server/routes/internal.py:internal_workspace_grant` |
| GET | `/api/messages/{message_id}` | Session required unless local_trust or localhost trust applies | Return the full JSON of a stored message by its ID. | `server/routes/internal.py:get_message` |

## `server/routes/logs_routes.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| GET | `/api/system/logs` | Session required unless local_trust or localhost trust applies | List available log files. | `server/routes/logs_routes.py:list_logs` |
| GET | `/api/system/logs/file/read` | Session required unless local_trust or localhost trust applies | Read log file by basename or relative path from list endpoint. | `server/routes/logs_routes.py:read_log_by_ref` |
| GET | `/api/system/logs/stream` | Session required unless local_trust or localhost trust applies | SSE endpoint for real-time log streaming (tail -f style). | `server/routes/logs_routes.py:stream_logs` |
| GET | `/api/system/logs/{filename}` | Session required unless local_trust or localhost trust applies | Read log file content with pagination. | `server/routes/logs_routes.py:read_log` |

## `server/routes/memory_routes.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| DELETE | `/api/animas/{name}/conversation` | Session required unless local_trust or localhost trust applies | Clear conversation history for a fresh start. | `server/routes/memory_routes.py:clear_conversation` |
| GET | `/api/animas/{name}/conversation` | Session required unless local_trust or localhost trust applies | View current conversation state. | `server/routes/memory_routes.py:get_conversation` |
| POST | `/api/animas/{name}/conversation/compress` | Session required unless local_trust or localhost trust applies | Manually trigger conversation compression. | `server/routes/memory_routes.py:compress_conversation` |
| GET | `/api/animas/{name}/episodes` | Session required unless local_trust or localhost trust applies | — | `server/routes/memory_routes.py:list_episodes` |
| GET | `/api/animas/{name}/episodes/calendar` | Session required unless local_trust or localhost trust applies | Return lightweight episode availability for every day in a month. | `server/routes/memory_routes.py:episode_calendar` |
| GET | `/api/animas/{name}/episodes/{date}` | Session required unless local_trust or localhost trust applies | — | `server/routes/memory_routes.py:get_episode` |
| GET | `/api/animas/{name}/knowledge` | Session required unless local_trust or localhost trust applies | — | `server/routes/memory_routes.py:list_knowledge` |
| GET | `/api/animas/{name}/knowledge/{topic}` | Session required unless local_trust or localhost trust applies | — | `server/routes/memory_routes.py:get_knowledge` |
| GET | `/api/animas/{name}/memory/connections` | Session required unless local_trust or localhost trust applies | Return entity connections extracted from active facts. | `server/routes/memory_routes.py:memory_connections` |
| GET | `/api/animas/{name}/memory/connections/entity` | Session required unless local_trust or localhost trust applies | Return facts and related memory files for a single entity. | `server/routes/memory_routes.py:memory_connection_entity` |
| GET | `/api/animas/{name}/memory/graph` | Session required unless local_trust or localhost trust applies | Return the explicit-link memory graph for UI display. | `server/routes/memory_routes.py:memory_graph` |
| GET | `/api/animas/{name}/memory/stats` | Session required unless local_trust or localhost trust applies | Return memory storage statistics for an anima. | `server/routes/memory_routes.py:memory_stats` |
| GET | `/api/animas/{name}/procedures` | Session required unless local_trust or localhost trust applies | — | `server/routes/memory_routes.py:list_procedures` |
| GET | `/api/animas/{name}/procedures/{proc}` | Session required unless local_trust or localhost trust applies | — | `server/routes/memory_routes.py:get_procedure` |

## `server/routes/phone.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| GET | `/api/webhooks/twilio/audio/{token}.wav` | Exempt | Serve an unexpired synthesized WAV by its unguessable token. | `server/routes/phone.py:audio` |
| POST | `/api/webhooks/twilio/pin` | Exempt | Validate the PIN and issue a one-use credential for the phone stream. | `server/routes/phone.py:pin` |
| POST | `/api/webhooks/twilio/status` | Exempt | Handle Twilio call status callbacks and release terminal sessions. | `server/routes/phone.py:status` |
| POST | `/api/webhooks/twilio/voice` | Exempt | Handle inbound calls, alert playback, and alert DTMF responses. | `server/routes/phone.py:voice` |

## `server/routes/phone_stream.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| WS | `/api/webhooks/twilio/stream` | Exempt | — | `server/routes/phone_stream.py:phone_media_stream` |

## `server/routes/sessions.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| GET | `/api/animas/{name}/conversation/bg` | Session required unless local_trust or localhost trust applies | Load background activity for one collapsed feed group. | `server/routes/sessions.py:get_conversation_background` |
| POST | `/api/animas/{name}/conversation/calls` | Session required unless local_trust or localhost trust applies | Persist a completed voice call in the Anima's conversation history. | `server/routes/sessions.py:record_voice_call` |
| GET | `/api/animas/{name}/conversation/feed` | Session required unless local_trust or localhost trust applies | Get user-centered chat history with lazy background activity groups. | `server/routes/sessions.py:get_conversation_feed` |
| GET | `/api/animas/{name}/conversation/history` | Session required unless local_trust or localhost trust applies | Get conversation history from activity log. | `server/routes/sessions.py:get_conversation_history` |
| GET | `/api/animas/{name}/conversation/tool-calls` | Session required unless local_trust or localhost trust applies | Get the full, truncated tool-call details for one assistant message. | `server/routes/sessions.py:get_conversation_tool_calls` |
| POST | `/api/animas/{name}/notifications/reply` | Session required unless local_trust or localhost trust applies | Route a reply to a human_notify entry back to its originating Anima. | `server/routes/sessions.py:reply_to_notification` |
| GET | `/api/animas/{name}/sessions` | Session required unless local_trust or localhost trust applies | List all available sessions: active conversation, archives, episodes. | `server/routes/sessions.py:list_sessions` |
| GET | `/api/animas/{name}/sessions/{session_id}` | Session required unless local_trust or localhost trust applies | Get archived session detail. | `server/routes/sessions.py:get_session_detail` |
| GET | `/api/animas/{name}/transcripts/{date}` | Session required unless local_trust or localhost trust applies | Get full conversation transcript for a specific date. | `server/routes/sessions.py:get_transcript` |
| GET | `/api/notifications/awaiting` | Session required unless local_trust or localhost trust applies | List call_human notifications from the last 24 hours that still wait for a reply, per Anima. | `server/routes/sessions.py:list_awaiting_notifications` |

## `server/routes/setup.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| POST | `/api/setup/codex/device-login` | Exempt | Return browser-based device auth instructions for Codex login. | `server/routes/setup.py:start_codex_device_login` |
| POST | `/api/setup/complete` | Exempt | Finalize setup: save config, create anima, mark complete. | `server/routes/setup.py:complete_setup` |
| GET | `/api/setup/detect-locale` | Exempt | Detect locale from Accept-Language header. | `server/routes/setup.py:detect_locale` |
| GET | `/api/setup/environment` | Exempt | Return environment information for the setup wizard. | `server/routes/setup.py:get_environment` |
| POST | `/api/setup/validate-key` | Exempt | Validate an API key by making a small test request. | `server/routes/setup.py:validate_key` |

## `server/routes/skills.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| GET | `/api/animas/{name}/skills` | Session required unless local_trust or localhost trust applies | List visible skills for an anima and mark thread-local active entries. | `server/routes/skills.py:list_skills` |
| GET | `/api/animas/{name}/skills/active` | Session required unless local_trust or localhost trust applies | Return the active skills currently configured for a chat thread. | `server/routes/skills.py:get_active_skills` |
| PUT | `/api/animas/{name}/skills/active` | Session required unless local_trust or localhost trust applies | Replace active skills for a chat thread. | `server/routes/skills.py:update_active_skills` |
| POST | `/api/animas/{name}/skills/trust` | Session required unless local_trust or localhost trust applies | Promote a safe skill to trusted operating guidance. | `server/routes/skills.py:trust_skill` |

## `server/routes/system.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| GET | `/api/activity/group` | Session required unless local_trust or localhost trust applies | Return one complete trigger-based activity group by stable ID. | `server/routes/system.py:get_activity_group` |
| GET | `/api/activity/recent` | Session required unless local_trust or localhost trust applies | Return recent activity events from unified ActivityLogger. | `server/routes/system.py:get_recent_activity` |
| GET | `/api/activity/running-tasks` | Session required unless local_trust or localhost trust applies | Return active TaskExec workers and other busy lanes grouped by Anima. | `server/routes/system.py:get_running_activity_tasks` |
| GET | `/api/settings/activity-level` | Session required unless local_trust or localhost trust applies | Return the current global activity level and schedule. | `server/routes/system.py:get_activity_level` |
| PUT | `/api/settings/activity-level` | Session required unless local_trust or localhost trust applies | Update global activity level and reschedule all heartbeats. | `server/routes/system.py:set_activity_level` |
| PUT | `/api/settings/activity-schedule` | Session required unless local_trust or localhost trust applies | Update the time-based activity schedule (night mode). | `server/routes/system.py:set_activity_schedule` |
| POST | `/api/settings/display-mode` | Session required unless local_trust or localhost trust applies | Update display mode and sync config.image_gen.image_style. | `server/routes/system.py:set_display_mode` |
| GET | `/api/shared/users` | Session required unless local_trust or localhost trust applies | List registered user names from shared/users/. | `server/routes/system.py:list_shared_users` |
| GET | `/api/system/connections` | Session required unless local_trust or localhost trust applies | Return WebSocket and process connection info. | `server/routes/system.py:system_connections` |
| GET | `/api/system/frontend-logs` | Session required unless local_trust or localhost trust applies | Read frontend logs from JSONL files with optional filters. | `server/routes/system.py:view_frontend_logs` |
| POST | `/api/system/frontend-logs` | Session required unless local_trust or localhost trust applies | Receive a batch of frontend log entries and write to daily JSONL. | `server/routes/system.py:receive_frontend_logs` |
| GET | `/api/system/health` | Exempt | Simple health check endpoint. | `server/routes/system.py:health_check` |
| POST | `/api/system/hot-reload/credentials` | Session required unless local_trust or localhost trust applies | Hot-reload credentials and dependent connections. | `server/routes/system.py:hot_reload_credentials` |
| POST | `/api/system/hot-reload/slack` | Session required unless local_trust or localhost trust applies | Hot-reload Slack Socket Mode connections only. | `server/routes/system.py:hot_reload_slack` |
| GET | `/api/system/log-level` | Session required unless local_trust or localhost trust applies | Return the current root log level. | `server/routes/system.py:get_log_level` |
| POST | `/api/system/log-level` | Session required unless local_trust or localhost trust applies | Change the log level at runtime (no restart required). | `server/routes/system.py:set_log_level` |
| POST | `/api/system/reload` | Session required unless local_trust or localhost trust applies | Full sync: add new animas, refresh existing, remove deleted. | `server/routes/system.py:reload_animas` |
| POST | `/api/system/rewrite-runtime-refs` | Session required unless local_trust or localhost trust applies | Synchronize live caches after REWRITE_REFS updates disk state. | `server/routes/system.py:rewrite_runtime_refs` |
| GET | `/api/system/scheduler` | Session required unless local_trust or localhost trust applies | Return scheduler status and job information. | `server/routes/system.py:system_scheduler` |
| GET | `/api/system/status` | Session required unless local_trust or localhost trust applies | — | `server/routes/system.py:system_status` |
| GET | `/api/system/token-budget` | Session required unless local_trust or localhost trust applies | Return current-month token budget status for each Anima. | `server/routes/system.py:get_token_budget` |

## `server/routes/taskboard.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| GET | `/api/task-board` | Session required unless local_trust or localhost trust applies | Return the unified TaskBoard view read straight from the canonical TaskStore. | `server/routes/taskboard.py:list_task_board` |
| GET | `/api/task-board/summary` | Session required unless local_trust or localhost trust applies | Return TaskBoard summary counts for dashboard use. | `server/routes/taskboard.py:get_task_board_summary` |
| POST | `/api/task-board/{anima_name}/{task_id}/cancel` | Session required unless local_trust or localhost trust applies | Explicitly cancel a task, overriding any outstanding lease (human operation). | `server/routes/taskboard.py:cancel_task` |

## `server/routes/timeline.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| GET | `/api/internal/timeline` | Internal | Return the caller company's timeline for the Anima CLI. | `server/routes/timeline.py:internal_timeline` |
| POST | `/api/internal/timeline/add` | Internal | Append a timeline item on behalf of the verified caller. | `server/routes/timeline.py:internal_timeline_add` |
| GET | `/api/timeline` | Session required unless local_trust or localhost trust applies | Return the company timeline newest first, with the caller's read flags. | `server/routes/timeline.py:get_timeline` |
| POST | `/api/timeline/read` | Session required unless local_trust or localhost trust applies | Advance the requesting human's read position in the timeline. | `server/routes/timeline.py:mark_timeline_read` |

## `server/routes/usage_routes.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| GET | `/api/usage` | Session required unless local_trust or localhost trust applies | Return combined Claude + OpenAI + nanoGPT usage data. | `server/routes/usage_routes.py:get_usage` |
| POST | `/api/usage/claude/relogin` | Session required unless local_trust or localhost trust applies | — | `server/routes/usage_routes.py:relogin_claude` |
| POST | `/api/usage/openai/relogin` | Session required unless local_trust or localhost trust applies | — | `server/routes/usage_routes.py:relogin_openai` |

## `server/routes/users.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| GET | `/api/users` | Session required unless local_trust or localhost trust applies | List all users (without password hashes). | `server/routes/users.py:list_users` |
| POST | `/api/users` | Session required unless local_trust or localhost trust applies | Add a new user (owner only). | `server/routes/users.py:add_user` |
| PUT | `/api/users/me/password` | Session required unless local_trust or localhost trust applies | Change (or initially set) the current user's password. | `server/routes/users.py:change_password` |
| DELETE | `/api/users/{username}` | Session required unless local_trust or localhost trust applies | Delete a user (owner only, cannot delete self). | `server/routes/users.py:delete_user` |

## `server/routes/vault_routes.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| POST | `/api/vault/check` | Session required unless local_trust or localhost trust applies | — | `server/routes/vault_routes.py:vault_check` |
| POST | `/api/vault/hub-members/{member_id}/reissue-token` | Session required unless local_trust or localhost trust applies | — | `server/routes/vault_routes.py:vault_reissue_hub_token` |
| POST | `/api/vault/migrate-config` | Session required unless local_trust or localhost trust applies | — | `server/routes/vault_routes.py:vault_migrate_config` |
| GET | `/api/vault/overview` | Session required unless local_trust or localhost trust applies | — | `server/routes/vault_routes.py:vault_overview` |
| PUT | `/api/vault/shared/{key}` | Session required unless local_trust or localhost trust applies | — | `server/routes/vault_routes.py:vault_set_shared` |
| POST | `/api/vault/shared/{key}/delete` | Session required unless local_trust or localhost trust applies | — | `server/routes/vault_routes.py:vault_delete_shared` |
| POST | `/api/vault/shared/{key}/rollback` | Session required unless local_trust or localhost trust applies | — | `server/routes/vault_routes.py:vault_rollback_shared` |
| POST | `/api/vault/sync/apply` | Session required unless local_trust or localhost trust applies | — | `server/routes/vault_routes.py:vault_sync_apply` |
| POST | `/api/vault/sync/plan` | Session required unless local_trust or localhost trust applies | — | `server/routes/vault_routes.py:vault_sync_plan` |

## `server/routes/voice.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| GET | `/api/voice/meeting-profile/{name}` | Session required unless local_trust or localhost trust applies | What the meeting page needs from the Anima's ``meeting.json``: name, wake words, picture. | `server/routes/voice.py:meeting_profile` |
| WS | `/ws/voice/{name}` | Session required unless local_trust or localhost trust applies | Voice conversation WebSocket for a specific Anima. | `server/routes/voice.py:voice_websocket` |

## `server/routes/webhooks.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| POST | `/api/webhooks/chatwork` | Exempt | Handle Chatwork Webhook notifications. | `server/routes/webhooks.py:chatwork_webhook` |
| POST | `/api/webhooks/github` | Exempt | Authenticate and enqueue a GitHub webhook event. | `server/routes/webhooks.py:github_webhook` |
| POST | `/api/webhooks/slack/events` | Exempt | Handle Slack Event Subscriptions. | `server/routes/webhooks.py:slack_events` |
| POST | `/api/webhooks/zoom` | Exempt | Handle Zoom RTMS webhook notifications. | `server/routes/webhooks.py:zoom_webhook` |
| GET | `/api/webhooks/zoom/oauth-callback` | Exempt | Landing page for the Zoom OAuth redirect. | `server/routes/webhooks.py:zoom_oauth_callback` |

## `server/routes/websocket_route.py`

| Method | Path | Authentication | Description | Definition |
|---|---|---|---|---|
| WS | `/ws` | Session required unless local_trust or localhost trust applies | — | `server/routes/websocket_route.py:websocket_endpoint` |
