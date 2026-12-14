<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/reference/api.md -->
<!-- i18n: source-sha256=9705e0f357b841ace75c4ac597a60b41a3f94350b0b4f5d1739f4b69531e0ea6 generated=2026-12-14 engine=codex model=gpt-6 translator=2 -->

# API 참조

FastAPI의 OpenAPI 정의, WebSocket 및 `server/app.py`에 직접 작성된 라우트에서 생성됩니다.


## `server/app.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| GET | `/` | 불필요 | — | `server/app.py:_serve_index` |
| GET | `/_v/{version}/{path:path}` | 불필요 | — | `server/app.py:_serve_versioned_static` |
| GET | `/api/workspace/pixel/assets/{path:path}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/app.py:_pixel_workspace_asset` |
| GET | `/api/workspace/pixel/scene` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/app.py:_pixel_workspace_scene` |
| GET | `/battle` | 불필요 | — | `server/app.py:_serve_battle_index` |
| GET | `/battle/` | 불필요 | — | `server/app.py:_serve_battle_index` |
| GET | `/health` | 제외 대상 | — | `server/app.py:_health` |
| GET | `/setup` | 불필요 | — | `server/app.py:_serve_setup_index` |
| GET | `/setup/` | 불필요 | — | `server/app.py:_serve_setup_index` |
| GET | `/startup-status` | 불필요 | — | `server/app.py:_startup_status` |
| GET | `/workspace` | 불필요 | — | `server/app.py:_serve_workspace_index` |
| GET | `/workspace/` | 불필요 | — | `server/app.py:_serve_workspace_index` |
| GET | `/workspace/pixel` | 불필요 | — | `server/app.py:_redirect_pixel_workspace` |
| GET | `/workspace/pixel/` | 불필요 | — | `server/app.py:_serve_pixel_workspace_index` |

## `server/routes/animas.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| GET | `/api/animas` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | 사용 가능한 Anima 목록을 가져온다. | `server/routes/animas.py:list_animas` |
| POST | `/api/animas/reload-all` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Hot-reload ModelConfig for all running animas. | `server/routes/animas.py:reload_all_anima_configs` |
| DELETE | `/api/animas/{name}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Stop and delete an anima entirely (process + files). | `server/routes/animas.py:delete_anima` |
| GET | `/api/animas/{name}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/animas.py:get_anima_detail` |
| GET | `/api/animas/{name}/aliases` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return aliases for an anima from config.json. | `server/routes/animas.py:get_anima_aliases` |
| PUT | `/api/animas/{name}/aliases` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Update aliases for an anima in config.json. | `server/routes/animas.py:update_anima_aliases` |
| PUT | `/api/animas/{name}/background-model` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Update heartbeat/cron model settings in root-owned status.json. | `server/routes/animas.py:update_anima_background_model` |
| GET | `/api/animas/{name}/background-tasks` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | List background tasks for an anima (reads from state dir). | `server/routes/animas.py:list_background_tasks` |
| GET | `/api/animas/{name}/background-tasks/{task_id}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Get a specific background task by ID. | `server/routes/animas.py:get_background_task` |
| POST | `/api/animas/{name}/bootstrap/repair` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Recover an Anima whose first-run setup stopped in needs_repair. | `server/routes/animas.py:repair_anima_bootstrap` |
| GET | `/api/animas/{name}/config` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return resolved model configuration for an anima. | `server/routes/animas.py:get_anima_config` |
| GET | `/api/animas/{name}/cron` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return the raw cron.md content for an anima. | `server/routes/animas.py:get_anima_cron` |
| POST | `/api/animas/{name}/disable` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Disable an Anima (set status.json to enabled: false and stop process). | `server/routes/animas.py:disable_anima` |
| POST | `/api/animas/{name}/enable` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Enable an Anima (set status.json to enabled: true). | `server/routes/animas.py:enable_anima` |
| GET | `/api/animas/{name}/heartbeat` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return the raw HEARTBEAT.md content for an anima. | `server/routes/animas.py:get_anima_heartbeat` |
| PUT | `/api/animas/{name}/identity` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Update the IDENTITY.md content for an anima. | `server/routes/animas.py:update_anima_identity` |
| PUT | `/api/animas/{name}/injection` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Update the AGENTS.md content for an anima. | `server/routes/animas.py:update_anima_injection` |
| POST | `/api/animas/{name}/interactions/{callback_id}/resolve` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Resolve an interactive call_human request from the main chat UI. | `server/routes/animas.py:resolve_interaction` |
| POST | `/api/animas/{name}/interrupt` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Interrupt the current LLM session without stopping the process. | `server/routes/animas.py:interrupt_anima` |
| PUT | `/api/animas/{name}/model` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Update the model setting in status.json for an anima. | `server/routes/animas.py:update_anima_model` |
| GET | `/api/animas/{name}/permissions` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return permissions.json for an anima. | `server/routes/animas.py:get_anima_permissions` |
| PUT | `/api/animas/{name}/permissions` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Update permissions.json for an anima. | `server/routes/animas.py:update_anima_permissions` |
| POST | `/api/animas/{name}/reload` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Hot-reload ModelConfig from status.json without process restart. | `server/routes/animas.py:reload_anima_config` |
| POST | `/api/animas/{name}/rename` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Rename an Anima on root so the CLI never moves owned settings itself. | `server/routes/animas.py:rename_anima` |
| POST | `/api/animas/{name}/restart` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Restart a specific anima process. | `server/routes/animas.py:restart_anima` |
| PUT | `/api/animas/{name}/role` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Update role settings and role permission template through root writers. | `server/routes/animas.py:update_anima_role` |
| POST | `/api/animas/{name}/start` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Start a stopped anima process. | `server/routes/animas.py:start_anima` |
| GET | `/api/animas/{name}/state` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Read only the current-state document for the chat information pane. | `server/routes/animas.py:get_anima_state` |
| POST | `/api/animas/{name}/stop` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Stop a specific anima process. | `server/routes/animas.py:stop_anima` |
| GET | `/api/animas/{name}/summary` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return only the small set of Anima fields needed by chat selection. | `server/routes/animas.py:get_anima_summary` |
| POST | `/api/animas/{name}/trigger` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/animas.py:trigger_heartbeat` |
| GET | `/api/org/chart` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return the organisation chart as a tree-structured JSON. | `server/routes/animas.py:get_org_chart` |

## `server/routes/approve.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| GET | `/api/approve/{callback_id}` | 제외 대상 | Serve the approval page for a given callback_id. | `server/routes/approve.py:get_approval_page` |
| POST | `/api/approve/{callback_id}` | 제외 대상 | Process an approval decision from the web page. | `server/routes/approve.py:submit_approval` |

## `server/routes/assets.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| GET | `/api/animas/{name}/assets` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | List available assets for an anima. | `server/routes/assets.py:list_assets` |
| GET | `/api/animas/{name}/assets/face/{emotion}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Serve a cached square crop of an Anima's bustup expression. | `server/routes/assets.py:get_face_asset` |
| POST | `/api/animas/{name}/assets/generate` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Trigger character asset generation pipeline. | `server/routes/assets.py:generate_assets` |
| POST | `/api/animas/{name}/assets/generate-expression` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Generate a specific bustup expression variant on demand. | `server/routes/assets.py:generate_expression_on_demand` |
| GET | `/api/animas/{name}/assets/metadata` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return structured metadata about a anima's available assets. | `server/routes/assets.py:get_asset_metadata` |
| POST | `/api/animas/{name}/assets/regenerate-step` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Regenerate one pipeline step (fullbody, bustup, icon, chibi, pixel, 3d, rigging, animations). | `server/routes/assets.py:regenerate_asset_step` |
| POST | `/api/animas/{name}/assets/remake-confirm` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Accept the preview and cascade-rebuild all remaining assets. | `server/routes/assets.py:remake_confirm` |
| DELETE | `/api/animas/{name}/assets/remake-preview` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Cancel a remake preview by restoring from the most recent backup. | `server/routes/assets.py:cancel_remake_preview` |
| GET | `/api/animas/{name}/assets/remake-preview` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | List generated preview files. | `server/routes/assets.py:list_remake_previews` |
| POST | `/api/animas/{name}/assets/remake-preview` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Generate a fullbody preview, optionally using Vibe Transfer. | `server/routes/assets.py:remake_preview` |
| POST | `/api/animas/{name}/assets/upload-fullbody` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Upload a PNG/JPEG to overwrite the anima's full-body reference image. | `server/routes/assets.py:upload_fullbody_asset` |
| GET | `/api/animas/{name}/assets/{filename}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Serve a static asset file from a anima's assets directory. | `server/routes/assets.py:get_asset` |
| HEAD | `/api/animas/{name}/assets/{filename}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Serve a static asset file from a anima's assets directory. | `server/routes/assets.py:get_asset` |
| GET | `/api/animas/{name}/attachments/{filename}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Serve a user-uploaded attachment from a anima's attachments directory. | `server/routes/assets.py:get_attachment` |
| HEAD | `/api/animas/{name}/attachments/{filename}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Serve a user-uploaded attachment from a anima's attachments directory. | `server/routes/assets.py:get_attachment` |
| GET | `/api/animas/{name}/attachments/{filename}/preview` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return a structure-only JSON preview of a chat attachment. | `server/routes/assets.py:get_attachment_preview` |
| GET | `/api/media/proxy` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/assets.py:media_proxy` |

## `server/routes/auth.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| POST | `/api/auth/login` | 제외 대상 | 인증 정보를 확인하고 세션을 시작한다. | `server/routes/auth.py:login` |
| POST | `/api/auth/logout` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/auth.py:logout` |
| GET | `/api/auth/me` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/auth.py:me` |

## `server/routes/channels.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| GET | `/api/channels` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | List all shared channels with metadata including ACL info. | `server/routes/channels.py:list_channels` |
| GET | `/api/channels/{name}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Get messages from a specific channel. | `server/routes/channels.py:get_channel_messages` |
| POST | `/api/channels/{name}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Post a message to a channel (human-originated). | `server/routes/channels.py:post_to_channel` |
| GET | `/api/channels/{name}/info` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return the informational panel for one Board channel. | `server/routes/channels.py:get_channel_info` |
| GET | `/api/channels/{name}/mentions/{anima}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Get messages mentioning a specific anima in a channel. | `server/routes/channels.py:get_channel_mentions` |
| POST | `/api/channels/{name}/read` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Advance the requesting human's stored read position in one channel. | `server/routes/channels.py:mark_channel_read` |
| GET | `/api/channels/{name}/reads` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return the stored read positions for one Board channel. | `server/routes/channels.py:get_channel_reads` |
| PUT | `/api/channels/{name}/settings` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Update a Board's description, visibility, and members (owner/admin only). | `server/routes/channels.py:update_channel_settings` |
| GET | `/api/dm` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | List all DM conversation pairs with metadata. | `server/routes/channels.py:list_dm_pairs` |
| GET | `/api/dm/{pair}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Get DM history for a specific pair. | `server/routes/channels.py:get_dm_history` |
| GET | `/api/flows` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return Board/DM calls and their summary for the flow view. | `server/routes/channels.py:list_flows` |

## `server/routes/chat.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| POST | `/api/animas/{name}/chat` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/chat.py:chat` |
| POST | `/api/animas/{name}/chat/compact` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Manually compact a chat thread's context on demand. | `server/routes/chat.py:compact_session` |
| POST | `/api/animas/{name}/chat/stream` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Stream chat response via SSE over IPC. | `server/routes/chat.py:chat_stream` |
| POST | `/api/animas/{name}/greet` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Generate a greeting when user clicks the character. | `server/routes/chat.py:greet` |
| GET | `/api/animas/{name}/stream/active` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return the active (or most recent) stream for an anima. | `server/routes/chat.py:get_active_stream` |
| GET | `/api/animas/{name}/stream/{response_id}/progress` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return progress of a specific stream. | `server/routes/chat.py:get_stream_progress` |

## `server/routes/chat_ui_state.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| GET | `/api/chat/ui-state` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Get persisted dashboard chat UI state for current user. | `server/routes/chat_ui_state.py:get_chat_ui_state` |
| PUT | `/api/chat/ui-state` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Persist dashboard chat UI state for current user. | `server/routes/chat_ui_state.py:put_chat_ui_state` |

## `server/routes/config_routes.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| GET | `/api/discord/channel-members` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return all Discord channel membership mappings. | `server/routes/config_routes.py:get_discord_channel_members` |
| PUT | `/api/discord/channel-members/{channel_id}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Update Anima members for a Discord channel. | `server/routes/config_routes.py:put_discord_channel_members` |
| GET | `/api/discord/channels` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | List Discord guild channels with membership info. | `server/routes/config_routes.py:get_discord_channels` |
| GET | `/api/settings/anthropic-auth` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return current Anthropic auth mode and runtime availability. | `server/routes/config_routes.py:get_anthropic_auth` |
| PUT | `/api/settings/anthropic-auth` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Persist Anthropic auth mode in config.json for the settings UI. | `server/routes/config_routes.py:update_anthropic_auth` |
| GET | `/api/settings/openai-auth` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return current OpenAI auth mode and runtime availability. | `server/routes/config_routes.py:get_openai_auth` |
| PUT | `/api/settings/openai-auth` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Persist OpenAI auth mode in config.json for the settings UI. | `server/routes/config_routes.py:update_openai_auth` |
| GET | `/api/system/available-models` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return all available models (cloud + local) for UI dropdowns. | `server/routes/config_routes.py:get_available_models` |
| GET | `/api/system/available-tools` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return available external tool module names (minus disabled services). | `server/routes/config_routes.py:get_available_tools` |
| GET | `/api/system/config` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Read and return the AnimaWorks config with masked secrets. | `server/routes/config_routes.py:get_config` |
| PUT | `/api/system/config/value` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Apply one validated CLI config-set operation through the root server. | `server/routes/config_routes.py:update_config_value` |
| PUT | `/api/system/config/wizard` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Apply the interactive CLI wizard changes on the root server. | `server/routes/config_routes.py:save_config_wizard` |

## `server/routes/external_tasks.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| GET | `/api/external-tasks` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Get external tasks for the widget from the snapshot store. | `server/routes/external_tasks.py:get_external_tasks` |

## `server/routes/hub.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| GET | `/api/hub/info` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/hub.py:hub_info` |
| GET | `/api/hub/members` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/hub.py:list_hub_members` |
| GET | `/api/hub/members/{member_id}/avatar` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/hub.py:hub_member_avatar` |

## `server/routes/internal.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| POST | `/api/internal/anima/create` | 내부 | Create an anima outside sandbox EROFS constraints. | `server/routes/internal.py:internal_anima_create` |
| POST | `/api/internal/animas/{target}/control` | 내부 | Persist subordinate control settings after verifying the token owner. | `server/routes/internal.py:internal_anima_control` |
| POST | `/api/internal/animas/{target}/prompt-settings` | 내부 | Apply an authorized IDENTITY/SOUL/AGENTS change through the root owner. | `server/routes/internal.py:internal_update_anima_prompt_setting` |
| POST | `/api/internal/call-human/confirm` | 내부 | Check the CLI ``call_human`` confirmation key; keys live in server memory only. | `server/routes/internal.py:internal_call_human_confirm` |
| POST | `/api/internal/company/assign` | 내부 | Apply CLI company assignments through the root-owned status writer. | `server/routes/internal.py:internal_company_assign` |
| GET | `/api/internal/company/boundary` | 내부 | Resolve company membership on the host for sandboxed handlers. | `server/routes/internal.py:internal_company_boundary` |
| POST | `/api/internal/company/split` | 내부 | Run a CLI company split on root when it mutates status/settings. | `server/routes/internal.py:internal_company_split` |
| POST | `/api/internal/delegate-task` | 내부 | Persist a delegated task outside sandbox EROFS constraints. | `server/routes/internal.py:internal_delegate_task` |
| POST | `/api/internal/embed` | 내부 | Centralized embedding inference for child processes. | `server/routes/internal.py:internal_embed` |
| POST | `/api/internal/interaction/create` | 내부 | — | `server/routes/internal.py:internal_interaction_create` |
| POST | `/api/internal/interaction/message-ts` | 내부 | — | `server/routes/internal.py:internal_interaction_message_ts` |
| POST | `/api/internal/message-sent` | 내부 | Notify the server that a message was sent via CLI. | `server/routes/internal.py:internal_message_sent` |
| POST | `/api/internal/notification-mapping` | 내부 | — | `server/routes/internal.py:internal_notification_mapping` |
| POST | `/api/internal/notify-web` | 내부 | Push a call_human notification into connected Web UI clients. | `server/routes/internal.py:internal_notify_web` |
| POST | `/api/internal/phone/alert` | 내부 | Start an urgent phone alert for the configured Anima. | `server/routes/internal.py:internal_phone_alert` |
| POST | `/api/internal/post-channel` | 내부 | Post to a shared channel through the centralized Board writer. | `server/routes/internal.py:internal_post_channel` |
| POST | `/api/internal/rerank` | 내부 | Centralized cross-encoder reranking for child processes. | `server/routes/internal.py:internal_rerank` |
| POST | `/api/internal/send-message` | 내부 | Persist a DM outside sandbox EROFS constraints. | `server/routes/internal.py:internal_send_message` |
| POST | `/api/internal/settings/anima-icon-template` | 내부 | Persist icon-template defaults on behalf of an authenticated worker. | `server/routes/internal.py:internal_persist_anima_icon_template` |
| POST | `/api/internal/submit-tasks` | 내부 | Publish a complete batch on the host; no sandbox DB grant is needed. | `server/routes/internal.py:internal_submit_tasks` |
| POST | `/api/internal/task-board-action` | 내부 | Run a lease-guarded task board write for a sandboxed anima CLI. | `server/routes/internal.py:internal_task_board_action` |
| GET | `/api/internal/tasks` | 내부 | Read a task snapshot for workers without direct database access. | `server/routes/internal.py:internal_tasks` |
| POST | `/api/internal/update-task` | 내부 | Persist a task update outside sandbox EROFS constraints. | `server/routes/internal.py:internal_update_task` |
| POST | `/api/internal/vector/count` | 내부 | — | `server/routes/internal.py:vector_count` |
| POST | `/api/internal/vector/create-collection` | 내부 | — | `server/routes/internal.py:vector_create_collection` |
| POST | `/api/internal/vector/delete-collection` | 내부 | — | `server/routes/internal.py:vector_delete_collection` |
| POST | `/api/internal/vector/delete-documents` | 내부 | — | `server/routes/internal.py:vector_delete_documents` |
| POST | `/api/internal/vector/get-all` | 내부 | — | `server/routes/internal.py:vector_get_all` |
| POST | `/api/internal/vector/get-by-ids` | 내부 | — | `server/routes/internal.py:vector_get_by_ids` |
| POST | `/api/internal/vector/get-by-metadata` | 내부 | — | `server/routes/internal.py:vector_get_by_metadata` |
| POST | `/api/internal/vector/list-collections` | 내부 | — | `server/routes/internal.py:vector_list_collections` |
| POST | `/api/internal/vector/query` | 내부 | 내부 서비스용 벡터 검색을 실행한다. | `server/routes/internal.py:vector_query` |
| POST | `/api/internal/vector/update-metadata` | 내부 | — | `server/routes/internal.py:vector_update_metadata` |
| POST | `/api/internal/vector/upsert` | 내부 | — | `server/routes/internal.py:vector_upsert` |
| POST | `/api/internal/voice/meeting-board` | 내부 | Put Markdown on the board the calling Anima's meeting sees through screen sharing ("" takes it down). | `server/routes/internal.py:internal_meeting_board` |
| POST | `/api/internal/voice/meeting-chat` | 내부 | Write in the chat of the meeting the calling Anima attends (through its meeting bridge page). | `server/routes/internal.py:internal_meeting_chat` |
| POST | `/api/internal/voice/meeting-leave` | 내부 | Leave the meeting the calling Anima attends, once its voice has finished (through its bridge page). | `server/routes/internal.py:internal_meeting_leave` |
| POST | `/api/internal/workspace/grant` | 내부 | Apply a human-origin workspace grant through root-owned writers. | `server/routes/internal.py:internal_workspace_grant` |
| GET | `/api/messages/{message_id}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return the full JSON of a stored message by its ID. | `server/routes/internal.py:get_message` |

## `server/routes/logs_routes.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| GET | `/api/system/logs` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | List available log files. | `server/routes/logs_routes.py:list_logs` |
| GET | `/api/system/logs/file/read` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Read log file by basename or relative path from list endpoint. | `server/routes/logs_routes.py:read_log_by_ref` |
| GET | `/api/system/logs/stream` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | SSE endpoint for real-time log streaming (tail -f style). | `server/routes/logs_routes.py:stream_logs` |
| GET | `/api/system/logs/{filename}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Read log file content with pagination. | `server/routes/logs_routes.py:read_log` |

## `server/routes/memory_routes.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| DELETE | `/api/animas/{name}/conversation` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Clear conversation history for a fresh start. | `server/routes/memory_routes.py:clear_conversation` |
| GET | `/api/animas/{name}/conversation` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | View current conversation state. | `server/routes/memory_routes.py:get_conversation` |
| POST | `/api/animas/{name}/conversation/compress` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Manually trigger conversation compression. | `server/routes/memory_routes.py:compress_conversation` |
| GET | `/api/animas/{name}/episodes` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/memory_routes.py:list_episodes` |
| GET | `/api/animas/{name}/episodes/calendar` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return lightweight episode availability for every day in a month. | `server/routes/memory_routes.py:episode_calendar` |
| GET | `/api/animas/{name}/episodes/{date}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/memory_routes.py:get_episode` |
| GET | `/api/animas/{name}/knowledge` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/memory_routes.py:list_knowledge` |
| GET | `/api/animas/{name}/knowledge/{topic}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/memory_routes.py:get_knowledge` |
| GET | `/api/animas/{name}/memory/connections` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return entity connections extracted from active facts. | `server/routes/memory_routes.py:memory_connections` |
| GET | `/api/animas/{name}/memory/connections/entity` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return facts and related memory files for a single entity. | `server/routes/memory_routes.py:memory_connection_entity` |
| GET | `/api/animas/{name}/memory/graph` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return the explicit-link memory graph for UI display. | `server/routes/memory_routes.py:memory_graph` |
| GET | `/api/animas/{name}/memory/stats` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return memory storage statistics for an anima. | `server/routes/memory_routes.py:memory_stats` |
| GET | `/api/animas/{name}/procedures` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/memory_routes.py:list_procedures` |
| GET | `/api/animas/{name}/procedures/{proc}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/memory_routes.py:get_procedure` |

## `server/routes/phone.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| GET | `/api/webhooks/twilio/audio/{token}.wav` | 제외 대상 | Serve an unexpired synthesized WAV by its unguessable token. | `server/routes/phone.py:audio` |
| POST | `/api/webhooks/twilio/pin` | 제외 대상 | Validate the PIN and issue a one-use credential for the phone stream. | `server/routes/phone.py:pin` |
| POST | `/api/webhooks/twilio/status` | 제외 대상 | Handle Twilio call status callbacks and release terminal sessions. | `server/routes/phone.py:status` |
| POST | `/api/webhooks/twilio/voice` | 제외 대상 | Handle inbound calls, alert playback, and alert DTMF responses. | `server/routes/phone.py:voice` |

## `server/routes/phone_stream.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| WS | `/api/webhooks/twilio/stream` | 제외 대상 | — | `server/routes/phone_stream.py:phone_media_stream` |

## `server/routes/sessions.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| GET | `/api/animas/{name}/conversation/bg` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Load background activity for one collapsed feed group. | `server/routes/sessions.py:get_conversation_background` |
| POST | `/api/animas/{name}/conversation/calls` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Persist a completed voice call in the Anima's conversation history. | `server/routes/sessions.py:record_voice_call` |
| GET | `/api/animas/{name}/conversation/feed` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Get user-centered chat history with lazy background activity groups. | `server/routes/sessions.py:get_conversation_feed` |
| GET | `/api/animas/{name}/conversation/history` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Get conversation history from activity log. | `server/routes/sessions.py:get_conversation_history` |
| GET | `/api/animas/{name}/conversation/tool-calls` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Get the full, truncated tool-call details for one assistant message. | `server/routes/sessions.py:get_conversation_tool_calls` |
| POST | `/api/animas/{name}/notifications/reply` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Route a reply to a human_notify entry back to its originating Anima. | `server/routes/sessions.py:reply_to_notification` |
| GET | `/api/animas/{name}/sessions` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | List all available sessions: active conversation, archives, episodes. | `server/routes/sessions.py:list_sessions` |
| GET | `/api/animas/{name}/sessions/{session_id}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Get archived session detail. | `server/routes/sessions.py:get_session_detail` |
| GET | `/api/animas/{name}/transcripts/{date}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Get full conversation transcript for a specific date. | `server/routes/sessions.py:get_transcript` |
| GET | `/api/notifications/awaiting` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | List call_human notifications from the last 24 hours that still wait for a reply, per Anima. | `server/routes/sessions.py:list_awaiting_notifications` |

## `server/routes/setup.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| POST | `/api/setup/codex/device-login` | 제외 대상 | Return browser-based device auth instructions for Codex login. | `server/routes/setup.py:start_codex_device_login` |
| POST | `/api/setup/complete` | 제외 대상 | Finalize setup: save config, create anima, mark complete. | `server/routes/setup.py:complete_setup` |
| GET | `/api/setup/detect-locale` | 제외 대상 | Detect locale from Accept-Language header. | `server/routes/setup.py:detect_locale` |
| GET | `/api/setup/environment` | 제외 대상 | Return environment information for the setup wizard. | `server/routes/setup.py:get_environment` |
| POST | `/api/setup/validate-key` | 제외 대상 | Validate an API key by making a small test request. | `server/routes/setup.py:validate_key` |

## `server/routes/skills.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| GET | `/api/animas/{name}/skills` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | List visible skills for an anima and mark thread-local active entries. | `server/routes/skills.py:list_skills` |
| GET | `/api/animas/{name}/skills/active` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return the active skills currently configured for a chat thread. | `server/routes/skills.py:get_active_skills` |
| PUT | `/api/animas/{name}/skills/active` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Replace active skills for a chat thread. | `server/routes/skills.py:update_active_skills` |
| POST | `/api/animas/{name}/skills/trust` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Promote a safe skill to trusted operating guidance. | `server/routes/skills.py:trust_skill` |

## `server/routes/system.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| GET | `/api/activity/group` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return one complete trigger-based activity group by stable ID. | `server/routes/system.py:get_activity_group` |
| GET | `/api/activity/recent` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return recent activity events from unified ActivityLogger. | `server/routes/system.py:get_recent_activity` |
| GET | `/api/activity/running-tasks` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return active TaskExec workers and other busy lanes grouped by Anima. | `server/routes/system.py:get_running_activity_tasks` |
| GET | `/api/settings/activity-level` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return the current global activity level and schedule. | `server/routes/system.py:get_activity_level` |
| PUT | `/api/settings/activity-level` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Update global activity level and reschedule all heartbeats. | `server/routes/system.py:set_activity_level` |
| PUT | `/api/settings/activity-schedule` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Update the time-based activity schedule (night mode). | `server/routes/system.py:set_activity_schedule` |
| POST | `/api/settings/display-mode` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Update display mode and sync config.image_gen.image_style. | `server/routes/system.py:set_display_mode` |
| GET | `/api/shared/users` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | List registered user names from shared/users/. | `server/routes/system.py:list_shared_users` |
| GET | `/api/system/connections` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return WebSocket and process connection info. | `server/routes/system.py:system_connections` |
| GET | `/api/system/frontend-logs` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Read frontend logs from JSONL files with optional filters. | `server/routes/system.py:view_frontend_logs` |
| POST | `/api/system/frontend-logs` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Receive a batch of frontend log entries and write to daily JSONL. | `server/routes/system.py:receive_frontend_logs` |
| GET | `/api/system/health` | 제외 대상 | Simple health check endpoint. | `server/routes/system.py:health_check` |
| POST | `/api/system/hot-reload/credentials` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Hot-reload credentials and dependent connections. | `server/routes/system.py:hot_reload_credentials` |
| POST | `/api/system/hot-reload/slack` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Hot-reload Slack Socket Mode connections only. | `server/routes/system.py:hot_reload_slack` |
| GET | `/api/system/log-level` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return the current root log level. | `server/routes/system.py:get_log_level` |
| POST | `/api/system/log-level` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Change the log level at runtime (no restart required). | `server/routes/system.py:set_log_level` |
| POST | `/api/system/reload` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Full sync: add new animas, refresh existing, remove deleted. | `server/routes/system.py:reload_animas` |
| POST | `/api/system/rewrite-runtime-refs` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Synchronize live caches after REWRITE_REFS updates disk state. | `server/routes/system.py:rewrite_runtime_refs` |
| GET | `/api/system/scheduler` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return scheduler status and job information. | `server/routes/system.py:system_scheduler` |
| GET | `/api/system/status` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/system.py:system_status` |
| GET | `/api/system/token-budget` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return current-month token budget status for each Anima. | `server/routes/system.py:get_token_budget` |

## `server/routes/taskboard.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| GET | `/api/task-board` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return the unified TaskBoard view read straight from the canonical TaskStore. | `server/routes/taskboard.py:list_task_board` |
| GET | `/api/task-board/summary` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return TaskBoard summary counts for dashboard use. | `server/routes/taskboard.py:get_task_board_summary` |
| POST | `/api/task-board/{anima_name}/{task_id}/cancel` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Explicitly cancel a task, overriding any outstanding lease (human operation). | `server/routes/taskboard.py:cancel_task` |

## `server/routes/timeline.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| GET | `/api/internal/timeline` | 내부 | Return the caller company's timeline for the Anima CLI. | `server/routes/timeline.py:internal_timeline` |
| POST | `/api/internal/timeline/add` | 내부 | Append a timeline item on behalf of the verified caller. | `server/routes/timeline.py:internal_timeline_add` |
| GET | `/api/timeline` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return the company timeline newest first, with the caller's read flags. | `server/routes/timeline.py:get_timeline` |
| POST | `/api/timeline/read` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Advance the requesting human's read position in the timeline. | `server/routes/timeline.py:mark_timeline_read` |

## `server/routes/usage_routes.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| GET | `/api/usage` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Return combined Claude + OpenAI + nanoGPT usage data. | `server/routes/usage_routes.py:get_usage` |
| POST | `/api/usage/claude/relogin` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/usage_routes.py:relogin_claude` |
| POST | `/api/usage/openai/relogin` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/usage_routes.py:relogin_openai` |

## `server/routes/users.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| GET | `/api/users` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | List all users (without password hashes). | `server/routes/users.py:list_users` |
| POST | `/api/users` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Add a new user (owner only). | `server/routes/users.py:add_user` |
| PUT | `/api/users/me/password` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Change (or initially set) the current user's password. | `server/routes/users.py:change_password` |
| DELETE | `/api/users/{username}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Delete a user (owner only, cannot delete self). | `server/routes/users.py:delete_user` |

## `server/routes/vault_routes.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| POST | `/api/vault/check` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/vault_routes.py:vault_check` |
| POST | `/api/vault/hub-members/{member_id}/reissue-token` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/vault_routes.py:vault_reissue_hub_token` |
| POST | `/api/vault/migrate-config` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/vault_routes.py:vault_migrate_config` |
| GET | `/api/vault/overview` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/vault_routes.py:vault_overview` |
| PUT | `/api/vault/shared/{key}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/vault_routes.py:vault_set_shared` |
| POST | `/api/vault/shared/{key}/delete` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/vault_routes.py:vault_delete_shared` |
| POST | `/api/vault/shared/{key}/rollback` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/vault_routes.py:vault_rollback_shared` |
| POST | `/api/vault/sync/apply` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/vault_routes.py:vault_sync_apply` |
| POST | `/api/vault/sync/plan` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/vault_routes.py:vault_sync_plan` |

## `server/routes/voice.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| GET | `/api/voice/meeting-profile/{name}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | What the meeting page needs from the Anima's ``meeting.json``: name, wake words, picture. | `server/routes/voice.py:meeting_profile` |
| WS | `/ws/voice/{name}` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | Voice conversation WebSocket for a specific Anima. | `server/routes/voice.py:voice_websocket` |

## `server/routes/webhooks.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| POST | `/api/webhooks/chatwork` | 제외 대상 | Handle Chatwork Webhook notifications. | `server/routes/webhooks.py:chatwork_webhook` |
| POST | `/api/webhooks/github` | 제외 대상 | Authenticate and enqueue a GitHub webhook event. | `server/routes/webhooks.py:github_webhook` |
| POST | `/api/webhooks/slack/events` | 제외 대상 | Handle Slack Event Subscriptions. | `server/routes/webhooks.py:slack_events` |
| POST | `/api/webhooks/zoom` | 제외 대상 | Handle Zoom RTMS webhook notifications. | `server/routes/webhooks.py:zoom_webhook` |
| GET | `/api/webhooks/zoom/oauth-callback` | 제외 대상 | Landing page for the Zoom OAuth redirect. | `server/routes/webhooks.py:zoom_oauth_callback` |

## `server/routes/websocket_route.py`

| 메서드 | 경로 | 인증 | 설명 | 정의 위치 |
|---|---|---|---|---|
| WS | `/ws` | 세션 필요(local_trust 또는 localhost 신뢰 적용 시 생략 가능) | — | `server/routes/websocket_route.py:websocket_endpoint` |
