# Changelog

All notable changes to AnimaWorks will be documented in this file.

Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
adhering to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Upgrade notes

- Session finalization reuses the episode summary for the next chat. Idle and startup processing no longer request a separate compression pass. Mid-chat compression follows the conversation token budget.
- Automatic fact extraction, reconciliation, activity and semantic recall, and skill catalogs in system prompts have been removed. Files, indexes and explicit searches remain available, including `search_memory(scope="facts")`. Move mandatory operational instructions into AGENTS.md or permissions rather than relying on recall. Active chat skills remain scoped to their thread.
- Episode summaries, mid-chat compression and weekly or project jobs use the owner's supported model by default. Set explicit role overrides and fallbacks under `helper_models` if needed. The shared default, legacy weekly and fallback settings, fact roles and separate compression role no longer select models. Background asset checks use cached or explicit appearance prompts. Only an explicit generation request can synthesize one.


## [0.19.0] - 2026-11-29

### Upgrade notes

- The nightly memory rewriters are removed: knowledge and procedure reconsolidation with the daily knowledge self-correction step, procedures generated from resolved issues (`procedure_from_resolved`), weekly pattern distillation, and skill autolearn with probation promotion. These jobs rewrote memory files without the working model reading them. Daily episode summaries and fact extraction, session-summary resolutions, synaptic downscaling, background review and quarantine skill promotion keep running. `consolidation.knowledge_self_correction_enabled`, `consolidation.knowledge_self_correction_max_reconsolidation_files`, `consolidation.knowledge_self_correction_timeout_seconds`, `consolidation.weekly_distillation_enabled`, `consolidation.skill_autolearn_enabled`, `helper_models.distillation` and `helper_models.reconsolidation` are ignored in `config.json` and `status.json`.
- Action rules are off by default. While `memory.action_rules_enabled` is `false` (the default), `[ACTION-RULE]` knowledge is not attached to tool results or to `animaworks-tool` output. Set it to `true` to keep the previous behaviour. The guides `common_knowledge/operations/action-rules-guide.md` and `action-rule-memory-write-destination.md` are deleted, and template sync removes their runtime copies at the next start.
- `[IMPORTANT]` is narrowed. It no longer raises a chunk's search score (the +0.20 boost is gone). An unaccessed tagged chunk enters normal forgetting after 90 days instead of 365. The tag counts only in `knowledge/` and `procedures/`, on a line that starts with `[IMPORTANT]` (outside fenced code, optionally after heading marks) or with `importance: important` in the frontmatter; mentions inside a sentence, bullets, quotes and episodes are plain text. Existing chunks keep their stored flag until the next reindex.
- The heartbeat is rebuilt (see Added). The curator nudge, the subordinate check, `[REFLECTION]`/Plan extraction and injection, the current_state cleanup nudge (the hard size trim stays), the summary of the last three heartbeats and the per-run task-ledger stocktake text are gone; the HEARTBEAT.md compaction nudge stays. HEARTBEAT.md is read as the Anima's objectives: everything except the title, the active-hours section and a change-sources section goes into the prompt as written. The new `_blank/HEARTBEAT.md` shows the layout for one objective (purpose, measure, data, allowed actions, output).
- `harness_profile` (`lean` or `full`) comes from the matching `models.json` entry; a missing entry or value means `full`. For now it changes only the heartbeat. The shipped `models.json` marks the Mode S `claude-*` entries and `codex/gpt-6*` as `lean`, but an existing `~/.animaworks/models.json` is not replaced (the template is copied only when the file is missing). On an upgraded install every model therefore runs as `full` until you add `"harness_profile": "lean"` to the entries you want lean. A `full` heartbeat writes drafts only, may hand one task to `submit_tasks`, keeps the regular interval, and is stopped after 900 seconds (`heartbeat.full_profile_hard_timeout_seconds`; `0` uses `heartbeat.hard_timeout_seconds`).
- `heartbeat.soft_timeout_seconds` accepts `0`, which turns the heartbeat wrap-up reminder off. Values from 1 to 29 are rejected. The default stays 300.
- Outside Mode A the skill catalog is the same on every turn: the Anima's own trusted skills and its company's trusted skills, without `match=` labels, placed just after group 6 so the prompt before it can be cached. Common skills, procedures and host-side external skills are no longer listed there; animas find them with `search_memory`. Mode A keeps per-message routing (`prompt.skill_catalog_router_*`) and falls back to the stable list when nothing matches. Probation and `auto_created` skills are never listed; the copies stay on disk.
- `write_memory_file`, `write_file`, `edit_file` and the Mode S `Write`/`Edit` tools refuse content that carries a truncation marker (the 50 KB output-cap notice in any language, the new `read_memory_file` page footer, `[Truncated: showing `, `[Truncated — content exceeded`) and name the marker as the reason. `read_memory_file` returns large files in line-based pages of about 45 KB (`offset`, `limit`) instead of cutting at 2,000 lines, and a file counts as read for the read-before-write check only when it was returned whole. Overwriting an existing file larger than about 45 KB with `write_memory_file` is therefore refused (append still works): split such files into smaller ones.
- Prompts and guides no longer mention `backlog_task`, which was on no tool surface (the implementation stays). Work that outlives a run goes to `submit_tasks`, or to `update_task` (pending with `waiting_for`) inside a running task. `submit_tasks` is now available in cron and inbox runs as well as heartbeat and background runs.
- Cron examples in the templates use POSIX weekdays (0 and 7 = Sunday, 1-5 = Monday to Friday), which is how the parser has always read them. The old `_blank/cron.md` and the `cron-management` skill said 0 = Monday, so weekday jobs copied from them run a day early (the template weekly review fired on Thursday). Check the weekday field in existing `cron.md` files; they are not changed.
- Background roles that reflect on the Anima's own work (`episode_summary`, `project_consolidation`, `weekly_consolidation`) run on the Anima's own main model and credential. Only `helper_models.<role>.model` in `status.json` or `config.json` opts a role out; legacy `consolidation.*` model keys and `helper_models.default` become fallbacks after the Anima's own model. Helper roles (`fact_extraction`, `fact_reconcile`, `conversation_compression`, `asset_reconcile`) keep their configured chain and use the Anima's own model when nothing is configured. Animas in modes other than A, S and C keep the old chain. When the summary model's context window shrinks, a day in the 7-day backfill window with a very large activity log can be summarised a second time.
- When a vault is available, saving `config.json` (including from the setup wizard and the auth screens) moves non-empty plaintext `credentials.<name>.api_key` values and secret-looking `credentials.<name>.keys.*` values into the vault `shared` section and writes `{"$vault": KEY}` in their place. `animaworks vault migrate-config --commit` moves keys that are already in plaintext. Without a vault the file is written as before.
- The Atlas Cloud image backend is removed. `image_gen.backend` accepts `api` or `diffusers`; a config that still says `atlascloud` loads as `api` with a warning, and `ATLASCLOUD_API_KEY` is no longer read.
- The AWS deny rules in the default `permissions.global.json` changed (see Changed). An existing `~/.animaworks/permissions.global.json` is kept as it is; update it from the template and restart to get the new rules.
- Enclave on macOS: the instance daemon now runs with `ProcessType` Interactive. Re-render the plist, then `bootout` and `bootstrap` it (`kickstart` does not reread the plist); `render_instance.py --check` reports an install without the key. Enclave SSM tunnels now sign `ssmmessages:OpenDataChannel`, so the tunnel's IAM user needs that permission (AWS requires signed calls from 2027-05-28).
- Removed config keys are ignored, so existing `config.json` and `status.json` files keep loading. This release adds no new startup migration steps.

### Added

- Self-driven heartbeat. The harness builds the inputs and the model does not re-check them: why it woke (interval, self-scheduled, first, manual); a size-capped digest of what changed since the previous heartbeat (messages per sender, human replies, cron fires, skips and failures, task state changes, resolved waits, model fallbacks); the output of an optional `digest_command:` line in HEARTBEAT.md, run in the Anima main before the heartbeat runner starts; the objectives from HEARTBEAT.md; the top five open initiatives with their evaluations and acceptance rate; and how many self-initiated messages to people (`call_human`) are left today. The run follows a fixed order and ends with `heartbeat_done`.
- `heartbeat_done` tool (heartbeat runs only). It records the outcome, step, artifacts, output kind (`silent`, `draft`, `notify`, `ask`; default `draft`), empty steps and a requested next wake, and opens, steps or closes an initiative.
- Initiatives ledger `state/initiatives.jsonl`, kept apart from the task store, with at most 10 open or waiting. A weekly system job sets evaluations from outside signals: a merged PR or an issue closed as completed is `accepted`, an issue closed as not planned or a PR closed unmerged is `rejected`, and 7 days without a signal is `ignored`. Supervisors evaluate a subordinate's initiative with the new `review_initiative` tool; an Anima never grades itself.
- Heartbeat self-pacing. After a `lean` heartbeat the requested next wake is clamped to between `heartbeat.min_next_wake_minutes` (20) and the current interval, saved in `state/heartbeat_next.json`, and the scheduler fires at that time. A heartbeat can come sooner than its interval, never later.
- New heartbeat settings: `heartbeat.min_next_wake_minutes` (20), `heartbeat.full_profile_hard_timeout_seconds` (900), `heartbeat.human_messages_per_day` (2, shown in the prompt as the number left), `heartbeat.digest_max_chars` (3000), `heartbeat.initiative_evaluation_enabled` (`true`) and `heartbeat.initiative_evaluation_time` (`thu:06:00`).
- `harness_profile` in `models.json` entries (`lean` or `full`). A fallback model swapped in during a run uses its own profile.
- `memory.action_rules_enabled` (default `false`).
- `read_memory_file` takes line-based `offset` and `limit`, and each page ends with a footer naming the next offset.
- Vault: one-way sync from 1Password. `{data_dir}/vault_sources.json` maps key names to `op://` references (`animaworks vault sources list|add|remove`). `animaworks vault sync` lists the keys that would change before writing, never overwrites with an empty or unreadable value, and keeps one previous generation (`animaworks vault rollback KEY`); `--check` compares by SHA-256 without showing values. `animaworks vault register-1p KEY --commit` is the only command that writes to 1Password. Keys owned by 1Password cannot be changed through the CLI, the API or a `config.json` save.
- Settings → Secrets tab and `/api/vault/*`: shared keys with their owner, set or unset state, last update and 1Password match. Values are never shown or returned. Local keys can be changed, deleted and rolled back, 1Password keys can be checked and synced, hub member tokens reissued, and plaintext `config.json` keys moved to the vault. With authentication on, writes need a signed-in owner session and the password again. Every write is appended to `vault_audit.jsonl` (key, actor and time, no values).
- External agents page (`#/hub`): the hub board with the external AI roster in a header dropdown (last visit, how each one is woken, overdue and disabled tags, an `@` button that inserts the mention) and the full company timeline beside it. `GET /api/hub/info` returns the hub state, boards and unread count; `GET /api/hub/members` adds `kind`, `route_type`, `expect_every`, `last_seen` and `overdue`.
- Hub members can set their display name with `hub name <display name>` (1-32 characters, no `@`, not used by an Anima, a user or another member, 5 changes a day); the `@id` stays the same. Avatars can be uploaded with `PUT /hub/avatar` (or `POST`; raw body or one multipart file, up to 5 MB) using the member's bearer token, sharing the daily limit with `hub avatar <URL>`.
- The company timeline also records what the person said (web chat from a signed-in session, the TUI, Slack and Discord from a configured user alias, notification replies, approval choices and board posts), how the Anima answered, and what animas did (heartbeats without `HEARTBEAT_OK`, LLM cron runs that changed something, completed tasks and resolved issues). New kinds `human`, `answered` and `activity`; replies are linked to the notification they answer. `hub timeline <id>` returns the full text and the linked replies. In the web view, activity is behind a "show activity" toggle and does not count as unread.
- `hub.extra_boards` (default `[]`) opens more boards to hub members; each board's `company` must still match the member's. `hub read` merges every hub board with a cursor per board, `hub post --board NAME` posts on another hub board, and `--reply-to` replies on the board that holds the target.
- Enclave: `egress.public_ports` in the instance spec (`--public-ports` on `egress_firewall.py`) lets the enclave user open TCP connections to internet addresses on the listed ports. Loopback beyond the allowed ports, the host's own addresses, the LAN, the tailnet and other non-public ranges stay closed.
- Enclave: `human_notification` no longer stops an enclave from starting. The subject and body of every external notification go through the enclave's egress stages first; if they block or fail, nothing is sent. The enclave's own Web UI still gets the original text.

### Changed

- Templates no longer push animas to copy rules into their own files. Standing instructions go to the owner of the rule's source (the organisation design document or the repository), and a person's preferences and feedback are applied by rewriting the related part of the related file. `report_knowledge_outcome` and `report_procedure_outcome` are for reporting a file that turned out wrong or stale, with notes.
- Templates use positive wording: the org context, communication rules, inbox prompt, `BOOTSTRAP.md`, the `newstaff` skill and `_blank/AGENTS.md`. A request either returns its result in the same run or stays a task and gets one message when the result is in. Reports lead with the conclusion and attach evidence, and are checked at the linked evidence. "Reply when there is new information or a request" is kept in one place (`behavior_rules.md`) instead of six. `message-quality-protocol.md` keeps only the four delegation items. Waits stay pending with `waiting_for` naming what must be true; task and time waits resume automatically, and replies and GitHub conditions are checked in the heartbeat.
- The stale document list in `common_knowledge/00_index.md` is removed; the quick guide and keyword index name every current document with its real path.
- The skill embedding cache (`shared/skill_embed_cache.json`) is read once per process and written only when new skill texts were embedded. Before, it was parsed and rewritten on every prompt build.
- Helper calls on a Claude model with no API key in the credential or the environment (for example a `claude_code_login` credential) go straight to the Agent SDK instead of failing in LiteLLM first and logging an ERROR.
- The AWS deny rules in the default `permissions.global.json` match `aws` at a command position (start of a command, after `;`, `&`, `|`, a newline or `$(`, inside `sh -c`, behind `sudo`, `env`, `timeout`, `script` or `VAR=val`), allow global options such as `--profile` before the service, and cover `aws sso`, `aws sso-oidc`, `aws configure export-credentials`, reads of `~/.aws/sso` and `~/.aws/cli/cache`, and `aws ssm start-session`.
- Enclave SSM tunnels are shared across tool processes: each tunnel is recorded in `run/ssm-tunnels/<source>.json`, a later process reuses it while it is alive, matches and has been used recently, and a process leaves its tunnels running at exit. Before, every query opened its own Session Manager session.
- The enclave pf ruleset drops outgoing TCP SYNs whose owning user pf cannot find, leaving from the host's own addresses. The rule applies to every user of the host; a dropped SYN is retransmitted and matched normally. UDP with an unknown owner is left alone because Tailscale's STUN and NAT-PMP packets always have one.
- The sidebar uses one inline SVG icon set in every theme, marks the current page with an accent bar, and shows an unread badge on External agents.
- `CONTRIBUTING.md` states that PRs adding a hosted AI gateway, aggregator or reseller backend are closed without review.

### Fixed

- Chat replies that quote JSON (an error example, a config sample, a fenced status block) are no longer replaced by a summary of that JSON. Only a reply that is exactly one JSON object, or one fenced block holding one, is converted.
- A truncated read can no longer be written back over the full file (this cut the second half of a `cron.md`).
- The heartbeat wrap-up reminder and the hard-timeout recovery note name only tools the model has (`submit_tasks`, `write_memory_file`); they pointed at `backlog_task` and a `[REFLECTION]` step.
- Template documents point at files that exist: 26 references per locale pointed at paths that had moved between `common_knowledge/` and `reference/`. `BOOTSTRAP.md` no longer says the image step is mandatory right after saying to skip it when `image_gen` is unavailable, and `board-guide.md` no longer describes a shared DM/Board send counter that does not exist.
- Sending a message to a busy Anima no longer deadlocks the chat task runner and loses both messages. An injection that is not confirmed in time is dropped instead of being processed a second time, and a turn waiting for the chat slot sends keepalives instead of hitting the 300-second first-chunk timeout.
- The AWS deny rules let a command through when a global option came before the service (`aws --profile X ecs stop-task`), and blocked Slack or chat text that only mentioned an `aws` command.
- TUI sessions started in the same second no longer overwrite each other (session ids end in 8 random hex characters instead of 4 digits). Existing session files still load and resume.
- Clearing the member list of a board created before the company split no longer locks the company's animas out: the board takes the former members' single company, or the change is refused. A 403 on a board post names the company cause.
- Hub avatars load behind a base path (for example `/app`), a registered hub avatar is no longer replaced by the initial, avatar URL fetches send a named User-Agent (some image hosts dropped the default one), and rejected fetches log the host and reason.
- The hub setup rules for external agents cover every hub board, not only `#hub`.
- Enclave on macOS: new TCP connections whose owner pf could not find could leave the host past the final block rule (6 in 18,617 attempts in a test); the launchd daemon was throttled under load (11.5 minutes to start, missed runner socket deadlines); and SSM tunnels opened the data channel unsigned and opened one session per query.
- A one-shot Agent SDK call that returns an error (for example "Not logged in") is treated as a failure, so the error text is no longer stored as a summary.
- Unit tests that failed now and then on CI (event-loop disk stalls, inbox max wait, a knowledge test that downloaded the embedding model) are stable.

### Removed

- The nightly memory rewriters, their config keys and helper roles, and the prompts `memory/knowledge_revision`, `memory/procedure_revision`, `memory/procedure_from_resolved` and `memory/weekly_pattern` in all four languages (see Upgrade notes).
- From the heartbeat: the curator nudge, the subordinate check, `[REFLECTION]`/Plan extraction and injection, the current_state cleanup nudge, the last-three-heartbeats summary and the per-run ledger stocktake text.
- The Atlas Cloud image backend.
- The `backlog_task` tool descriptions (four languages) and the two action-rule guides in `common_knowledge/operations/`.
- The Claude Agent SDK PostToolUse branch that was meant to attach action rules to native tool results; it never attached anything.

## [0.18.0] - 2026-11-10

### Upgrade notes

- Internal API authentication is enforced by default: `server.internal_api_auth` changes from `log` to `enforce`, so `/api/internal/*` calls without a valid `X-AnimaWorks-Internal-Auth` token get 401 `internal_auth_required`. Anima workers and the host CLI already send the token; set `log` if your own scripts call internal routes without it.
- Animas read and post on the Board only through `animaworks-tool board read` / `animaworks-tool board post`. The `post_channel` tool is removed from every LLM tool surface (MCP, Mode A/B, compact), `read_memory_file` / `write_memory_file` on `shared/channels/*.jsonl` point to the CLI, and action rules for `post_channel` apply to `board post`. `board post <channel> -` reads the body from stdin; on the host, `--as <name>` posts as an operator.
- The legacy DM log store `shared/dm_logs` is no longer written or read. DM history comes from the activity log (`board dm-history`). Existing files are left in place, and `housekeeping.dm_log_archive_retention_days` is ignored.
- The meeting room is removed: the `/api/rooms` routes, the meeting controls in the chat page, and the `helper_models.meeting_summary` role.
- Slack channel auto-discovery runs only when `external_messaging.slack.channel_discovery` is `true` (default `false`). Hand-written `board_mapping` and inbound routing keep working.
- The Workspace no longer has its own chat window or automatic greeting; selecting an Anima opens the Chat page's conversation pane docked beside the office.
- Removed config keys are ignored, so existing `config.json` files keep loading.

### Added

- Board rebuilt: a board home with call flows, a quick switcher and a company timeline section; per-reader read positions with resume from the last read; unread counts; reply links, triggers and mention delivery records; in-board search and filters; an info drawer; writing aids and board settings (members, visibility and description can be edited through the API); live arrivals, call progress and read faces; and a compact phone layout that matches the chat.
- Hub (experimental, everything off by default; `hub` config section). A per-company progress timeline (`notified` / `done` / `decided`) with read marks, shown in priming, the board home, `GET /api/timeline` and `animaworks timeline add|read`. A roster of external AI members (`animaworks hub member add|list|enable|disable|set-token|set-avatar`) who use the hub board through an MCP endpoint at `/hub/mcp` with their own bearer tokens. Members are woken on @mention by webhook or poll, with a round-trip limit (`hub.max_round_trips`) and a silence alert. `animaworks hub setup-prompt <id>` writes the text to give an external AI. See `docs/en/integrations/hub.md`.
- Workspace Chat dock: the same conversation as the Chat page, docked on the left of the office. A reply that arrives while the dock is closed shows a toast and a "reply waiting" bubble on the Anima's seat; the boundary can be dragged, stepped with the arrow keys or reset; phones show the office above and the conversation below.
- Embedding and reranking run on Apple MPS (`auto` picks CUDA, then MPS, then CPU, and `mps` can be named). Existing indexes stay valid. New thread limits `gpu.torch_num_threads` (default 4), `gpu.torch_num_interop_threads` (default 1) and `rag.chroma_native_threads` (default 4).
- Several isolated enclave instances can run on one macOS host, and a launchd template recreates the enclave socket directory at boot.
- Simplified Chinese (zh) runtime templates. `zh-CN`, `zh-TW` and `zh-Hans` resolve to them; before, these locales fell back to Japanese.
- Silero TTS provider (local, Russian voices) under `voice.silero`.
- Accessible names for icon-only controls.
- Server logs are written from a bounded background queue, and event loop stalls longer than about a second are logged with the stack that caused them.

### Fixed

- The server stays responsive while disk writes stall (seen on macOS APFS under heavy write load). Polled routes, auth checks, inbound Slack and Discord messages, the event file drain and scheduler disk work run off the event loop; an auth check that takes over 10 seconds fails closed with 503.
- Task operations no longer wait behind embedding and reranking, and the reranker no longer writes progress bars to the error log.
- Chat: threads older than the activity log show their turns from the thread file, a failed history load shows an error with retry instead of an empty chat (and no greeting), archived threads are not reopened, busy Animas load older pages until a conversation appears, and the input form stays visible on wide screens.
- OpenAI-hosted `openai/` models (`gpt-*` except `gpt-oss`, `o*`, `chatgpt-*`) no longer receive vLLM thinking fields, which the OpenAI API rejected with 400. This broke the models the setup wizard picks for OpenAI (#414).
- Urgent phone alerts still ring when speech synthesis fails or hangs, keys pressed during the announcement count, and audio is sent at telephone quality (8 kHz mu-law). Twilio signatures are accepted with or without the port.
- File tools can read the assigned company's `shared/`, `knowledge/` and `skills/`.
- `start`, `stop` and `restart` treat a `server.pid` that names an unrelated process (for example after a reboot) as stale.
- CLI commands no longer retry auto-migrations they cannot write while the server is running.
- Archived channels stay archived: default channels are not recreated at startup, `manage_channel create` refuses an archived name, and Slack sync does not bring them back.
- Board: every post goes through one server-side writer and one access check, with deduplication by `request_id`; unreadable channel meta denies access, verified Animas always post as themselves, `@name` mentions with hyphens match, and failed posts report an error.
- The enclave `install.sh` uses the host's `uv.lock`.

### Removed

- The meeting room and the `shared/dm_logs` store (see Upgrade notes).
- The Workspace's own chat window modules.

## [0.17.0] - 2026-11-01

### Breaking change

- Anima workspace files now use the OpenClaw/Hermes standard names `IDENTITY.md`, `SOUL.md`, `AGENTS.md`, `HEARTBEAT.md`, and `BOOTSTRAP.md`. The startup migration automatically converts legacy `identity.md`, `injection.md`, `heartbeat.md`, and `bootstrap.md` before anima discovery; it splits the old identity into `IDENTITY.md` and `SOUL.md`, rewrites old-name references, and archives the originals with a manifest under `archive/standard_files_migration/`. The old names are no longer read after migration. Before starting an older AnimaWorks version, run `animaworks migrate --rollback-standard-files [--anima NAME]` (add `--dry-run` to preview). Rollback restores the archived files byte-for-byte and removes the migration marker; if a new file was edited after migration, the edited copy is preserved under `rolled_back_new/` and a warning is shown.

### Added

- `animaworks anima export NAME --format openclaw|hermes --out DIR` exports an Anima in the corresponding workspace format, redacts credentials, and records exported and omitted files in `ANIMAWORKS_EXPORT.md`.
- OpenClaw and Hermes imports now reflect same-name `SOUL.md`, `IDENTITY.md`, `AGENTS.md`, and `HEARTBEAT.md` directly when the target does not exist, falling back to a draft unless `--replace` is given.
- The isolated enclave runs on macOS (launchd + pf), including pf loopback handling and the CLI server port.

### Fixed

- Slack thread replies are routed back to the Anima that posted the parent message, and remembering posts accepts `SlackResponse` objects.
- Codex no longer auto-loads the Anima's own `AGENTS.md` on top of the system prompt (task worktrees still read the repository `AGENTS.md`); Cursor gets `/AGENTS.md` in `.cursorignore` for the same reason.

### Changed

- Slack notification icons use the current anime-style faces.

## [0.16.0] - 2026-10-30

### Upgrade notes

- Direct upgrades from runtime versions older than 0.14.0 are no longer supported; startup stops with an explicit message for such runtimes. Upgrade to 0.14 first, then upgrade to the current version.
- The `core.tools` alias package is removed. The 0.15 startup migration already rewrote runtime tools and skills; any other code must import from `core.integrations`. The `animaworks-tool` entry point now lives at `cli.tool_dispatch:cli_dispatch`.
- `diffusers` moved from the base install to the optional `image-local` extra (local Stable Diffusion only). `watchdog`, `PyYAML`, `beautifulsoup4` and `python-dateutil` are now declared runtime dependencies, and `litellm` is held below 1.106 (1.106 needs mcp 2.x, while mcp is held below 2).
- `animaworks-tool submit` queues command tasks in the TaskStore instead of `state/background_tasks/pending/`. Run `animaworks task-store migrate` to move pending descriptors left by an older version.
- Server shutdown and `anima restart` now let running work finish first, for up to `server.restart_drain_timeout_seconds` (default 600, `0` disables). `--force` keeps the old behaviour. The systemd unit template sets `TimeoutStopSec=720` to match.
- A startup migration points unmodified dev-engineer `injection.md` worktree lines at `ANIMAWORKS_SCRATCH_DIR` (originals are backed up).
- Retrieval no longer applies entity, temporal or access boosts and no longer uses the spreading-activation graph; their 19 config keys are ignored. The compact priming profile is the only one.

### Added

- Web chat redesigned as a messenger-style talk screen: an Anima rail, speech bubbles with emotion faces, a live "thinking" bubble with steps, elapsed time and a stop button, a waiting-for-reply list that jumps to the notification, replies to notifications inside the conversation, a user-centered history feed with lazy background groups, a slash palette, and a phone layout that can be added to the home screen.
- File attachments in the web chat in both directions: users attach files of any type, Animas attach files to a reply with the new `attach_file` tool, and file cards, inline players and a full-screen viewer show them.
- Memory browser in the chat: a speech-bubble popover with a connections bubble chart built from fact entities (`GET /api/animas/{name}/memory/connections`).
- Slack exchanges between an Anima and its user appear in the web chat, labeled with the app they were sent on.
- Phone channel over Twilio: an Anima (`phone.anima`) can place urgent alert calls (also from `call_human`) and hold spoken conversations with its owner on the shared voice session through Media Streams. Inbound calls are accepted only from `phone.owner_numbers` with a PIN.
- Voice and video-call style call screen in the web chat, with picture-in-picture and call records.
- Execution mode `Y` for the Antigravity CLI (`agy/*` models).
- Isolated enclave mode: an enclave Anima reads sensitive data (read-only SQL over an SSM tunnel, AWS read-only sources, decrypted application columns) and returns only masked facts through a fail-closed egress pipeline with an audit log, a built-in masker and an nftables egress limit. Host Animas reach it with `enclave_ask` over a unix socket; asks run as async jobs whose results arrive in the inbox, callers can pick a model profile, and token usage shows in `animaworks cost`. Requires the `enclave` extra.
- Chat jobs for different threads run in parallel, up to `chat_max_concurrency` (default 1, max 10).
- Live fact extraction when inbox, chat and task sessions end, and entity and fact extraction in one call, keeping only facts worth recalling a month later.
- Daily and weekly consolidation run for up to `consolidation.max_concurrent_animas` Animas at once (default 3), with compacted input, per-chunk fact extraction and partial results kept at the deadline.
- Helper-LLM models (summaries, fact extraction, reconcile, compression and others) resolve through one role registry (`helper_models`).
- Self-hosted fallback candidates can declare a `busy_probe`, and congested vLLM servers are skipped.
- Task tools: `delegate_task` returns the existing task for an identical open request; `update_task` takes `waiting_for` and `scope_note`; each task sends one report; `animaworks task autonomy` shows a weekly autonomy report.
- Inbox: system notices and reports wait for a quiet window (`inbox_quiet_seconds`, default 90) and are handled in one run; senders are told when the recipient's inbox has been busy for a long time.
- Cron registration flags LLM-heavy entries, and repeated identical follow-ups and errors are muted (`heartbeat.cron_followup_repeat_suppress_hours`, default 6).
- Per-task scratch directories (`ANIMAWORKS_SCRATCH_DIR`) and shared package caches for Anima child processes, with an hourly sweep of Codex sessions, scratch and idle shared worktrees.
- A bare `animaworks` opens a chat with the head Anima; `chat` without a name uses `cli.default_anima`.
- Pixel office is the default workspace renderer (3D stays available with `?renderer=3d`), battle is a third workspace view, and asset generation also makes `pixel_sheet.png`. Realistic assets are derived from the anime character so both styles show the same person.
- Built-in Web UI notification channel: `call_human` always reaches the browser, so a new team can contact the user without Slack.
- `scripts/preflight_imports.py` import health check and a retrieval evaluation harness under `benchmarks/`.

### Changed

- Shell-command crons run in the Anima root process instead of a task runner; only the LLM follow-up uses a runner.
- Large internal restructuring: `server/supervisor` (root) and `core/runtime` (Anima) replace `core/supervisor`; the Anima main process is the only writer of managed state and the root owns `config.json`; Slack, Discord and Chatwork sending moves to `core/channels` with per-Anima tokens; the CLI commands are thin adapters over `ToolHandler`; one file-access policy serves Mode S and `ToolHandler`.
- JSON state files are written atomically, and `status.json` / `config.json` read-modify-write is locked.
- The TaskStore database uses rollback-journal mode so read-only sandboxes can open it.
- `dm_logs` are owner-only (directories 0700, files 0600).
- Unreadable `status.json` or `config.json` now fails closed.
- `max` effort is honored on current models, `thinking_effort` applies to Claude 4.7+/5.x, and Codex effort can be set per model.
- The en, ko and zh READMEs are maintained by hand; `scripts/translate.py` no longer generates them.

### Removed

- API routes for local-LLM presets, `/system/cost`, `/tasks/summary` and `/system/hot-reload`; CLI commands `anima codex-yolo` and `anima repair-bootstrap`.
- Pre-0.14 migration code and one-off migration steps already applied by 0.14.0.
- Unread config keys (`system.log_level`, `rag.quick_check_timeout_seconds`, `background_task.result_retention_hours` and others) and 52 unreferenced functions.
- The `background_tasks` file state machine for submitted tools.
- The evaluation framework moved from `tests/evaluation` to `benchmarks/evaluation`.

### Fixed

- Atomic facts reach the prompt again (priming channel G was missing).
- Tasks with long IDs and cron runs with long thread IDs no longer fail with `invalid thread_id`.
- NUL bytes in prompts no longer stop the engine from starting.
- Codex Animas reset `/tmp/codex-daemon-<uid>` to 0700 before starting Codex.
- Reloaded cron entries run after a schedule edit instead of being dropped.
- Consolidation markers older than 6 hours no longer hide messaging tools.
- A streamed LiteLLM turn that ends without an answer is reprompted once.
- Shell commands get `/dev/null` as stdin, and `..` in command arguments resolves from the working directory.
- Synchronous vector writes and nightly forgetting run off the event loop.
- Animas can reply to Slack threads addressed to them.
- Twilio webhooks answer within the 15-second limit.
- 401 responses send the browser to the login page instead of reloading.
- Azure gpt-6-luna is priced, and OpenAI cached tokens are no longer counted twice.

## [0.15.0] - 2026-09-29

### Upgrade notes

- Startup migrations rewrite `config.json` and each Anima's `status.json`: Mode `B` becomes `A`, `process_model`, `neo4j`/`memory_backend`, Usage Governor, vector-worker and other retired keys are removed, and runtime prompts are resynced from the shipped templates. Back up `~/.animaworks` before upgrading.
- Neo4j graph memory is removed. Animas that used `memory_backend: neo4j` return to the file-backed memory with Chroma retrieval; `neo4j_edge_types` moves to `fact_edge_types`.
- Code importing from `core.tools` keeps working through an alias package, and a migration rewrites references in runtime tools and skills. New code should import from `core.integrations`.

### Added

- Background memory review: after a context compaction, at the end of a task and every 10 chat turns, the background model makes up to 3 knowledge or peer-note updates without blocking the conversation. Peer notes live in `animas/{name}/peers/` and are recalled with the sender profile (priming channel A) for both human and Anima senders.
- Heartbeat, inbox and cron turns recall up to 5 recent actions and a small amount of related knowledge and episodes (configurable per trigger); `search_memory` with `scope=activity_log` searches the full history, including rotated and compressed logs.
- Skill ledger: every skill change is recorded and can be rolled back; a skill must be read before it is edited, and automatic processing skips human-authored and pinned skills.
- Task board for Animas: `animaworks-tool task board|show|claim|release|done|cancel|note` with time-limited leases (default 30 minutes, max 4 hours). Owners triage their own tasks, and the delegating Anima is told by DM when a delegated task is closed.
- Four-column task board UI (Todo, Running, Waiting, Done) over a single TaskStore view. Archiving is an explicit cancel with a reason.
- Mid-run compaction of long task sessions, opt in per Anima with `task_compaction_tokens` (default `0` = off) and `task_compaction_max` (default `6`), for Mode S and Mode C.
- Per-caller internal API tokens and per-endpoint authorization (`server.internal_auth.mode`: `off`, `log` or `enforce`; default `log`, which records denials without blocking).
- `call_human` asks for a per-session confirmation key on the first call, so the Anima checks whether the matter was already handled elsewhere before notifying a human.
- First-run setup detects Claude Code and Codex CLI logins, recommends subscription providers, and the leader Anima greets the owner first after setup.
- Gemini API text-to-speech provider (`gemini`) that streams audio in about one-second segments.
- `scripts/translate.py` generates en/ko (and zh README) translations of changed sections from the Japanese sources; `--check` verifies freshness in CI without calling a model.

### Changed

- System prompts are shorter without dropping rules (about 20–30% fewer characters per request). Business turns (heartbeat, cron, task, inbox) omit identity sections whose heading matches `prompt.identity_business_exclude_headings` (default: appearance and basic profile); the injection size warning appears only during consolidation; tool guides, the memory guide and the common_knowledge/reference hints are merged and deduplicated; permissions list only non-default constraints; empty priming blocks and empty groups are no longer emitted; org context drops model names and absolute paths; the skill catalog merges entries with the same description and shows at most `prompt.skill_catalog_max_items` (default 3); the resolved-issues registry shows only cases resolved by the Anima, its supervisor or its direct reports; an Anima's own tools are shown as a count instead of by name.
- Per-turn prompts are shorter: the inbox prompt has one closing instruction instead of two, the heartbeat prompt's generic guidance and recent-heartbeat history are compacted, and recent dialogue is included in a heartbeat only when the last turn is within `heartbeat.recent_dialogue_max_age_hours` (default 6).
- GitHub gateway: notifications from `[bot]` accounts with an empty body or only a "review thread resolved" reply are no longer delivered to Animas (`drop_bot_noise`, default on), and the "decide whom to delegate to" line is no longer appended to each notification.
- Mode S: the eight skill-management MCP tools (curate, archive, restore, block, unblock, delete, set lifecycle, promote) are advertised only on heartbeat and consolidation triggers (`mcp.trigger_scoped_tools`, default on).
- Startup migrations resync runtime prompts and common_knowledge and remove runtime copies of the retired prompts.
- Internal layout reorganized so each package has one concern: `core/` keeps only `paths`, `exceptions`, `schemas` and `time_utils` at the top and groups the rest into `core/agent/`, `core/anima/`, `core/messaging/`, `core/org/` and `core/infra/`; task code moves to `core/tasks/` and token usage to `core/usage/`; `core/memory/` gains `activity/`, `conversation/`, `facts/`, `maintenance/` and a larger `retrieval/`; engine executors move under `core/execution/engines/<engine>/`; Slack/Discord/Zoom/GitHub gateways move to `server/gateways/`; external service tools move from `core/tools/` to `core/integrations/`. `core.tools` stays as an alias package (runtime `common_tools/`, older `animaworks-tool` scripts), and a startup migration rewrites `core.tools` references in runtime tools and skills (originals backed up under `backups/`).
- Engine middle layer: all engines share L0 stream event types, a `SessionStore`, a `ProcessRunner`, one event-idle `Watchdog`, `ToolEvidence`, and (for the CLI engines) `CLIStreamExecutor`. Cursor (Mode D) now streams. Mode A retries only through the shared classified retry loop (5–15 s jitter) and never retries a request whose stream already started.
- Timeouts are unified: every engine aborts only after 1200 seconds without an engine event, with no total cap (tool execution counts). The Claude Bash tool limit is 1200 seconds. The supervisor no longer kills busy or long-streaming processes; ping and task-runner keepalive liveness checks stay.
- Vector store access goes over HTTP for every process that does not own the Chroma DB; a phase3 root calls its own MemoryService in-process. `HttpVectorStore` is the only client, with a pluggable transport, and the single retry on an unavailable owner applies to both paths.
- The supervisor restarts crashed Animas through one state machine: after the attempt cap an Anima shows `FAILED` while recovery keeps retrying with exponential backoff (up to 30 minutes).
- Inbox processing runs in its own task-runner lane, and scheduled work and task execution use separate locks.
- Tool access is decided in one place and fails closed for dispatch, the `animaworks-tool` CLI, submitted tools and web search; the CLI honors per-tool deny rules.
- Daily consolidation extracts episodes only; knowledge changes happen in the weekly consolidation, which also takes over memory hygiene. RAG index rebuilds run in the 04:00 daily indexing.
- Startup migrations use one fingerprinted template sync step instead of a resync step per release.
- The Claude SDK built-in tools no longer include Skill, SendMessage and ListAgents (about 3.2K fewer tokens per request; SendMessage could misroute reports to host sessions).

### Removed

- Prompt templates `builder/common_knowledge_hint.md`, `builder/reference_hint.md`, `builder/human_notification_howto_s.md` and `builder/human_notification_howto_other.md` (their content moved into `memory_guide.md` and `builder/human_notification.md`).
- `AnthropicFallbackExecutor` (the S Fallback path for prompts above 1.2 MB). Oversized prompts now log a warning and continue with the configured executor.
- The root-IPC vector path (`ipc_store.py`, `ANIMAWORKS_MEMORY_VIA_ROOT`, the task runner's memory RPC).
- Config keys `server.busy_hang_threshold` and `server.max_streaming_duration`. A migration removes them and moves the old busy-hang value to the new `server.runner_liveness_timeout`.
- Unused modules (dead command reaper, duplicate `core/fd_limits.py`, and others) and 29 one-off analysis scripts; the `migrate_*.py` scripts now live in `scripts/migrations/`.
- Mode B (basic one-shot); unknown or legacy modes resolve to Mode A.
- Neo4j graph memory, the memory backend abstraction, entity resolution with MinHash, community detection, the `neo4j` extra and the `datasketch` dependency.
- The `process_model` settings; phase3 is the only process model.
- The shared vector worker process and its startup preflight and repair.
- The Usage Governor, its UI bar and usage policy endpoints.
- Nightly knowledge mutation (consolidation Phase B) and carryover files.
- CLI commands `create-anima`, `list`, `gateway`, `worker`, `migrate-cron` and `migrate --resync-db` (`animaworks status` stays).

### Fixed

- Daily episode summaries no longer fail on large days or rate limits: prompts are split by size, large pastes are truncated, the Anima's fallback models are tried, and missed days are backfilled.
- Reconsolidation only revises files whose failure count grew, instead of rewriting knowledge files every night; forgetting warns when a non-empty collection reads back empty instead of reporting zero scanned chunks.
- Heartbeat recall ran with an empty query and returned nothing; it now falls back to the current state.
- Background reviews run in the resident worker, so task runners exiting no longer cancel them; first peer notes can be written, and batched inbox senders are handled one by one.
- A task that ended waiting on a delegate is no longer reported as a failure (`エラー: normal`).
- Setting `external_messaging.<service>.enabled` to `false` only disables inbound messages again, instead of denying that service's tools.
- Every board card closes when its task finishes; task submission times use the app timezone.
- Task results from Codex image generation reach the chat, and failure reasons are shown.

## [0.14.0] - 2026-09-24

### Added

- Terminal chat UI: running `animaworks chat NAME` without a message opens a Textual TUI. It has a live Anima sidebar and activity feed, Markdown transcript with tool cards, a slash palette that lists built-ins and the Anima's skills (`/<skill>`, `/model`, `/clear`, `/thread(s)`, `/sessions`, `/keys`, `/compact`), session resume with in-flight stream reattach, history paging and login. New CLI flags `--resume`, `--sessions`, `--user/--password` and `--no-reattach`. Install with the new `tui` extra (included in `all-tools`).
- Per-thread chat model picker in the web chat and workspace, grouped by execution mode. The model catalog is now discovered from the installed CLIs and OpenAI-compatible endpoints (`codex`, `grok`, `claude`, `/models`), with the static list kept as a fallback.
- Battle view (`/battle`, linked from the sidebar): live Anima tasks visualized as pixel RPG battles, with varied techniques, enemy turns and dedicated Anima poses.
- Optional Atlas Cloud backend for character image generation (by @binyangzhu000-sudo).
- Slack: an empty value in `external_messaging.slack.anima_mapping` opts a channel out of routing instead of falling back to `default_anima`.
- `update_task(resume=True)` requeues an interrupted, done or cancelled task under its original task ID, reusing the stored execution input.
- Codex mode records `command_execution` and `file_change` in the activity log as Bash and Edit entries.
- `heartbeat.heartbeat_md_max_bytes` (default `20000`): when an Anima's `heartbeat.md` grows past the limit, the heartbeat prompt asks the Anima to compact it to roughly half.
- `setup.sh` symlinks `animaworks` and `animaworks-tool` into `~/.local/bin`.
- Docker image ships git, GitHub CLI, Node.js 22 and the Claude Code CLI; the entrypoint wires `gh auth setup-git` when `GH_TOKEN` is set, and `IS_SANDBOX=1` is baked in so Mode S works as root. README gains a Docker section.

### Changed

- Harness diet: the static system prompt is split into resident, conditional and reference layers. Behavior rules are consolidated into one short template, and directory layout and access tables move to `reference/` docs. Token estimation is now CJK-aware instead of assuming 4 characters per token, and the prompt budget allocator drops whole items, starting with static groups.
- Priming: keyword gating and per-message-type budgets are removed. Channels emit scored items under a single token budget, near-identical items are deduplicated, and channels C and F show one scored pointer per item with a summary.
- The action memory gate no longer blocks tool calls. Matching `[ACTION-RULE]` knowledge is attached to the tool result instead.
- Nightly LLM memory pipelines are back on by default (facts extraction, knowledge self-correction, weekly distillation, skill autolearn, synaptic downscaling). Conflicting facts and forgetting candidates are handed to the weekly consolidation model, replacing the mechanical monthly forgetting job.
- Mode S passes `--strict-mcp-config` and an explicit tool allowlist to the Claude Code CLI (88 → 34 tools, about 101K → 43K prompt tokens), and a per-Anima model override is no longer silently dropped.
- Agent runtime slimmed and durable task execution unified. Delegator and receiver share one task ID.
- Tool-result growth reduced: `list_tasks` returns a compact summary by default (`detail=True` for the full view), and `search_memory` caps results at 8K tokens / 600 lines.
- `heartbeat.delegation_dm_enabled` (default `true`) lets `delegate_task` skip the wake-up DM.
- Orphan reaper grace is derived from each Anima's heartbeat interval (`heartbeat.orphan_grace_multiplier` / `heartbeat.orphan_grace_min_seconds`) instead of a fixed 30 minutes.
- Codex `cached_input_tokens` are recorded as `cache_read_tokens`, and per-execution Codex usage and unknown pricing are accounted for.
- The container runs `start --foreground`; `animaworks start` falls back to foreground automatically when it is PID 1. Startup preflight warns when Mode S Animas exist but the Claude Code CLI is missing, or when running as root without `IS_SANDBOX=1`.
- `animaworks-tool task`, when run outside an Anima context, points to `animaworks send`.

### Removed

- Mode B (`AssistedExecutor`). `ollama/*` models and the legacy `assisted` mode value now map to Mode A.
- The in-process `LifecycleManager` with its inbox watcher, scheduler and rate limiter (production runs on `core.supervisor`).
- `AttentionResolver`, the goal tool and post-TaskExec goal judging, and the session-summary fuzzy match that marked tasks done.
- Retired prompts `communication_rules_s`, `hiring_context`, `meeting_chair` and `tool_data_interpretation`. Deprecated config keys `skills.promotion.auto_activate` / `require_approval_on_warn` and `heartbeat.max_messages_per_hour` / `max_messages_per_day` are dropped; existing `config.json` files still load.

### Fixed

- Chat sessions no longer grow without bound: the context baseline is persisted across resumes, an absolute ceiling triggers compaction, and overgrown sessions are recycled before resume.
- Rate guard honors the provider-stated quota reset time and treats reports from calls already in flight as concurrent instead of doubling the backoff. Codex's bare "hit your usage limit" text is classified as quota exhaustion.
- Chat SSE streams have an idle timeout, and the polling guard fails safe on stuck streams.
- Task TTL is measured from the last queue touch, so resuming an old task no longer cancels it immediately.
- Stop metadata is isolated between resumed attempts, cancelled attempts are recorded without phantom results, the owner's cancellation reason is preserved, task output is retained when completion is undeclared, and sandboxed task updates persist through the host.
- Memory: incomplete indexing is retried after transient failures, verified embeddings are reused for unchanged chunks, full graph construction stays off the retrieval path, identical knowledge searches are reused within a recall cycle, and memory rebuilds are verified and keep rollback state.
- Server: worker service readiness is separated from progress phases, worker dependencies are allowed during Anima startup, and the shutdown sequence can finish. SQLite preflight connections close before native ownership.
- Chatwork: concurrent collectors no longer die with "database is locked".
- Supervisor exports `ANIMAWORKS_ANIMA_DIR` from the Anima runner and preserves subprocess exit status during reaping.
- Provider auth is preserved when background credentials are incompatible; wrapped provider failures are routed without multiplying retries; replay guards survive outer model fallback.
- Vault shared-section values are visible to get/list, and delete is supported.
- The dev-team docs referred to the nonexistent `animaworks create`; they now use `animaworks anima create --name … --template …`.

### Upgrade notes

- On first start, the `v0140_harness_diet_resync` migration overwrites runtime `prompts/` and `common_knowledge/` from the templates, removes the four retired prompts, and maps any `"mode": "B"` entries in `models.json` to `"A"`. Local edits to `common_knowledge/` files that ship with AnimaWorks are replaced; keep custom knowledge in separately named files.
- Replace any explicit Mode B configuration with Mode A.
- Install the `tui` extra (or `all-tools`) to use the terminal chat UI.

## [0.13.0] - 2026-09-05

### Added

- Codex command hooks enforce command deny lists, including regular-expression entries, and guard recursive searches across newline and command-substitution boundaries.
- Development-team Anima templates for lead, engineer, and researcher roles.
- Configurable heartbeat outbound limits via `heartbeat.outbound_limit_enabled`.

### Changed

- Task states are now `pending`, `in_progress`, `delegated`, `done`, and `cancelled`. Legacy `blocked`/`failed` rows load as `pending`; only the running task executor may set `in_progress` through the execution path.
- Task creation through `animaworks-tool task add` writes an executable descriptor, supports `--workspace`, and rejects a foreign assignee. Task listings identify missing descriptors, and orphan cleanup prevents ledger-only tasks from indefinitely blocking work.
- Task batches dispatch concurrently. Heartbeat prompts guide Animas to resubmit their own pending work through `submit_tasks`.
- GitHub webhook handling is reduced to one notification per event. Multi-pass review passes run concurrently and superseded reviews are cancelled.

### Removed

- The `machine` tool (`animaworks-tool machine run` / MCP `machine_run`), its configuration model, and associated prompts/templates. A migration step removes the retired `machine` key from `config.json`.
- Task `deadline`, `exclusive_key`, and `unblock_check` fields, plus harness-side blocked recovery, automatic continuation, exclusion, preemption, and attention gates. The internal task API still accepts and ignores the retired deadline/exclusive-key fields for compatibility.

### Fixed

- First-Anima setup now applies the selected provider and credentials. Codex login discovers an account-visible recommended model instead of assuming a fixed model is available.
- Completing setup starts the normal runtime services; child processes use the actual server port. Bootstrap stays resumable until the profile is complete, and heartbeat/cron wait for initial setup.
- Avatar generation runs in the background while chat remains available, respects the chosen realistic/anime style and tool permissions, and updates the visible portrait without a page reload.
- Cross-process image-generation locking prevents duplicate output. Isolated background commands persist their results and completion notifications under the original task ID.
- Missing initial memory collections return empty results, and duplicate collection initialization is idempotent without masking storage failures.
- Task-runner startup, result delivery under IPC backpressure, process cleanup, cancellation, and crash recovery preserve task visibility and titles. Invalid pending-task payloads no longer crash the watcher.
- Chat streams finish cleanup in the producer context before terminal responses. Shutdown no longer starts asset reconciliation.
- Command-injection checks honor the configured enforcement mode, sandboxed Codex SSH avoids unreadable system drop-ins, and fallback error classification bounds the inspected text.
- Unit and E2E fixtures match the current task contracts, tolerate process-exit races, and serve browser assets with production-style URL substitutions. Process-monitor tests isolate unrelated image generation.

### Upgrade notes

- Update task integrations to the current state vocabulary and remove retired task fields. Existing `blocked`/`failed` ledger rows remain readable as `pending`; use cancellation with an explanation when work cannot proceed.
- Replace `machine` tool usage in custom skills and prompts. Use the supported execution modes and task-delegation tools appropriate to the workflow.
- Keep external skills in their configured host-side roots; do not place symlinks under `common_skills/` or an Anima's `skills/` directory.
- Legacy memory remains the default; Neo4j remains optional.

## [0.12.0] - 2026-08-25

### Added

#### Multi-model routing
- Router-less 3-layer multi-model routing: per-task model override at the task schema and delegation-tool layer (`delegate_task`/skill dispatch accept a `model` field, validated against `model_catalog.py` before dispatch).
- Per-message chat model override: a Cursor-style model picker lets a user pin a specific model for one chat message, wired through `chat.py`/`chat_producer.py`/`chat_models.py`.
- Multi-pass FRC review: `core/review_multipass.py` runs per-model review tasks and synthesizes a verdict, with credential isolation and server-side model validation hardening from follow-up review rounds.

#### Voice
- Streaming STT with LocalAgreement-2 partial transcripts (`core/voice/stt_stream.py`), surfaced live in the voice popup.
- Voice front lane + async `ask_anima` delegation (`core/voice/front.py`): low-latency scripted replies hand off longer turns to the full agent loop without blocking the mic.
- RTC loopback AEC enabling voice barge-in in VAD mode (`voice-playback.js`/`voice-vad.js`), with first-TTS-until-AEC-ready gating and readiness-race test coverage.
- Proactive speech: the anima can initiate voice turns unprompted, gated by new voice config schema fields.
- Pseudo-Live2D voice popup animator (`bustup-animator.js`): expression-frame compositing driven by voice/emotion state, replacing the static bustup image.
- TTS look-ahead pipeline (`core/voice/session.py`) and voice-fast mode: thinking-token suppression and task offload to keep voice turns responsive.
- Irodori TTS reading rules: emoji allowlist, yomi dictionary, and era-reading normalization for natural Japanese pronunciation.
- Continuous memory-grounded monologue while the user is away: 10s cadence with no cutoff, AI-VTuber style corner rotation, and a read-only `read_memory` tool the front lane is forced to call on memory corners (`tests/e2e/test_voice_monologue_e2e.py` observes real turns).
- Katakana readings for alphabet terms: the front lane writes `GitHub（ギットハブ）`, TTS speaks the kana while subtitles keep the spelling (`resolve_ruby`/`strip_ruby`); the front lane can also run on `azure/<deployment>` credentials from `config.json`, including gpt-5 reasoning models.

#### Memory & RAG (rag-a through rag-e)
- rag-a: eliminated inline index rebuilds from the chat runner's hot path (`core/memory/rag_search.py`).
- rag-b: IPC vector-store retry with split connect/read timeouts and parallel query execution (`core/memory/rag/ipc_store.py`, `unified_search.py`).
- rag-c: entities-repair path — corrupted entity indexes rebuild via `cli/commands/index_cmd.py` and `core/memory/entity_index.py`.
- rag-d: entity-boost matching converted to an Aho-Corasick automaton (`core/memory/retrieval/entity.py`) for O(text) alias scanning, with a benchmark script.
- rag-e (final mile): sub-second memory search across `bm25.py`, `rag/graph.py`, `rag/retriever.py`, and `unified_search.py`.
- Priming C/F optimization: BM25 and unified-search priming paths tuned for latency (`core/memory/priming/utils.py`, `retriever.py`).
- `search_memory` P1/P2 fixes: time-aware retrieval and entity-alias associative recall hardened, with a public-boundary e2e test and performance benchmark.
- Memory LLM-output parsing hardening: multi-stage parser (`core/memory/_llm_parse.py`) with locale-aware heading detection, covering consolidation, distillation, and extraction paths.

#### Skills
- External skill roots: host-side skill directories (`~/.claude`, `~/.codex`, `~/.grok`, `~/.agents`) are wired into the Skill index, with their pointer files added to the read-allow list.
- Dense (embedding-similarity) ranking wired into the skill router: rank-based top-5 bonus blended with existing sparse scoring.

#### Task & cron hardening
- Blocked-task auto-unblock mechanism (`core/blocked_recovery.py`): time-based recovery for blocked tasks that still pass a liveness check.
- Task-completion hardening: blocked-reprobe containment, recovery-path separation, orphaned-task repair, and a stale-task scoreboard fragment surfaced in prompts.
- Cron fire assurance: cron registration visibility, persistent fire-audit logging (`core/memory/cron_logger.py`), and heartbeat back-fill for unterminated cron runs.

#### Model fallback & execution
- Quota-exhaustion error classifier extended to Cursor Agent and Gemini CLI executors (`core/execution/cursor_agent.py`, `gemini_cli.py`), deciding auth-task failure from `error_category` rather than raw text.
- Fallback-lane completion: three-path separation (primary/fallback/pending) hardened across the agent cycle, heartbeat, inbox, and messaging layers.
- Fallback-classify guard: `rate_guard.py` and `model_config.py` gained stricter fallback-eligibility classification to avoid misrouting non-quota errors.
- Agent SDK failures now propagate to the fallback path instead of being swallowed (`ef7b2d94`), and chat model fallback exhaustion is surfaced instead of retried indefinitely (`dce0b97a`).

#### Integrations
- Google Calendar: `get`/`update`/`delete` event actions added to `core/tools/google_calendar.py`.
- Google Sheets: write support (`core/tools/google_sheets.py`).
- Gmail: draft listing, fetch, and in-place editing (`core/tools/gmail.py`), gated behind the action-memory permission gate.

#### DeepSeek execution
- Proactive context compaction, overflow recovery, and thinking-token wiring for DeepSeek via LiteLLM (`core/execution/_litellm_context.py`, `_litellm_streaming.py`), with expanded default model config.

#### PR pipeline
- Persistent conflict reminders and full-text comment dispatch for stalled PRs (`server/github_gateway.py`, `scripts/pr-review-dispatch.py`).
- Fix-request detection gated on an explicit mention or `CHANGES_REQUESTED` review, avoiding false-positive re-alerts.

#### Anima runtime & policy
- Anima repository/file-access policy aligned with the write-access charter (`core/file_access_policy.py`, `docs/specs/write-access-charter.ja.md`), simplifying the credential-resolver path.

#### Chat & CLI
- Bare URLs in plain-text chat bubbles are now linkified (`render-utils.js`).
- Native `animaworks demo` CLI command (`cli/demo.py`) replaces the Docker-based demo flow.

### Changed

- Foreground command timeout default raised from 30s to 120s (`core/tooling/handler_files.py`), reducing false timeouts on longer shell operations.
- Librarian hidden from the pixel workspace scene layout; its MCP config moved to `.mcp.json` (`awlib`).

### Removed

- `completion_gate` tool and enforcement mechanism removed entirely (Mode A retry injection, Mode S Stop hook, marker IPC, and related templates/tests).
- Docker-based demo (`demo/Dockerfile`, `docker-compose.yml`, `entrypoint.sh`) removed in favor of the native `animaworks demo` command.
- Team-design common-knowledge templates (coo/corporate-planning role checklists, injection templates, machine docs) retired as unused scaffolding.

### Fixed

#### Voice
- Self-loop bug where the mic picked up the anima's own TTS output, cutting off replies mid-sentence.
- Residual TTS echo still tripping the VAD: playback-time barge-in now requires sustained high-confidence speech, then pauses (not stops) and asks the server for an STT verdict — self-echo (text similar to recent TTS) resumes playback.
- Voice front lane promising work (「確認しておきますね」) without emitting the `ask_anima` tool call; prompt restructured so requests reliably delegate while small talk does not.
- Monologues piling up while the browser was still playing the previous one: the idle watcher now paces self-turns by estimated client playback end (`proactive_lead_sec`), not synthesis end.
- VAD misfire leaving the mic stuck open, and a related turn-interruption bug from misfire during an active turn.
- Two causes of silent voice responses: thinking-token exhaustion and misfire-triggered turn cancellation.
- Proactive speech failing to fire on a silent mic input.
- Voice barge-in gated on playback AEC readiness to avoid a startup race.

#### Memory & task safety
- LLM-output regex hazards: SSE `<think>` stripping, verdict parsing, and heading detection hardened against locale and formatting variance (4 fixes across `_anima_messaging.py`, `emotion_tag.py`, `chat_emotion.py`).
- Legacy non-object credential payloads now rejected instead of silently accepted.
- Blocked-task checkless auto-resume removed — blocked tasks now fail closed instead of auto-resuming on a timer without a liveness check.

#### PR pipeline & cron
- `pr-review-dispatch.py`: fix-request stale-comment warnings and conflict-follow-through reminders now persist correctly across re-checks.
- Cron `START` log write moved to after lock acquisition, and a conflict-marker guard added to CI and the pre-commit hook.
- Chat stream now releases correctly on IPC disconnect, preventing a stuck stream lock and enabling Irodori TTS recovery.

#### Integrations & execution
- Gmail token-persist failure no longer kills an otherwise-successful token refresh; sandboxed animas can now read the message cache read-only and refresh Google Calendar/Tasks tokens without a writable data dir.
- `TypeError` avoided when a CLI-auth override clears `api_key_env`.
- `mcp` pinned to `<2` as a direct dependency so `pip install` honors the constraint transitively.
- Translation-helper name shadowing avoided in a supervisor/execution path.

#### CI & tests
- E2E suite recovery (9 failing tests) across embed centralization, episode dedup, heartbeat decomposition, and remake-assets coverage.
- CI test-compatibility and stabilization pass across the unit/e2e suites (ruff formatting, import sorting, i18n hardcode baseline adjustments) merged into a single maintenance sweep.

## [0.11.0] - 2026-07-28

### Added

#### Model fallback & execution
- Quota-exhaustion fallback: QUOTA_EXHAUSTED detection with automatic model switching via `fallback_models` (`"mode:model"` entries, default off), wired into chat, heartbeat, cron, and inbox paths, with `quota_block_seconds` cooldown and `model_fallback` activity-log records.
- Company-pinned GitHub push identity: `github_identities` (company → account) resolves a process-local token and injects `GH_TOKEN` into all executor environments, isolating pushes from shared `hosts.yml` active-account drift. Token values never appear in logs or exceptions.

#### PR & CI stall alerts
- Automatic alerts for unattended PR change requests: external CHANGES_REQUESTED reviews, unresolved threads, and fix-request comments are tracked; stalls warn the assignee and escalate, on a 15/30/45/60-minute ladder (tunable via `PR_STALE_*_HOURS`).
- Persistent re-alerts for CHANGES_REQUESTED and failing CI: warnings repeat until the review is dismissed/resolved or CI turns green — a follow-up commit alone no longer silences them.
- Blocker-entry close reminders for resolved approval callbacks: resolve() injects a close instruction and recent resolved approvals are re-surfaced in prompts (`heartbeat.resolved_interaction_reminder_hours`, default 48).

#### UI: org chart, activity timeline & chat
- Anima management merged into the home org chart: unified status (health dot, status, uptime), per-card menu with process controls and detail view, 10-second status polling; animas outside the chart appear in a dedicated section.
- Activity swimlanes: unlimited parallel stacking via greedy interval coloring (replacing the 2-row "+N" overflow), plus automatic page chaining with generation tokens to discard stale responses.
- Chat icon rail: the selected anima is emphasized with an accent ring and background tint; unselected avatars are dimmed (streaming/unread exempt).

#### Workspace & tooling
- Workspace alias normalization: names with case/format variations resolve by unique casefold+alphanumeric match; failures always return the registered alias list as structured suggestions in `delegate_task`/`submit_tasks` errors.

### Removed
- machine tool exposure removed from system prompts and tool-guide templates (fleet-wide usage was zero while imposing per-session overhead); the module ships as-is but execution is blocked by permissions deny.

### Fixed

#### Memory & RAG reliability
- vectordb corruption hardening: idempotent WAL mode for Chroma SQLite, store close/reset serialized behind a writer-priority RW gate (closing the close-during-write race behind repeated page-leaf corruption), new `anima_stop_timeout` (default 60s) to reduce SIGKILL on normal stop, and a `rag-repair-status` CLI that exits non-zero on repair stalls.
- False-corrupt latch: `quick_check` failures are re-verified before latching (timeout is no longer treated as corruption), startup re-checks after a repair signal instead of permanently latching on transient errors, `store_init_failed` is persisted as a supervised-repair signal, and latches are visible via worker `/status` and the repair-status CLI.

#### Sandbox & git write access
- codex sandbox: explicit write rules for `.git` under write roots override codex's built-in read-only remount, fixing EROFS failures on `git worktree`/commit operations; generalized to linked worktrees (gitdir/commondir resolution) across all three permission paths, with a forbidden-ancestor guard rejecting gitdir pointers that resolve into runtime data or denied roots.

#### Communications & task tooling
- Open channels gained a company scope, fixing the total posting/reading failure on #general-style channels after the company split; boundary checks now run members → company → explicit error, with idempotent migration via `channel_company_defaults`.
- `list_tasks` is now exposed in all modes (unified tool list and MCP server) and OVERDUE aggregate rows carry a task_id, unblocking animas from acting on overdue tasks.
- `delegate_task` internal-API fallback hardened: connect/read timeouts split with one retry, atomic-write failures included in fallback triggers, and the server URL injected explicitly into MCP environments.

#### Chat & UI
- Thread UX: conversations no longer render empty for pre-tagging threads (fallback restore from `state/conversations/`), new threads sort to the top of the selector, and threads idle for a week auto-archive (restorable).
- Org-chart card menus no longer hide behind neighboring cards; anima tab touch styles completed.

## [0.10.0] - 2026-07-23

### Added

#### Company (first-class)
- Company as a first-class concept: core boundary enforcement, company management CLI, and company export workflow.
- Org-chart company grouping and company-colored avatar rings on anima icons.

#### Mode X (Grok Build CLI)
- Mode X engine (Grok Build CLI): executor, mode resolution, cycle wiring, credential family, CLI display, and available-models API.
- Sandbox enforcement for Mode X and progress-based (sidecar) timeouts instead of pure wall-clock limits.

#### Background execution
- Background TaskExec worker pool for true parallel workers within a single anima, with sibling-worker activity exposure.
- Parallel activity timeline visualization, including lane layout for concurrent tasks.

#### Memory hygiene & retrieval
- Memory hygiene pipeline: mechanical cleanup (episodes retention, short-term dead-thread GC, facts lock cleanup), unified archive naming with RAG reindex, hygiene reports, and an autonomous anima cleanup layer.
- Memory search improvements: trigger fidelity through backend retrieve/get_recent_facts (P0), time-aware retrieval (P1), entity-alias associative recall (P2-A), and low-confidence iterative retrieval (P2-B).
- Context-aware chunk indexing (date, title, and heading headers on episodes/knowledge).
- RAG index gap-fill: cold-start catch-up, daily facts indexing, and skills sparse fallback.
- Default `current_state.md` auto-trim (8,000 characters) and restored autonomous cleanup prompts (i18n).

#### Anima merge
- Resumable multi-phase anima merge: snapshot, attachment/index rebuild, external reference rewrite, verify/tombstone, and finalize.

#### Sandbox & file policy
- Per-anima file read deny roots with host-boundary hardening.
- Sandbox EROFS fallbacks: `create_anima` and company-boundary checks via host internal APIs.

#### Integrations & messaging
- Zoom RTMS meeting listener (transcript ingest gateway), OAuth completion page, and `zoom-meeting-scribe` common skill (ja/en/ko).
- GitHub webhook-driven PR review dispatch, bot FRC verdict forwarding to the dispatcher anima, and review convergence rules in the dispatch prompt.
- External-tasks widget on real data: fault-isolated collectors for GitHub, Slack, Chatwork, and Gmail; JSON snapshot store; store-backed API job; freshness/health UI with XSS-safe links and i18n.
- Plain-text `@anima` mentions in Slack channels delivered directly to the inbox.

#### Credentials, vault & models
- Config credentials vault references/migration and vault restoration CLI; Neo4j extraction uses the hardened legacy resolver with trusted credentials.
- Skill promotion auto-path wiring and Curator report consumption loop.
- `background_thinking_effort` for HB/cron; Codex gpt-5.6 effort passthrough with longer idle timeouts; Mode A entries for qwen3.6-27b/35b.

#### UI, auth & observability
- Memory graph and calendar APIs with matching browser UI; server-side anima avatar thumbnails (`?size=S|M|L`).
- AuthUser-centric user management UI and guards against shared/users anima contamination.
- SPA `#/setup` removed into `#/settings`; prompt configuration unified as markdown files.
- Cycle-correlated logging, dedicated `errors.log`, and secret redaction (including frontend pass-through).
- LLM error classifier with fleet-wide rate guards; Mode A/B loop hardening (in-loop retry, empty-response recovery, runaway guards).
- Menu consolidation and dashboard restructure; Anima list upgraded to an avatar-rich layout.
- Anima detail tabs for process, schedule, memory, and assets (standalone Process / Server / Memory / Assets pages redirect into Anima detail or Dashboard).
- Settings page split into four tabs (general, activity, API/auth, users).
- Activity SVG swimlane timeline (1h/3h ranges), Now board with live tool ticker, and session replay view (chat-style group playback with live follow).
- Chat working mini-indicator above the input while tools run.

#### Runtime controls & budgets
- Per-anima monthly token budget (`token_budget_monthly`).
- Frequent-cron auto-disable guard (`cron_guard`).
- Activity and token-usage webhook event export (`event_export`).
- Per-anima `heartbeat_enabled` for event-driven mode (periodic HB only; applied in supervisor scheduler as well).

#### Messaging & identity
- Chatwork identity: per-anima identity model with grants-based token delegation (no shared token reuse).
- Messenger rejects posts to nonexistent channels (no implicit channel create).

#### Sandbox & delegation
- Sandbox EROFS fallback for `delegate-task` via host internal API (`/internal/delegate-task`), including TaskPersistenceError trigger path.
- Model write access allowed under own-company `companies/<company>/shared` for in-company shared workspaces.
- Sandboxed approval requests persisted through the server API (MCP interactive path).

#### Memory, RAG & housekeeping
- Episode memory naming unified to date-prefix form; hygiene auto-archives non-conforming files.
- `embedding_max_seq_length` config and longer embedding HTTP timeouts for ruri-v3-class models.
- Tool-prompt DB automatic migration on startup.
- TaskBoard orphan-metadata reconcile/housekeeping (auto-archive orphans, purge stale metadata, sync on terminal status).
- PR-merge conflict auto-detection in pr-review-dispatch.
- External-tasks collection enabled by default.

### Changed

- Removed experimental AI brainstorm and team-builder features.
- Consolidation uses fewer LLM calls and improved sleep/dormancy decisions; merge-candidate MUST language relaxed to autonomous judgment.
- Board Slack outbound sync empty whitelist is deny-by-default; GitHub webhook site-specific values externalized.
- Internal host/org names anonymized; environment-specific paths removed from deploy templates and scripts; packages/Docker ship runtime templates.
- Parallel timeline lane construction performance improved.

### Removed

- Activity Report page and daily LLM narrative generation (superseded by the swimlane timeline / Activity views).

### Fixed

#### Streaming & chat UI
- Streaming responses no longer vanish when an orphaned `</think>` tag appears mid-stream.
- Frontend no longer drops message body when inline tool-call JSON is mixed into content.
- Streaming hang detection is progress-aware instead of pure wall-clock.

#### Sandbox, deny policy & company boundaries
- Nested deny roots folded/aggregated; file deny bypasses closed; trusted memory archival and cached/primed deny sources protected; npm cache isolation.
- `call_human` notification mapping preserved inside the sandbox (Slack replies were ignored); Codex engine runnable under sandbox EROFS.
- Board company boundary enforcement and archive paths excluded from indexing.

#### Memory, RAG & consolidation
- Over-compression mitigations: hygiene summary compression disabled; superseded archive deletion uses move time (`max(mtime, ctime)`).
- Vector self-heal and write path: break transient reset storms, defer writes during repair, avoid false-positive rebuilds that disconnect chat, escalate repeated failures, preserve shared index hashes, aggregate failure logs, throttle/backoff after worker 503/500.
- Memory-system audit fixes across consolidation, priming, retrieval, short-term, and FileWatcher (supersede penalty, reconsolidation, min_score-on-rerank, dense/sparse split, BM25 dirty, finalize cursor, abandoned-session episodes, and more).
- Memory leaks fixed (thread leaks, permanent background-task result retention, unbounded vector-worker queues); full rebuilds include facts; continuous upsert failures quarantine the bad file.

#### Supervisor lifecycle
- Per-anima lifecycle lock (concurrent `stop_anima` no longer raises `KeyError`); disabled animas blocked from start/wake/respawn and inbox processing.
- Shutdown hardening: refuse start while shutting down, barrier for in-flight starts, skip failure/restart machinery during shutdown, 409 when `/start` does not register, defensive non-dict `status.json`.

#### Credentials, vault & merge verification
- Vault encryption restored with guarded migration; zero-byte post-migration `credentials.json` treated as empty; no-op Slack board mapping saves skipped.
- Anima-merge VERIFY probes hardened; Grok ACP StreamReader limit 16 MiB; `mcpServers` env uses EnvVariable form.

#### Runtime pressure, bootstrap & distribution
- Fleet memory pressure: MCP subprocess model-explosion OOM controlled on three routes; duplicate background task execution guarded.
- Bootstrap guidance and Claude Code credentials corrected; runtime templates in packaged installs; data-dir-scoped duplicate server detection; long IPC paths fall back to TCP; hard-coded OneDriveBiz path replaced with `ANIMAWORKS_ABCONFIG_PATH`.
- Inbox/send reliability: unknown-sender quarantine, empty task-completion notifications skipped, human sender resolution for `send`.
- Neo4j extraction endpoints not trusted from `status.json`; Max auth route and engine allowlist after cc-router/Gemini cleanup; machine input validated before engine availability.
- Shared template incremental sync restored; webhook receive paths excluded from auth middleware; stale e2e/unit tests updated for current config.

### Security

- Per-anima file deny roots and nested-deny aggregation reduce cross-anima filesystem exposure.
- Company boundary enforcement in core, Board, and sandbox host-side fallbacks.
- Credential vault migration/restoration path hardened; Neo4j extraction endpoints not taken from untrusted status fields.
- Log and UI secret redaction; internal hostnames, org names, and environment-specific paths removed from the public tree.

## [0.9.2] - 2026-06-19


### Fixed

- Updated Codex Mode C tests to mock the optional `openai-codex` SDK when the `codex` extra is not installed, restoring the main CI path for the default `animaworks[all-tools]` test install.
- Isolated the Channel E priming integration test from unrelated memory retrieval channels so it no longer attempts slow RAG/embed work under the unit-test timeout.

## [0.9.1] - 2026-06-19

### Fixed

- Moved Codex SDK/CLI prerelease dependencies out of the default package install path so `uv pip install animaworks` resolves without `--prerelease allow`.
- Removed the `codex` extra from `animaworks[all-tools]` because the upstream Codex SDK currently depends on an alpha CLI binary. Install `animaworks[codex]` explicitly when Mode C is needed.

## [0.9.0] - 2026-06-19

### Added

#### Memory & Retrieval
- Unified legacy memory retrieval across `search_memory`, priming, and backend search paths.
- Legacy atomic facts, fact reconciliation, temporal validity, entity registry, and entity-aware graph expansion.
- Long-term BM25, query expansion, access boost, temporal boost, confidence gating, and freshness metadata for memory results.
- LoCoMo retrieval diagnostics, fact index ablations, multihop retrieval orchestration, and standard baseline artifacts.

#### RAG & Vector Reliability
- Atomic build-then-swap RAG repair rebuilds that keep the live vector database available until replacement.
- SQLite `quick_check` gating so transient Chroma/vector-worker errors do not trigger destructive repair loops.
- Vector-worker recovery for latched per-Anima store initialization failures.
- Startup RAG preflight progress tracking and a startup progress page while heavy indexing or repair runs.
- File watcher deletion cleanup so removed memory files also remove stale vector chunks.

#### Runtime Operations
- GPU device configuration, GPU failure detection, CPU fallback, and a GPU power guard script for high-load local deployments.
- Runtime temporary-file inspection and cleanup commands via `animaworks tmp list` and `animaworks tmp clean`.
- One-shot runtime cleanup and invalid episode quarantine scripts for operational maintenance.
- CI auto-fix loop tooling for local SWE-style repair runs.

#### Codex Mode
- Mode C migration to the Codex App Server SDK event stream.
- Codex reasoning summaries and plan updates surfaced through the existing chat thinking stream.
- Codex YOLO runtime refresh command for Codex-mode Animas.

### Changed

- This is a stability-focused release for the legacy memory backend, RAG/vector-worker path, and supervisor startup behavior; Neo4j remains experimental and opt-in.
- Local NLI and cross-encoder reranker execution now default to CPU through the `gpu` config section, while embedding GPU behavior preserves `rag.use_gpu` compatibility.
- Startup repair is restricted to evidence-backed corruption suspects instead of broad rebuilds from stale or ambiguous signals.
- RAG repair, daily indexing, and vector-worker resets now coordinate around active repair locks and health checks.
- Consolidation and session finalization now preserve source chunks, daily episode notes, current state, and post-processing even when parts of the pipeline fail.
- Chat history loading, collapsed activity rendering, and thread scrolling behavior were hardened.

### Fixed

#### Stability
- Prevented one corrupt Anima vector database from causing worker-wide vector outages.
- Prevented `Failed to get segments` and file-descriptor exhaustion symptoms from being treated as confirmed database corruption when SQLite health checks pass.
- Fixed vector-worker file-descriptor exhaustion and stale native handles.
- Prevented post-rebuild thundering herd indexing from starving or killing runner processes.
- Hardened Anima startup against RAG vector backpressure and made the parent startup acknowledgement gate opt-in for compatibility.
- Preserved busy cron/task progress through ping timeouts and supervisor health churn.
- Prevented already-running systemd starts from entering restart loops.
- Finalized heartbeat streaming journals on all paths and discarded empty recovery artifacts.

#### Memory & Consolidation
- Fixed stale RAG chunks after watched file deletion.
- Fixed long-term BM25 indexing and rebuild coverage.
- Fixed fact extraction observability and failure handling so extraction errors remain non-fatal.
- Fixed knowledge self-correction, forgetting effectiveness, neurogenesis merge source preservation, and consolidation timeout de-duplication.
- Fixed common-knowledge keyword scope and fallback behavior.

#### Codex & Execution
- Restored Codex YOLO runtime defaults.
- Routed consolidation, helper, and LoCoMo judge credentials through the configured credential paths.
- Deduplicated completion references and skill usage references by canonical path.

#### UI / Docs / Tooling
- Fixed chat activity collapse, history scrolling, and hidden thread history loading.
- Added runtime bloat retention safeguards and broader docs drift guards.
- Synchronized Korean reference templates with CI expectations.

### Upgrade Notes

- Python 3.12 or 3.13 remains the supported runtime range. Python 3.14 is still risky because of ChromaDB compatibility.
- Existing `rag.use_gpu` embedding behavior is preserved. New local NLI/reranker defaults are CPU unless explicitly changed in the `gpu` config section.
- Existing legacy memory data is used in place; no manual migration is required for normal upgrades.
- Neo4j remains experimental and must stay explicitly enabled where used.
- Run `animaworks tmp list` before and after upgrade on long-running hosts if runtime disk usage has grown.

## [0.8.0] - 2026-05-22

### Added

#### Memory & Neo4j
- Neo4j memory backend foundation: entities, facts, temporal attributes, graph schema, search, and backend abstraction
- Hybrid memory search with BM25, vector search, graph BFS, RRF, reranking, and all-scope search
- Bi-temporal memory search using `valid_at` filters and boosts
- Fact/entity extraction pipeline with contradiction-based invalidation and entity resolution
- Community detection and graph context injection for Priming
- Memory migration CLI with backup, checkpoint, and rollback support
- LoCoMo benchmark adapter and evaluation tooling for memory quality comparisons
- Per-Anima memory backend switching

#### RAG Reliability
- RAG auto-repair and supervised repair lifecycle
- Worker-only ChromaDB access through the vector worker to avoid unsafe multi-process native access
- Recovery for missing ChromaDB collections and wiped vectordb
- CPU fallback when CUDA probing fails during embedding model load
- Serialized native vector operations to reduce ChromaDB HNSW corruption risk

#### Skills
- Enhanced `SKILL.md` loader/index compatible with Hermes-style skills
- Skill usage tracking and metrics
- SkillIndex integration into the prompt builder and ToolHandler
- Skill hub importer, skill curator lifecycle, quarantine, trust gates, and promotion pipeline
- Explicit skill activation backend and activation rendering
- Procedure skill promotion pipeline and autonomous skill lifecycle
- Skill-backed cron context
- Legacy flat skill migration into trusted skill bundles
- Hermes and OpenClaw skill migration importers

#### TaskBoard & Work Management
- TaskBoard SQLite projection foundation
- TaskBoard API, dashboard UI, summary projection, stale housekeeping, and attention resolver
- Task execution gating with TaskBoard attention
- Persistent goal loop and goal judgment
- Workspace access grant tool

#### Workspace Replay
- Workspace replay foundation, semantic events, and replay narrative UI
- Semantic replay support for the activity timeline and workspace visualization

#### Execution & Runtime Isolation
- Runtime session isolation for chat, non-chat, consolidation, and execution lanes
- Agent session lane isolation and duplicate `submit_tasks` guard
- Auto-approval for AnimaWorks MCP tools in Mode C
- Action-aware priming for Mode S and action memory gate for Mode C
- PreCompact hook to block unsafe SDK auto-compaction
- Azure OpenAI support for Codex mode
- Config-level default model fallback and smarter credential/mode resolution

#### Supervisor & Bootstrap
- Bootstrap lifecycle repair and complete bootstrap repair command
- Better scheduler/cron health detection, including expected-fire gating and a 24h no-execution window
- Inbox TTL hygiene and failed-message retry/skip protection
- Board outbound sync whitelist
- Reverse-proxy sub-path deployment via `base_path`

#### Community Contributions
- Merged external contributor fixes:
  - #167: schedule parser day-of-week wraparound handling
  - #177: base-path template literal fix
  - #185: cron health no-execution window widened to 24h
  - #186: PPC reference guidance for automation projects

### Changed
- Memory architecture now supports both legacy and Neo4j-backed operation
- Priming can now include graph/community context and memory pointers
- Skill handling moved toward explicit activation, trust, quarantine, promotion, and bundled `SKILL.md` structures
- `submit_tasks` is gated to explicit background sessions to prevent duplicate work
- Tool and action behavior rules are synchronized across behavior templates, action memory, and skill rules
- Cron health warnings are softer for low-frequency daily/weekly crons
- Documentation and README content updated for the current memory architecture

### Fixed

#### Stability
- Fixed Claude/Codex subprocess cleanup and SDK drift handling
- Fixed chat cache directory configuration
- Fixed Agent SDK missing session ID guard
- Fixed consolidation credential resolution and session contamination
- Fixed startup idle compression blocking readiness
- Fixed heartbeat crash recovery polluting conversation state
- Fixed repeated chat session responses
- Fixed multiple silent `except: pass` paths by logging debug details

#### Memory & RAG
- Fixed Neo4j schema inconsistencies, Cypher group scope, idempotent ingest, and query-aware retrieval
- Fixed vector collection recovery and ChromaDB access safety
- Fixed graph retrieval and all-scope search edge cases
- Fixed stable defaults for the legacy memory backend
- Fixed RAG repair recovery and vector worker isolation

#### Skills
- Restored flat skill compatibility
- Fixed skill usage event recording
- Fixed skill hub source fetching, staging bounds, HTTPS enforcement, and lock rollback
- Fixed skill curator and autonomous skill lifecycle review gaps
- Fixed trusted skill actor derivation in tool paths
- Fixed legacy scalar skill source metadata handling

#### Task & Supervisor
- Fixed TaskBoard execution gate review issues
- Fixed snoozed batch task suppression behavior
- Fixed task completion notification limits
- Fixed scheduler cron health false positives and no-execution false alarms
- Fixed pending task and attention handling regressions

#### UI / API
- Fixed base-path TaskBoard access
- Fixed workspace replay hardening issues
- Fixed setup wizard shared assets
- Fixed Slack send whitelist policy and outbound routing feedback
- Fixed media proxy and frontend test regressions

### Documentation
- Updated memory docs in Japanese and synchronized foreign-language memory documentation
- Added implemented issue/review documents for major lifecycle changes
- Added common knowledge updates for action rules, task delegation, memory, and PPC handling guidance
- Updated README files and feature/API/CLI documentation

### Internal
- Added CI workflow updates and broad test coverage for memory, skills, TaskBoard, replay, runtime isolation, and RAG repair
- Added benchmark artifacts and LoCoMo evaluation results
- Large refactors across memory, skills, prompt building, ToolHandler, supervisor, and server routes

## [0.7.0] - 2026-04-21

### Added

#### Discord Integration
- Discord連携を追加 — Gateway Bot + Webhook + チャネル同期 + UI (#156)
- per-channelリードAnima — `channel_members` の先頭メンバーがチャネル担当
- 全ロールテンプレートのデフォルト外部ツールにDiscord・Notionを追加

#### Slack Enhancement
- Slack受信メッセージにチャネル名・宛先注釈・observe intentを追加
- Board→Slack双方向同期を有効化
- Slackアバター自動同期 + 自動返信にAnimaアイコン表示
- XSERVERへのSlackアバター自動アップロードとicon_url自動解決
- `AVATAR_URL__` で .env 経由のSlackアバターURL対応
- `default_anima` のみチャンネルメッセージに自動応答
- 限定チャンネル対応 + Shared bot fallbackガード

#### Execution & Models
- MICRO tier + compact_comm ツールプロファイル追加（8Kコンテキストモデル対応）
- Gemma 4 モデルサポート追加（Mode A、コンテキストウィンドウ、ベンチマーク）
- nanoGPT を LLM プロバイダとして追加
- Codex サブスクリプションモデルをモデルピッカーに追加
- ロールベースのローカルLLMプリセットを追加
- Anthropic サブスクリプション認証、Claude Code CLI検出、Diffusersローカルバックエンド追加

#### TaskExec & Agent
- TaskExec にフルコンテキストシステムプロンプトを付与（Minimal → Full）
- TaskExec からの Agent/Task サブタスク生成をブロック

#### Notification
- `call_human` にインタラクティブモード追加 — チャネル横断の承認ボタン

#### Memory & Prompt
- S-mode アイドルコンパクションをactivity_log + セッション破棄ベースにリライト
- Inbox (DM) の Priming とプロンプト構築をChat同等に強化

#### Usage & Dashboard
- Usage ダッシュボード、Usage Governor、マルチプロバイダ対応追加
- nanoGPT usage をダッシュボードに追加（3カラム: Claude / OpenAI / nanoGPT）
- Runway・着地予測・Refresh ボタンをダッシュボードに追加
- Usage Governor に時間比例のウィークリー使用制約を追加

#### Image Generation
- IP-Adapter Face Reference サポートの改善（全画像生成バックエンド対応）
- Face Reference 画像の直接インポートオプションをアセット管理に追加
- remake-preview にStepsスライダー追加（品質/速度のユーザー制御）
- Diffusers IP-Adapter で OpenCV による顔検出・クロップ
- PIL高速パス（低VRAMでvibe reference利用時にSDXLスキップ）

#### CLI & Audit
- `animaworks anima audit` に `--date` オプション追加（単日クエリ）
- 日本語/エイリアス名でのAnima解決をサポート

#### UI
- Anima 詳細エディタ、パラメータ化ルート追加
- 権限UIにパス別read-onlyトグル追加
- チームビルダーに8つの新ロール追加・OpenAIモデルリスト拡張
- Web検索（DuckDuckGo）、アセットfullbody-onlyモード追加

#### CI/CD
- PyPI publishing ワークフロー追加（Trusted Publishing）

### Changed
- Agent/Task ツールをハードブロック方式に変更（intercepting to pending → hard-block）
- `animaworks anima audit` をレポートモードに統一（サマリーモードを廃止）
- Anima name regex が日本語エイリアス・助詞（は、に、を等）に対応

### Fixed

#### Supervisor & Background
- Consolidation を busy_hang 検出から除外、cron command timeout を追加
- 全cronジョブ登録に `misfire_grace_time=600` を追加
- Consolidation IPC タイムアウトを600秒→1800秒に延長
- Phase B でモデルをオーバーライドする際のexecutorスワップ修正
- `DEFAULT_CONSOLIDATION_MODEL` から `anthropic/` プレフィックスを削除
- `supervisor.stop()` の NoneType poll エラーガード
- 不審な・POSIXのみのcronコマンドをWindowsでブロック

#### Slack
- `default_anima` 欠損時に利用可能botへのフォールバック
- Slackチャネル同期で missing_scope をdebugレベルに引き下げ
- Slackアイコン URL解決の強化（不正テンプレート・非httpスキーム対応）+ 3層アイコンURL設定追加

#### Discord
- inbox処理中の `discord_channel_post` ブロック（重複防止）
- Discord auto_reply 指示の強化（重複投稿防止）
- Guild の `#dm-*` チャネルをDMとして扱い `intent=question` をルーティング
- `discord_channel_sync` の None チェック修正

#### Image Generation
- IP-Adapter 使用後の UNet `encoder_hid_dim_type` 復元
- SCRFD出力パースをInsightFace ONNX形式に対応（2-D shape、RGB→BGRチャネル順序修正）
- IP-Adapter の毎回リロードでFace Reference安定性向上
- remake-preview 中のアバター上書き防止（リトライフィードバックループ解消）
- low-VRAM ステップキャップを10→25に引き上げ（顔品質改善）
- LLM プロンプト合成に45秒タイムアウトを追加
- remake-preview セッション中のアセット再調整をスキップ

#### Prompt & Priming
- TIER_MICRO で Priming をスキップ
- MICRO tier 境界を8192コンテキストウィンドウに調整

#### Governor
- Governor notify で Messenger API 使用を修正、i18n subject追加
- Heartbeat レイヤー違反の削除、Ollama プリセットガード追加
- PR #149 機能のセーフデフォルト適用 (#153 #154 #155)

#### Other
- Brave Search バックエンド復元（DuckDuckGo フォールバック付き）
- `pyproject.toml` セクション順序とPEP 639準拠修正
- サイレント `except Exception: pass` をlogger.debugに置換

## [0.6.3] - 2026-04-02

### Added

#### UI
- Dashboard・Workspaceチャットに KaTeX 数式レンダリングを追加（KaTeX 0.16.44 + marked-katex-extension 5.1.7）

#### Templates & Documentation
- `anatomy/essentials.md` を追加 — AnimaWorks全体像を1ページで俯瞰するガイド（実行パス、Heartbeat/Cron、マシン、チーム設計、記憶、コスト最適化）。`[IMPORTANT]` マーカーでRAG優先ブースト（ja/en/ko）
- `00_index.md` に「Start Here」セクション追加、`common_knowledge_hint.md` にessentials.md参照を追加
- team-designテンプレートを大幅拡充 — 法務（Legal）・財務（Finance）・トレーディング（Trading）・営業＆マーケティング（Sales & Marketing）・COO・経営企画（Corporate Planning）・カスタマーサクセス（Customer Success）・インフラ（Infrastructure）・秘書（Secretary）の9チーム追加（ja/en/ko、各ロールの injection/machine/checklist 付き）
- `org-chart-template.md` 追加 — 組織図テンプレート
- `team-design/guide.md` を新チームパターンで更新

### Fixed
- TaskExec誤完了を防止 — error/cancel/expired状態の検出、cancelled/expiredセンチネル値の正しいキューステータスへのマッピング、ストリーミングエラーチャンクの追跡、serial batchの `failed_dependency` パスでの `_sync_task_queue` 呼び出し漏れ、fuzzyマッチの最小文字数チェック（8文字）を追加 (#145)
- 非Anthropicクレデンシャル使用Animaでconsolidation時にモデルだけ上書きしAPIキー/ベースURLが元のまま残る問題を修正 — `_resolve_consolidation_credential()` でプロバイダ別クレデンシャルを正しく解決

## [0.6.2] - 2026-03-30

### Added

#### Memory & Search
- `search_memory` に `activity_log` スコープを追加 — 直近3日間の行動ログをBM25キーワード検索可能に。`scope="all"` 使用時はベクトル検索結果とRRF（Reciprocal Rank Fusion）で統合
- `search_memory` に `skills` スコープを追加 — スキル・共通スキルをベクトル検索可能に
- 人間フィードバック・好み情報の `write_memory_file` 自動保存を強制化

#### Completion & Quality
- `completion_gate` ツールを全実行モード（S/A/B/C/D/G）に追加 — 最終回答前の完了チェックリスト検証
- Mode S: Agent SDK Stop hook による直接チェックリスト注入
- Mode A: マーカーファイル方式で未呼び出し時に1回リトライ強制

#### Consolidation
- 2-phase multipass consolidation — tool_result全文を活用した高精度エピソード抽出 + エラートレース分析
- Phase A: activity_logを時間チャンク分割 → LLM one-shotでエピソード抽出 → マージ・重複除去
- Phase B: エラートレース分析（error + failed tool_result 収集・要約）→ 知識抽出・procedure自動生成

#### Organization & Delegation
- 委譲タスクのPriming表示 + 部下からの自動同期（`sync_delegated`）
- スーパーバイザーの `state/plans/` 読み取りアクセスを許可
- cross-Anima 書き込み境界ガイダンスをプロンプト・common_knowledgeに追加

#### External Integrations
- Discord連携ツール追加（REST API v10）— メッセージ送受信・チャネル操作
- Slackユーザーメンション解決をインジェスト時に実行 + システムアノテーション付与 + intent="question" 即時トリガー最適化
- `call_human` スレッド返信時の intent='question' 自動設定

#### Assets & UI
- Animaアセットにアイコン追加・個別再生成・fullbodyアップロード対応 (#141)
- セッション境界での `current_state.md` 自動アーカイブ (#143)

#### Templates & Documentation
- team-designテンプレート追加・machine関連ドキュメントを `operations/machine/` に統合
- machine-tool-usageをロールベースワークフローガイドに再構成
- skill-creatorを Use-when ガイド + `lint_skill.py` で刷新

### Changed
- `skill` ツールを廃止し `read_memory_file` に統合 — スキルカタログはシステムプロンプトに直接表示、`read_memory_file(path="common_skills/.../SKILL.md")` で全文取得
- Priming Channel D（スキルマッチ）を削除 — スキル情報はシステムプロンプト内カタログに移行
- `common_skills/` 全スキル説明を Use-when パターンに移行（ja/en/ko）
- `read_memory_file` に `common_skills/` パス解決を追加
- `delegate_task` スキーマに自己完結型の指示ルールをインライン化
- Claude組込みの CronCreate/Delete/List ツールを拒否リストに追加
- アセットルート強化・パイプラインドキュメント整合・コーディング規約修正

### Fixed
- POSIX cron `day_of_week` 番号（0=日曜）とAPScheduler（0=月曜）の互換性問題を修正
- `cron.md` パーサーのフォーマット許容性向上（よくある書式ミスに耐性）
- ローカル `file://` 画像パスおよび絶対パスの解決を修正
- ChromaDB `InternalError` を `query()` でキャッチしHTTP 500を防止
- RAGメタデータの非整数 `version`/`count` フィールドに対するガード追加
- テーブル要素のフォスターペアレンティングによるチャットレイアウト崩れを修正
- `data-*` 属性のエスケープを属性安全方式に変更しDOM破損を防止
- `reply_routing` のサイレント例外をデバッグログに置換
- 古い `current_task.md` が `current_state.md` 存在時に自動削除されない問題を修正
- 韓国語プロンプトのフォーマット修正

### Security
- `litellm>=1.82.6` をピン留め — サプライチェーン攻撃バージョンの排除

### Migration
- `v062_skill_removal_and_activity_log`: テンプレート全同期（common_knowledge, prompts, reference, common_skills）+ DB tool_descriptions/guides再同期 + 旧 `skill` ツール記述削除

## [0.6.1] - 2026-03-21

### Fixed
- fix ruff lint violations: bare f-string (F541), missing `raise from` (B904), and formatting
- add missing `_is_port_listening` and `_get_daemon_log_path` mocks to restart CLI tests
- load `GlobalPermissionsCache` in E2E blocklist test after blocklist refactoring

## [0.6.0] - 2026-03-21

### Added

#### New Execution Engines
- Mode D (Cursor Agent) execution engine — Cursor Agent CLI subprocess with MCP integration agent loop
- Mode D session continuity via `cursor-agent --resume` for cross-turn context preservation
- Mode D system prompt optimization with A+C hybrid turn rotation
- Mode G (Gemini CLI) execution engine — Gemini CLI subprocess with stream-JSON parse
- 6 execution modes (S/C/D/G/A/B) supported across docs, setup wizard, and settings UI (#139)

#### Meeting & Communication
- Meeting Room mode for multi-Anima conferences with facilitator-driven discussion
- block communication tools during meetings and add context summarization (#130)
- message quality protocol for Anima-to-Anima communication — structured format, noise reduction (#137)
- stream activity report generation via SSE

#### Security & Permissions
- `permissions.global.json` — unified global command security config with startup verification
- Mode S `bypassPermissions` — full built-in tool access without explicit allowed_tools list

#### Planning & Monitoring
- `todo_write` session-scoped planning tool for Mode A agents
- cron health check with `cron.md` parse validation and periodic monitoring
- heartbeat quality improvement — observe evidence requirements, plan-outcome tracking, OK gate

#### Platform & i18n
- Korean locale (ko) — full i18n support including prompt templates, common_knowledge, common_skills, reference docs, and web UI strings (#124)
- Windows-native supervisor support (#136)
- Codex login support in setup wizard and settings

#### Other
- migration step for task_delegation_rules → common_knowledge move
- token usage pricing correction and cache token tracking across all execution paths

### Fixed
- prevent restart helper from being killed by process scanner during shutdown
- prevent activity log bloat from unbounded `tool_result` content
- prevent `delegate_task` dual-trigger duplicate execution (#129)
- clarify `submit_tasks` vs `delegate_task` tool descriptions to prevent misuse
- enable real-time streaming for meeting mode chat bubbles
- eliminate false positives in global permissions deny patterns
- copy auth credentials and settings to Gemini CLI per-Anima workspace
- map `message:*` trigger to chat session type for Mode D resume
- add None guard to SDK stream cache token accumulation

### Changed
- move task_delegation_rules to common_knowledge and unify access
- loopback host validation and i18n error messages


## [0.5.5] - 2026-03-18

### Added
- unified `animaworks migrate` command — 22 migration steps across 5 categories (structural, per-anima, template sync, DB sync, version tracking) with `--dry-run`, `--list`, `--force`, `--resync-db` options
- auto-migration on server startup via `ensure_runtime_dir()` — no manual action needed for most upgrades
- `migration_state.json` for idempotent version tracking of applied migrations


## [0.5.4] - 2026-03-18

### Added
- overhaul MessageDeduplicator with overflow_inbox individual file approach
- fully separate ChromaDB from runner processes — server-only ownership
- enforce MUST rules for memory verification and file reading before acting

### Fixed
- apply ruff format to dedup.py and handler_skills.py
- replace silent except with logger.warning in http_store.close()
- harden RAG process separation — bool returns, ABC bug, CLI safety
- eliminate remaining ChromaDB ABC bypass and direct instantiation
- use dedicated COMPACT_TIMEOUT_SEC (300s) for SDK idle compaction
- save shortterm in idle compaction (Mode A/B/S fallback) and preserve in Mode A blocking threshold path
- add extra_mcp_servers mock in test_loads_from_config_json


## [0.5.3] - 2026-03-17

### Added
- improve priming query quality for chat/inbox/heartbeat
- compress role specialty prompts and add report-formats common knowledge
- improve priming quality — Channel B/C/E noise removal, knowledge injection, task priority
- cap frequency_boost and implement per-anima access counting for shared collections
- unify resolve_context_window with models.json as SSoT (#115)
- vector-primary search_memory with rich results and episode chunking fix
- align read_file budget with Claude Code Read tool constraints
- Mode A context compaction — align tool output limits with Mode S + LLM one-shot compaction
- replace permissions.md templates with JSON, add CLI permissions command
- replace MD parsers with JSON loader, unify execution mode security
- add PermissionsConfig model, loader, and MD→JSON migration
- enable progressive streaming for Codex mode (C) over IPC
- add --background CLI flag to machine tool & improve SKILL docs
- restrict delegate_task to direct subordinates only
- unify descendant permissions with direct subordinate (#108)
- add replay time range selector UI (1h/3h/6h/12h/24h)
- reinforce memory consolidation merge pipeline
- add agent-browser skill and browser automation guide
- prevent injection.md bloat — [IMPORTANT] always-prime, size governance, workspace separation
- read-before-write guard and knowledge dedup hints for write_memory_file
- add background parameter to Bash tool for async command execution with streaming output
- centralize embedding inference into server process
- SWE-bench multi-agent evaluation infrastructure
- add replay mode to Dashboard (Business 2D) org-dashboard
- workspace registry and alias resolution for Anima working directories
- add real-time context window usage ring indicator to chat UI
- graceful interrupt for Mode S session preservation
- inject machine tool MUST directive into TaskExec prompt
- enhance Dashboard (Business 2D) real-time visualization
- add fuzzy CJK-Latin spacing tolerance to Edit tool
- Phase 4 — CLI subcommands for supervisor/vault/internal tools + test fixes
- unify tool schema — 18-tool Claude Code-compatible architecture
- add machine-tool common skill and fix hint reference
- show machine tool hint in system prompt for non-heartbeat triggers
- machine tool engine priority with __list__ discovery
- unified CLI fallback routing — both entry points resolve all commands
- dynamically hide machine tool engines based on CLI availability
- add machine tool — external agent CLI as stateless power tools for Animas
- Support prefers-color-scheme for default theme (fixes #56) (#87)
- add housekeeping rotation for task_results/ and pending/failed/
- add --since HH:MM filter to audit_subordinate tool and CLI
- add conceptual integration of [IMPORTANT] memories (amygdala→semantic consolidation)
- consolidation retry + PostToolUse knowledge frontmatter hook (#73)
- task queue 2-layer sync — plan_tasks Layer 2 registration + PendingExec completion/failure sync
- add task-architecture.md to common_knowledge anatomy
- add AST-based hardcoded Japanese string detection test
- add 2-stage heartbeat timeout (soft reminder + hard cutoff)
- prevent current_task.md bloat with HB cleanup instruction and auto-pruning
- task_queue compact with archival + list_tasks output optimization
- deprecate send_message(intent="delegation"), enforce delegate_task usage
- delegate_task writes to subordinate state/pending for immediate execution
- enrich call_human thread replies with notification context
- add advanced agent benchmark (Sonnet 4.6 vs Qwen3.5-35B)
- add importance boost to RAG retriever (amygdala model)
- add 4-model agent benchmark results and Qwen3.5-35B recommendation
- add AnimaWorks agent benchmark runner for hina evaluation
- add Team Presets API with industry x purpose templates
- add AI Brainstorm feature with multi-character perspective generation
- add Team Builder UI, External Tasks widget, fd_limits utility and watchdog graceful import
- add common_knowledge access paths reference, update index files and tests
- add reference/ shared directory infrastructure
- move 8 detailed reference docs from common_knowledge to reference/
- add streaming repetition detection as safety net
- add penalty parameter support in models.json and _build_llm_kwargs
- add Bedrock Kimi K2.5 thinking support via reasoning_config
- pass enable_thinking via extra_body for openai/* models (vLLM)
- unify thinking display across all execution modes
- support thinking mode for Qwen models on AWS Bedrock
- collapsible background sessions in chat main tab

### Fixed
- tighten session summary task extraction criteria to reduce false positives
- use dict access in compressed summary keyword search test
- use dict keys instead of tuple indices in conversation summary tests
- use dict key instead of tuple index in procedures search test
- align e2e activity log test with chat noise filtering
- prevent race condition in restart helper when PID file is missing
- update test assertions for compressed communication_rules template
- address review feedback (iteration 1)
- prevent thread context from truncating user messages in inbox
- remove hiring_context from init.py, cli.py, compare_prompt_db.py
- replace silent except-pass with logged debug message in rag_search
- e2e test_hybrid_search_common_knowledge failing on CI
- e2e test_search_memory_text_scope failing due to missing ChromaDB collection
- remove dimension param from create_collection to prevent GPU model loading in runners
- resolve ruff lint and format issues
- update test mock paths after slack/chatwork submodule refactoring (9033eab8)
- update test mock path for _call_compression_llm after refactoring
- restore direct retriever injection in PrimingEngine._get_or_create_retriever
- resolve ruff lint errors in core/ — I001 import sort + F401 unused import
- replace parse_permitted_tools() with load_permissions() + get_permitted_tools()
- inter-anima boundary check and test updates for permissions.json
- eliminate SSE streaming race condition in _sse_tail event delivery
- update E2E test to check task_queue.jsonl instead of current_state.md
- ruff format core/memory/task_queue.py
- address review feedback — remove remaining pending.md refs, batch task lookups
- update budget constant test for Channel E (300 → 500)
- Issue #114 — update templates and handler for current_state/pending separation
- address review feedback (iteration 1)
- replay now fetches all events for selected time range
- set reasoning_content=None in mock to prevent MagicMock thinking injection
- replace silent except Exception: pass with except OSError in pipe cleanup
- update test assertions for openai/ thinking default and i18n baseline
- initialize _read_paths in _make_handler for test_path_traversal
- initialize _read_paths in _FakeWriteHandler and pre-populate in overwrite test
- add archive_memory_file to MCP tools and strengthen consolidation prompts
- block delegation tools during memory consolidation
- exclude .archive/ and _archived/ from merge candidates and RAG indexing
- ruff lint and format for core/ cli/ server/
- replay time range now covers full requested hours
- use raw vector similarity for merge candidates, improve archive exclusion
- improve replay feature — event mapping, 24h range, 200x speed
- address review feedback (iteration 2)
- address review feedback (iteration 1)
- default enable_thinking=True for openai/ models and detect untagged thinking
- use polling for heartbeat intervals that don't divide evenly into 60
- broaden _get_locale() exception handling to include ConfigError
- remove unused imports (F401) in tests and scripts
- remove extraneous f-prefix from f-strings without placeholders (F541)
- remove unused imports and variables (F401/F841)
- make sync tests async to match module-level pytestmark
- implement strip_untagged_thinking for vLLM tag-free thinking detection
- explicitly disable thinking for openai/ models when thinking=None
- address review feedback — correct env var and cleanup
- isolate SWE runtime from production ~/.animaworks/
- mock load_auth and slack_socket_manager in server unit tests
- correct invalid loop variable in schemas.py (F821)
- export const チェックを test_websocket_imports_match_org_exports に追加
- use visible tool in dashboard viz test
- combine if-elif branches in activity.py (SIM114)
- expand onDone search window from 1000 to 1200 chars
- add sync comments for VISIBLE_TOOL_NAMES across FE/BE
- address review feedback — buffer all WS events during replay
- filter tool_use from Dashboard card streams
- multi-layer defense against <think> tag leakage into chat responses
- repair org-dashboard crash + feat: add grid snap for card placement
- isolate streaming updates per thread to prevent cross-thread bleed
- restore context ring on Anima tab switch
- wrap entire interrupt+receive in timeout guard
- normalize readable locations in permission templates
- add shared/ write permission to all role templates
- address review feedback (iteration 1)
- use horizontal whitespace only in fuzzy CJK-Latin pattern
- align E2E tests with unified 18-tool architecture
- map WebSearch 'limit' param to 'count' in dispatch layer
- address review findings — _WRITE_TOOLS, path traversal, budget mapping
- replace silent except-pass with logged exceptions in machine.py
- add injection.md/status.json to Mode S subordinate file access
- inject credentials from AnimaWorks config into machine subprocess
- apply ruff format to machine.py and update i18n hardcode baseline
- address review findings for machine tool
- prevent thinking preview scroll-jump by patching DOM in-place
- prevent thinking preview scroll-jump by patching DOM in-place
- recalculate resolved_mode in _resolve_background_config
- fall back to CPU when CUDA OOM during embedding model load
- extend t() locale allowlist to include zh and ko (#78)
- preserve </think> on early-exit path for safety-net
- remove misleading offset/limit hint from read_memory_file truncation message (#80)
- map legacy 'ts' field to timestamp in Message validator
- inboxの不正ファイルがメッセージ処理全体を停止させる問題を修正
- replace IntervalTrigger with polling-based heartbeat for interval > 60min
- correct claude_agent_sdk import in compact_session
- grace IPC errors when process is alive to prevent false SIGTERM
- IntervalTrigger の end_date によるハートビート停止バグを修正
- add 2000-line truncation to read_memory_file to prevent prompt too large
- resolve ruff lint/format errors (import sort, formatting)
- resolve ruff lint errors in _parse_since (F821, UP037)
- update remaining plan_tasks references in task_queue.py docstrings
- skip parallel tasks with failed dependencies (mirror serial check)
- make `animaworks restart` survive caller death via detached helper
- ensure [IMPORTANT] tag is preserved and discoverable across memory lifecycle
- depends_onを持つタスクの初期statusをpendingに修正
- add trailing slash to knowledge_dir_str startswith check to prevent false matches
- strip orphan </think> tags from Qwen3.5 streaming output
- address review feedback (iteration 1)
- rename activity filter "タスク" → "タスク管理" to distinguish from "タスク実行"
- add anatomy/task-architecture.md to expected file list
- add soft < hard timeout validation to HeartbeatConfig
- remove unused UTC import after datetime cleanup in handler_skills
- remove redundant local datetime import shadowing now_iso in _handle_plan_tasks
- update test_task_metrics mock for split list_tasks() calls
- update audit.py for new list_tasks() default behavior
- strip residual </think> tags when multiple think blocks emitted
- isolate TestSchedulerManagerE2E from system config
- update skill-creator test assertion and restore tags field in ja template
- use MagicMock for synchronous get_pid in restart_race tests
- address review feedback (iteration 2)
- update remaining en templates to deprecate send_message delegation intent
- update remaining ja templates to deprecate send_message delegation intent
- replace silent except-pass with logger.debug in call_human
- save notification mapping in CLI call_human (Mode S reply routing)
- update existing tests for delegation intent deprecation and SDK hook changes
- use detail length for tool_detail events in debug log
- multiple small fixes — enable_thinking=False on Bedrock + chunk counter off-by-one
- use actual event name in debug log (was hardcoded as text_delta)
- repair test_stream_exception_handling mock as proper async generator
- set data-theme attribute on body for dark themes (closes #53)
- add HEALTHCHECK to Dockerfile and docker-compose files (closes #52)
- add .dockerignore for smaller Docker builds (closes #51)
- downgrade debug-labeled stream logs from INFO to DEBUG
- repair malformed tool-call JSON in non-streaming execute() path
- update RepetitionDetector tests for n=10/threshold=10 defaults
- relax RepetitionDetector thresholds to reduce false positives
- repair malformed tool-call JSON from GLM-4.7 thinking mode
- simplify StreamingThinkFilter and add Bedrock GLM thinking support
- support vLLM reasoning parser that strips <think> opening tag
- resolve CI failures — ruff format + CSS hover/active parity
- text-format tool call IDをイテレーションごとにユニーク化
- Bedrock tool calling — keep toolConfig when history has toolUse/toolResult
- Llama 4 Maverickのテキスト形式ツールコールをパースして実行する
- update stale references to files moved to reference/
- fall back to non-streaming for models without streaming tool use
- update test expectations for moved reference files
- set litellm.modify_params=True in all executors for Bedrock compatibility
- immortalize SDK sessions — remove TTL, preserve on compaction failure
- sanitize tool_use_id for Bedrock Converse API compatibility
- address review feedback (iteration 2)
- rename unused loop variables to underscore prefix (B007, 10件)
- restrict synthetic thinking_blocks injection to Anthropic models only
- use PID-unique temp file in save_config to prevent concurrent rename race
- replace blind Exception with ValidationError in pytest.raises (B017/F841)
- rename unused loop variables to _ prefix (B007/I001)
- bind loop variable in lambda to prevent B023 closure bug
- ruff format _litellm_streaming.py
- add enable_thinking to _thinking_enabled check in streaming
- ruff format core/execution/base.py
- resolve UP032/UP015/SIM118/UP012/F401 lint warnings (5 files)
- apply same Qwen Bedrock routing to assisted.py (Mode B)
- resolve SIM110/SIM114/SIM103/B011/F841 lint warnings
- add # noqa: F401 to try/except availability-check imports
- replace invalid noqa directives and remove trailing whitespace
- remove unnecessary f-prefix and unused imports (ruff F401/F541)
- mock Agent SDK fallback in test_llm_failure_returns_none
- untrack private-only files and harden .gitignore
- prevent auto-scroll to bottom during thinking zone updates
- patch Agent SDK transport to allow graceful CLI shutdown
- pass thread_id to ConversationMemory and ShortTermMemory
- pass source param to process_message_stream in streaming handler
- update Message.source docstring to include googlechat
- add source parameter to process_message for external platform awareness
- add text_delta to mock_stream so archive_paths is called
- add text_delta to mock_stream so archive_paths is called
- move overflow:hidden to base .chat-bubble to cover all bubble types
- wrap long lines in code blocks to prevent bubble overflow
- infinite scroll not working for tool-heavy animas (hinata)
- prevent chat bubble content overflow causing page-level scroll
- task exec markdown rendering, compact header, italic muted body
- session splitting on trigger change, subtle bg-session styling
- don't archive inbox messages when LLM returns empty response
- address review feedback (iteration 1)
- bootstrapループ防止（3つの構造的バグ修正）
- prevent bootstrap infinite loop (3 structural bugs)
- update session_tool_uses tests for deferred-chaining design
- remove stale inject_shortterm patches from litellm_loop test
- SDK session complete isolation — chat-only resume, fresh for background

### Changed
- compress communication/messaging prompt templates
- remove hiring_rules/hiring_context system prompt injection
- remove per-line truncation and align Mode S Read default with CC
- extract magic numbers to named constants in compaction logic
- split _image_clients.py into image/ package
- split handler_org.py into focused Mixin submodules
- decompose PrimingEngine, config/models, and ConversationMemory god classes
- split slack.py and chatwork.py into focused submodules
- split lifecycle.py, builder.py, chat.py into submodules (WT-3)
- split i18n.py and schemas.py into domain-based packages (Phase A)
- extract agent_sdk.py into _sdk_interrupt, _sdk_options, extended _sdk_stream/_sdk_session
- fix ambiguous test assertion for jira args
- rename current_task.md to current_state.md and AnimaStatus.current_task to active_label
- add missing trust levels, fix lint and spec typo
- restrict emotion_instruction to chat trigger only
- streamline EN/KO/ZH READMEs to match JA structure
- fix indentation, remove redundant imports, update exception catches and tests
- replace generic RuntimeError with domain-specific exceptions
- update tests, docs, and scripts for task tool rename
- trim conceptual integration prompt — remove PII examples, reduce verbosity
- rename task tools — plan_tasks→submit_tasks, add_task→backlog_task
- extract _handle_hard_timeout helper to stay within 85-line budget
- remove all intent="delegation" references from templates
- SDK hook delegates only when subordinate explicitly named
- replace str+Enum with StrEnum in evaluation framework (UP042)
- restructure common_knowledge 00_index.md for clarity
- improve bootstrap loop fix

### Performance
- open output file once per stream thread instead of per line
- optimize Board page — lazy load, caching, incremental polling

### Other
- フィードバックに対応しました
- symple化
- Anima個別のMCP設定を追加
- GoogleTasks対応
- Revert "fix: explicitly disable thinking for openai/ models when thinking=None"
- Revert "fix: prevent bootstrap infinite loop (3 structural bugs)"
- Revert "style: apply ruff format to bootstrap loop fix files"


## [0.5.2] - 2026-03-09

### Added
- add md_to_chatwork() Markdown sanitizer for Chatwork messages
- add encapsulation boundary classification to anima-anatomy docs
- add Heartbeat and Cron tabs to chat sidebar
- slack_channel_post / slack_channel_update as gated external tool actions
- gated external tool actions — default-deny safety valve for dangerous sub-actions
- add TextAnimator for smooth FE streaming text display
- internationalize timezone handling — auto-detect system TZ + configurable override
- add "Enter to send" toggle in Settings page
- dual-query RAG strategy + language-agnostic keyword extraction
- add slack_react tool for emoji reactions (#22)
- add daily RAG indexing to ProcessSupervisor and fix per-anima vectordb
- add per-anima RAG index builder script
- add GitHub Release workflow with LLM-generated release notes
- recursive directory indexing for all memory types (#20)
- change ChromaDB distance metric to cosine similarity (#19)
- normalize system prompt heading hierarchy with XML tags
- add .ragignore support and retriever min_score threshold (#18)
- DK summary injection — replace full-text with title+description lists
- restrict recent_tool_results injection to Mode B only
- budget-aware timeline thinning for LLM activity report input
- i18n audit timeline strings and send plain text to Activity Report LLM
- unified timeline audit with cross-anima merged view
- update LLM prompt for key_activities and add CLI audit --mode report
- add qualitative fields (key_activities, top_tools) to AnimaAuditEntry
- redesign audit report mode with priority-based category display
- rewrite audit_subordinate to match Issue specification
- add Activity Report page (#17)
- add one_shot_completion() with LiteLLM → Agent SDK fallback
- add time-based activity schedule (night mode)
- add global Activity Level slider for heartbeat cost control
- add generic Notion external tool
- add profile subcommand for multi-instance management
- unified outbound budget with role defaults + status.json override
- add demo interactive onboarding with 3-layer experience
- migrate ~480 hardcoded Japanese strings to i18n t() system

### Fixed
- remove stale server.pid before starting in Docker container
- address review feedback (iteration 2)
- protect identity.md from self-modification in Mode S
- update environment.md rule 7 to document subordinate management file permissions
- replace get_event_loop() with get_running_loop() in async contexts
- skip malformed activity log entries instead of failing entire file
- remap 'event' key to 'type' in activity log loader
- use resp is not None instead of isinstance(resp, dict) for SlackResponse
- correct indentation error in test_rag_e2e.py
- assign haiku model to general-role animas in demo
- add missing demo examples and adjust_dates.sh to Dockerfile
- correct indentation error in test_heartbeat_decomposition_e2e.py
- replace date.today() with today_local() in all e2e and housekeeping tests
- force-reset _app_tz in conftest to prevent timezone state leakage
- replace date.today() with today_local() across all test files
- use today_local() in conversation transcript tests to match JST implementation
- use today_local() instead of date.today() in activity log rotation tests
- patch get_credential in x_search tests to isolate from shared/credentials.json
- patch get_credential in web_search tests to isolate from shared/credentials.json
- replace silent except-pass with debug log in asset reconciliation config load
- replace silent except-pass with debug log in gated action permission check
- update template file count test for usecases/ directory
- use safe .get() for threadId in send_message response
- propagate context and reply_to fields in plan_tasks batch handler
- improve Channel D skill matching — configurable threshold & personal-first sort
- add explicit None checks for remaining get_vector_store() callers
- plan_tasks _wake() callback receives unwanted self argument
- graceful degradation when RAG/ChromaDB fails to initialize
- update scheduler E2E test for daily indexing cron job
- robust indexing_time/enabled extraction from consolidation config
- TextAnimator accumulator-based timing and rate calculation
- widen onDone handler scan window in streaming indicator test
- update org context E2E test assertions for refactored comm rules
- align Mode B skill injection test with priming-based matching
- fix TextAnimator timing bug — reset _lastStepTime on idle ticks
- address review feedback (iteration 1)
- update record_access unit tests for DB-read access_count
- address review feedback (iteration 2)
- read access_count from DB in record_access to prevent stale increment
- remove CHUNK-DEBUG temporary logging from chat streaming
- add missing mock attrs for indexing cron + resolve lint violations
- replace silent except-Exception-pass with debug logging
- resolve ruff lint and format violations
- reset ToolPromptStore singleton between tests to prevent cache leak
- unify anima_factory locale fallback to locale→en→ja
- remove unnecessary noqa comment from error handler
- suppress Slack Bolt 404 for unhandled events
- align tests with communication-rules refactor and remove date-sensitive timestamps
- increase asyncio StreamReader buffer for Codex subprocess pipes (#21)
- address review feedback (iteration 2)
- align skills hash pattern with SKILL.md-only indexing
- address review feedback (iteration 1)
- address review feedback (iteration 1)
- update activity report tests for generate_org_timeline mock
- exclude self-addressed messages from outbound limit count
- preserve LLM utils fixes and initial truncation safety net
- remove in-place meta mutation and dead meta_copy code in audit
- add backward compatibility for legacy 'days' parameter
- address review findings (C1/H1-H3/M1/M5)
- add localStorage fallback for activity settings and fix demo splash link
- raise on LLM failure in conversation _call_llm to preserve compression behavior
- add error handling to settings page API calls (night mode save/load)
- replace broad 'except Exception: pass' with KeyError in scheduler_manager
- address review feedback (iteration 1)
- resolve ruff lint (I001 import sort) and format violations
- replace undefined CSS variables in demo splash and suggest cards
- downgrade demo models from opus/sonnet to sonnet/haiku for cost savings
- reuse httpx.Client, add CLI tests (coverage 65% → 92%)
- address review feedback (iteration 1)
- address review feedback (iteration 1)
- centralize consolidation model for all internal LLM calls
- prevent zombie process accumulation via explicit wait() and periodic reaper
- reset _last_progress_at on lock acquisition to prevent busy-hang false positives
- update _run_priming mock return value to match new tuple signature
- correct expected Slack user ID in test_slack_prefix_case_insensitive
- skip Group 6 header for task trigger in system prompt builder
- improve chat renderer and chat styling
- resolve flaky tests caused by hardcoded dates and dedup cache pollution
- restore docs/images/ needed by README

### Changed
- compress communication rules & messaging prompts (~1,000 tokens saved)
- compress environment.md prompt — remove Claude-redundant instructions
- simplify memory_guide — remove skill list, use counts
- move public design docs from docs/implemented/ to docs/specs/
- i18n hardcoded Japanese strings in skill_creator and related modules

### Performance
- truncate tool fields in conversation API and optimize history poll diff

### Other
- bug fix indexer.py
- modify debug systemprompt


## [0.5.1] - 2026-03-06




## [0.5.0] - 2026-03-06

### Added
- update demo defaults to en-business preset with real avatar assets
- add Anima identity (username/icon_url) to slack_send tool
- add Slack notification icons for all Animas
- workspace dashboard live status, KPI polling, and activity streams
- replace tier-based prompt scaling with linear budget allocation
- implement live activity cards for workspace org-dashboard
- add message lines & avatar variants to org dashboard
- replace org-dashboard with canvas node graph layout
- progress-aware busy hang detection replacing counter-based kill
- unified hot-reload system for config and connections
- add copy/download action buttons to assistant chat bubbles
- eliminate Any types with Protocol/TypedDict replacements
- add `animaworks anima rename` CLI command
- fix silent failures in task lifecycle and memory I/O
- unify tool visibility across all execution modes (S/A/B)
- unified housekeeping engine for disk rotation
- auto-inject reply instruction metadata for external platform inbox messages
- enforce MUST task creation in heartbeat/inbox prompts
- config thread-safety and cleanup fixes
- notification channel vault/shared credential support and robustness fixes
- use os.replace for atomic writes and atomic truncation in cron_logger
- handle Slack app_mention events with ts-based dedup and thread reply context
- auto-assign intent on Slack mention/DM for immediate inbox processing
- align skill-creator with Agent Skills spec and fix path resolution
- document external message reception in messaging-guide (ja/en)
- add call_human guide to common_knowledge (ja/en)
- resync prompt DB sections migration + behavior_rules memory-backed advice rule
- add --force flag to stop/restart commands
- validate/repair broken knowledge frontmatter on write and startup
- improve _fetch_node_content fallback and update_graph_incremental type inference
- add LLM API retry for 429/5xx/network errors
- write recovery_note on heartbeat process crash and fix unread_count
- pending task failure safety — file move lifecycle and failure notifications
- per-Anima Slack bot token resolution
- add background_model override for heartbeat/inbox/cron cost reduction
- expose credential vault tools (vault_get/vault_store/vault_list) to Animas
- shared common_knowledge per-anima index with hash-based change detection
- search_memory OR-split and priming keyword fallback
- add AI-speed task deadline guidelines to environment.md
- fix Agent tool intercept and add heartbeat task results visibility
- spreading activation repair + episodes support
- expose all supervisor tools in Mode S MCP + add CLI audit subcommand
- consolidation quality improvements — frontmatter repair, REFLECTION extraction, smart activity filtering
- incremental sync of common_skills/common_knowledge on startup
- add gmail inbox, sent, and search subcommands

### Fixed
- regenerate female business avatars with correct gender prompt
- add gender field to demo character sheets and fix prompt generation
- add missing bubble-actions and voice-controls-slot to workspace CSS/HTML
- add missing chat avatar styles to workspace CSS
- always show amber spinner for any running stream entry
- detect active groups on init so workspace spinners reflect ongoing tasks
- replace silent except-pass with debug logging in reconciliation
- org-dashboard spinner only spins during active tasks, not idle Running
- address review feedback (iteration 1)
- resolve ruff lint errors and time-dependent test failures
- repair 3 broken unit tests
- pass execution mode explicitly to _estimate_tool_overhead
- add :active parity for .org-card:hover selector
- address review feedback (iteration 1)
- prevent error handler double-fault, fix exception hierarchy and restore fallbacks
- address review feedback (iteration 1)
- 7 bugfix batch — error handling, activity log, health check, client lifecycle
- update regression tests for new exception propagation
- resolve per-anima Slack token in CLI path
- MCP supervisor safe fallback + executor context window overrides
- address review feedback (iteration 2)
- remove stale lastChunkTime reference in chat-stream.js
- address review feedback (iteration 1)
- replace broad except Exception with specific custom exceptions
- address review feedback (iteration 1)
- address review feedback (iteration 2)
- replace inbox file creation with activity log for external sends
- address review feedback (iteration 1)
- use _thread.LockType for Python 3.12 isinstance compatibility
- resolve all 8 failing tests on main
- rename E2E test to clarify regression guard intent
- address review feedback (iteration 1)
- correct test mocking targets for CLI staleness tests
- CLI staleness — log path, --local deprecation, exit code, env var unification
- use getattr for record.result_summary robustness
- cron logger data integrity — KeyError on command entries and timezone mismatch
- use record.result_summary for tool_end completed_tools summary
- prevent broadcast() race condition with list snapshot
- use Date comparison for liveIsNewer to handle UTC/JST timezone mismatch
- route call_human replies back to originating Anima
- add num_retries to Mode B LLM calls for transient error resilience
- align repair metadata with ensure_knowledge_frontmatter
- address review feedback (iteration 1)
- address review feedback (iteration 2)
- add defensive type check for reply_to in failure notification path
- update base tool count 27→30 for vault tools addition
- update E2E outbound test for per-Anima slack _send_via_slack signature
- add vault tools to dispatch dict test expectations
- resolve CI test failures — vault MCP schemas and vibe reference realistic path
- disable spreading activation in RAGFilter tests
- resolve review regressions — test alignment, silent exception, code quality
- address review findings — result.id bug, C-method, config params, threading lock
- remove Chatwork-specific Bash blocks and update S-mode tool docs
- address review findings — remove dead imports, fix parse-fail path, include E2E test updates

### Changed
- apply ruff format to server/routes/system.py
- apply ruff format to 3 remaining files
- introduce ruff linting/formatting and improve CI pipeline
- remove deprecated modules and simplify architecture
- unify external platform source constants and deduplicate _detect_slack_intent
- unify claude-opus-4-20250514 refs to claude-opus-4-6
- simplify gmail tool — extract _fetch_emails, Email.to_dict, constants

### Performance
- reduce markdown re-render interval to 30ms / 10 chars
- fix chat streaming stutter — incremental markdown, ASGI middleware, log reduction
- fix streaming chat display jank — RAF batching, log reduction, SSE flush


## [0.4.10] - 2026-03-04

### Added
- DK removal Phase 1+2 — full Channel C search + budget expansion
- add Priming Channel F (episodes) and search_memory episodes support
- add check_background_task / list_background_tasks MCP tools
- add audit_subordinate supervisor tool for monitoring subordinate activity
- expose plan_tasks via MCP and update heartbeat prompts to recommend it
- add model info CLI commands, anima info, and comprehensive docs
- add think tag strip filter for Qwen3.5 content-embedded reasoning
- improve task awareness — origin_chain human bonus + heartbeat add_task guidance
- implement live tool activity streaming — tool_detail SSE + subordinate activity broadcast
- improve heartbeat effectiveness — raise tool limit, filter activity noise, enforce STALE tracking
- implement live tool activity streaming with real-time UI updates
- implement Board channel ACL (access control for shared channels)
- add Qwen 3.5 model support (Mode A + 64K context window)
- implement credential vault encryption with PyNaCl SealedBox
- per-Anima Chatwork write token + fix streaming-controller container ref
- idle conversation pre-compression, Claude auto-update, server PID detection fix
- update system prompts for S-mode Task tool auto-routing
- resolve avatar URLs for chat history from_person and workspace
- add anima avatar display to chat bubbles
- persist per-pane anima/thread selection across reloads
- demo README & Quick Start — English/Japanese guides with Docker demo link
- demo fictional runtime data — 3-day activity logs and state files
- demo asset infrastructure — directory structure, generation and optimization scripts
- add chatwork_delete tool for self-message deletion
- NovaCraft world-building — 4 presets × 3 characters with full personality
- demo Docker infrastructure with preset selection
- Task tool delegation + SDK subagent for S-mode
- add frontend image resize & cache module for avatar thumbnails
- add token usage tracking and cost estimation

### Fixed
- auto-convert anime prompts to realistic in asset generation
- adjust episode budget to 500 tokens per Issue spec
- skip memory_eval e2e tests when experiments/ unavailable in CI
- address review findings — ElevenLabs TTSSynthesisError, exception separation, tests
- replace silent except-pass with debug logging in audit_subordinate
- patch path for MeshyClient credential mock in asset optimization tests
- per-thread interrupt event via ContextVar for parallel streams
- await missing on neurogenesis_reorganize + catch-up missed consolidation jobs
- transcribe tool broken via submit — composite name + subcommand mismatch
- address review findings for audit_subordinate
- update dispatch dict test to include audit_subordinate tool
- token usage input/output_tokens always 0 — use dict.get() instead of getattr()
- add missing tool category flags to Mode B AssistedExecutor
- RC-1 無音嚥下防止 + RC-6 interrupt時response_done保証
- TTS P0 — stop swallowing synthesis errors (RC-1) and guarantee response_done on interrupt (RC-6)
- filter subordinate tool activity by org hierarchy on frontend
- avoid buffering non-think content in StreamingThinkFilter
- filter subordinate activity to prevent global tool_use event leakage
- priming Channel C keyword extraction and search accuracy
- auto-inject frontmatter for knowledge/procedures, repair Priming pipeline
- prevent subprocess leak by re-raising GeneratorExit in async generators
- unify started_at to milliseconds in stream_registry.py
- prevent keepOnlyStreaming from clearing completed chat messages
- address Critical/Important review findings for Board ACL
- replace fragile split("---", 2) frontmatter parsing with line-based parser
- voice TTS playback failure on reconnect — AudioContext state management and server robustness
- update credential resolver test to expect vault.json in error message
- guard app.js init() against double execution on Settings navigation
- prevent mic button presence from shifting send button layout
- prevent pane auto-focus on stream end, add flash notification
- モバイル情報パネルが右にズレて崩れる問題を修正
- address review findings for token usage tracking
- voice chat UI improvements — layout, VAD loading, TTS sanitization, duplicate response prevention

### Changed
- simplify streaming-controller and session-manager
- remove obsolete UI test scripts and re-enable realistic animations
- separate streaming indicator animation for active vs inactive tabs

### Performance
- paginate activity API — cap per-Anima loading instead of O(N) full scan
- zone-based partial DOM updates for streaming chat bubbles

### Other
- Revert "refactor: simplify streaming-controller and session-manager"


## [0.4.9] - 2026-03-02

### Added
- Chat マルチペイン分割 — VS Code 風に複数チャットインスタンスを横並び表示（分割/閉じるボタン付き）
- gmail_draft に添付ファイル対応とスレッド返信自動解決を追加
- アイコンのみ表示時にアニマ名ツールチップをポップアップ表示（デスクトップ hover / モバイル tap）

### Fixed
- アイコンのみ表示時（サイドバー折りたたみ / モバイル）にアニマタブの閉じるボタンが非表示で操作不能だった問題を修正
- モバイルでドロップダウンがペインの overflow:hidden にクリップされる問題を修正
- Priming レイヤー5件のバグ修正（CUDA OOM, Channel B スコアリング, 表示肥大, Channel D フォールバック, outbound 切り詰め）
- SDK セッション再開時に即座にコンパクションが発生する問題を10分タイムアウトで防止
- gmail_draft attachments パラメータの文字列→リスト変換を追加
- 37件のテスト関数を現行実装に合わせて更新

## [0.4.8] - 2026-03-02

### Added
- アセットRemakeで画像スタイル選択UI追加、configデフォルト参照に変更
- style-aware prompt separation for realistic image generation
- asset remake UX improvements — scratch generation, preview history, expression grid
- unified anime/realistic avatar display and remake support
- split display mode from color theme, add Settings page
- smart scroll with floating scroll-to-bottom button
- image generation pipeline enhancements and asset reconciler updates
- mobile chat UX improvements, dashboard, and setup wizard enhancements
- theme system with 10 color presets and dropdown selector
- DAG scheduler for parallel task execution
- restore transcript writing and add shared conversation log
- thread tab styling improvements — subtle active state, streaming pulse, completion indicator

### Fixed
- add locale-based ethnicity to realistic prompt conversion
- replace hardcoded anima names with generic placeholders in templates
- sidebar active menu text invisible on dark themes
- thinking inline preview text invisible on dark themes
- dark theme input text color - use token instead of hardcoded black
- streaming stop button and per-thread concurrency
- update tests for asset reconciler default, streaming indicator path, and deferred trigger
- update streaming indicator test for refactored chat JS
- prevent Codex SDK LimitOverrunError on thread resume with large prompts
- use JST date in tool_result_log and channels tests
- handle additional Codex SDK event types (text.delta, response.completed)
- use JST date in heartbeat history test for CI timezone compat
- ensure chat queue auto-drains after streaming completes
- use JST date for activity_log paths in more test files
- preserve full message content in heartbeat dedup consolidation
- use JST date in activity spec test to match now_iso() timezone
- resolve CI test failures and add activity group_type filter

### Changed
- align private repo tracking with public, merge PR #1
- rename dashboard anima list label to Org Chart


## [0.4.7] - 2026-03-01

### Added
- publish.sh --release で自動バージョンインクリメント
- cron中のinbox抑制 + per-anima flockによる多重起動防止
- add origin metadata to RAG chunks and trust-separated priming output (provenance phase 4)
- propagate origin_chain in Anima-to-Anima messaging (provenance phase 3)
- add origin tracking at external data entry points (provenance phase 2)

### Fixed
- session chaining時にSDK session IDをクリアしてfreshセッションを開始
- compaction空白地帯の解消 — context window是正・閾値スケール修正・Mode Sチェイニング有効化
- Mode S streaming compaction failure — 2 root causes
- prevent repeated content in session-chained responses
- make status.json the SSoT for supervisor/speciality fields
- detect stale cron/heartbeat schedules via file mtime reconciliation
- detect stale cron/heartbeat schedules via file mtime reconciliation
- load mode_s_auth from status.json into resolved config


## [0.4.6] - 2026-02-28

### Fixed
- Mode C (Codex SDK) session-chaining: add CodexResultMessage adapter for num_turns/session_id interface
- Mode C prompt selection unified with Mode S via `_is_mcp_mode()` helper (communication_rules, messaging, hiring_rules, tool guides)

## [0.4.5] - 2026-02-28

### Added
- Mode S (Agent SDK) multimodal image input support
- text artifact popup viewer for code blocks (file: cards)
- ConversationMemory provider-specific credential injection (Bedrock/Azure/Vertex)
- toggle for chat right-side status pane
- Mode C (Codex SDK) interrupt_event support

### Fixed
- create-anima name parsing bug: Japanese headings no longer captured as anima name
- create-anima documentation updated from deprecated `create-anima` to `anima create`
- chat message duplication and cross-anima display contamination
- concurrent per-anima streaming in chat UI
- chat stream error recovery and reconnection handling
- recovered chat content preservation on reload

### Changed
- **major backend refactoring**: split 6 God-class modules into focused Mixin files
  - `handler.py` (3298 → 8 files)
  - `agent_sdk.py` (1716 → 5 files)
  - `image_gen.py` (2434 → 6 files)
  - `activity.py` (1471 → 6 files)
  - `manager.py` (1419 → 4 files)
  - `litellm_loop.py` (1392 → 4 files)
- **frontend refactoring**: split large JS modules
  - `chat.js` (2490 → 12 controllers)
  - `character.js` (1396 → 5 modules)
  - `office3d.js` (1208 → 5 modules)
  - `chat-controller.js` (1009 → 5 modules)
  - `app.js` (716 → 4 modules)
  - `timeline.js` (576 → 4 modules)
- extract shared chat logic to `shared/chat/` for Dashboard/Workspace reuse

## [0.4.4] - 2026-02-27

### Added
- expose permitted external tools as native MCP tools in Mode S

### Fixed
- harden media proxy with extracted secure module
- harden parsing paths and align e2e expectations
- switch chat controls to SVG and add desktop sidebar toggle
- improve workspace chat tab stream indicators
- auto-refresh chat view every 5 seconds
- enrich cron job parsing with next and last run data
- streamline memory tabs and support scheduler job fallbacks
- load scheduler jobs from split API fields
- tighten chat input box height on chat and workspace
- reduce workspace chat action button sizes
- harden log viewer path handling and polish UI behaviors
- resolve markdown image paths and add attachment fallback
- scale down images in chat bubbles rendered via markdown
- voice TTS not switching when changing anima tab
- resume active stream on reload regardless of process status
- streaming stop button now scoped to current anima+thread


## [0.4.3] - 2026-02-27

### Added
- surface assistant image artifacts in chat and history
- add persistent dashboard chat tabs with unread stars
- multi-thread chat backend + frontend
- add frontend i18n with shared i18n.js module and locale JSON files (L6)
- add core/i18n.py and externalize hardcoded Japanese strings in Python (L5)
- add English translations for knowledge, skills, and roles templates (L4)
- message queue with management UI and queue-anytime support
- pending message queue, icon-only buttons, dynamic button state
- add pending message queue with interrupt-and-send for chat UI
- implement call_human reply routing from Slack (Issue #1)
- intercept SDK Task tool → pending LLM task for background execution
- add voice output sanitization and voice-mode suffix for TTS
- migrate skill format from flat files to directory structure
- Mode B補助輪強化 — ツール仕様テキスト改善 + インテント検出リプロンプト
- add process control buttons and LLM session interrupt to WebUI
- add web_fetch internal tool for Anima URL content retrieval

### Fixed
- improve add-conversation anima menu UX
- refine chat tab UI behavior and responsive layout
- preserve streaming partial responses during heartbeat relay
- polish chat input UX and refresh static asset versions
- make VAD auto mode fully hands-free
- close remaining assistant-image review gaps
- isolate thread histories in chat view and tighten voice reply length
- improve workspace voice input UX and metadata handling
- restore VAD auto mode and suppress silent STT hallucination
- prevent duplicated voice stream updates on UI reinit
- improve chat UI behaviors and thinking stream visibility
- show avatar icons in anima chat tabs
- restore old chat threads and improve tab UX
- improve workspace streaming UX and sync docs navigation
- improve workspace stream resume and thinking preview behavior
- avoid task-intercept blocked misclassification
- resume dashboard chat stream after page return
- clear chat display immediately when switching threads
- clear chat input immediately after send submission
- make channel ID regex case-insensitive for consistency
- thread_id validation and conversation view filtering
- close prior activity group on next trigger
- update review docs and chat sidebar responsiveness
- persist chat drafts until successful send
- resolve review revision findings for i18n L4-L6
- update tests for i18n string changes and adapt evaluation docs
- remove bottom whitespace in chat sidebar memory section
- avoid no-response when stream events are missing
- make send/queue buttons perfect circles with explicit width+height
- prevent mobile auto-zoom on chat input focus
- catch StopAsyncIteration on Agent SDK session resume
- add voice chat balloon callbacks to standalone chat page
- prevent duplicate process spawn via _starting/_restarting guards
- add per-anima mode_s_auth to prevent shared API key rate limiting
- address review findings — missing interrupt_event paths, CSS :active parity

### Changed
- address round-2 review findings for reply routing
- address review findings for call_human reply routing
- Cursor-style input — embed buttons inside textarea container
- use English persona-aware message for Task intercept deny reason

### Performance
- parallelize anima startup and make web server start first


## [0.4.2] - 2026-02-26

### Added
- voice chat bubble integration, thinking delta, mobile touch improvements
- add Codex SDK execution mode C for OpenAI Codex CLI integration
- thinking UI integration — all frontends + persistence + voice indicator
- add thinking streaming events and collapsible UI component
- integrate adaptive thinking into S/A execution engines
- add thinking_effort schema, resolve_max_tokens, adaptive thinking helpers
- add prompt i18n (ja/en) — locale-aware template system
- add status.json hot-reload via IPC without process restart
- enable extended thinking for Bedrock Claude models
- add business theme UI with CSS design tokens and workspace org dashboard
- add voice chat system (STT + TTS + WebSocket)
- add AWS Bedrock provider support for LiteLLM execution
- expand supervisor file access permissions for subordinate management
- enable WebFetch/WebSearch native tools in S mode
- add bustup image overlay on avatar click in chat page

### Fixed
- HTTPS reverse proxy auth loop and asset reconciliation infinite retry
- preserve thinking_blocks in LiteLLM tool-call iterations
- resolve frontend regressions and improve workspace org dashboard
- sanitize thinking text rendering to prevent XSS
- resolve review revision findings for prompt i18n
- use output_config instead of reasoning_effort for Anthropic SDK
- resolve all 98 test regressions from i18n restructuring + main rebase
- update assisted.py adaptive thinking + fix config_reader test mocks
- resolve review findings — cli.py path regression + DRY _get_locale
- 91件の失敗テストを現行実装に追従させる
- address review findings — disposeOffice on view switch, Lucide createIcons timing
- raise compaction threshold ceiling from 0.95 to 0.98
- web_search dispatch bug and context threshold auto-scaling
- add builder.py to silent-pass allowlist for org tree status.json fallback
- board mobile scroll and channel switching
- add missing tool result for ToolExecutionError in serial path
- improve error handling with custom exception hierarchy
- resolve type safety issues across codebase

### Changed
- move outbound section to PrimingEngine


## [0.4.1] - 2026-02-25

### Added

- Cron sessions now use heartbeat-equivalent context (full identity + memory + org); removed separate heartbeat trigger from cron
- Chatwork outbound messaging re-enabled with `chatwork send` support
- Subagent CLI execution skill (`common_skills/subagent-cli.md`) for delegating shell tasks to Claude Code subprocess

### Fixed

- Chatwork send rejects with clear error when WRITE token is not configured (previously silent failure)
- Skill/procedure invocation instruction in `memory_guide` updated to reference `skill` tool (progressive disclosure)

## [0.4.0] - 2026-02-25

### Added

#### Execution & Architecture
- 3-path execution separation — Heartbeat/Inbox/TaskExec with independent locks and trigger-based prompt filtering
- Tiered System Prompt — 4-tier progressive reduction (T1 Full → T4 Minimal) based on context window size
- Prompt injection defense with boundary labeling (`trusted`/`medium`/`untrusted` trust levels on tool results and Priming data)
- `debug_superuser` flag for unrestricted file/command access bypass (debug Anima support)

#### Supervisor & Organization
- Supervisor tools expansion — 6 new tools for manager Animas (`org_dashboard`, `ping_subordinate`, `read_subordinate_state`, `delegate_task`, `task_tracker`, `restart_subordinate`)
- Per-anima denied command enforcement from `permissions.md`

#### Memory & Knowledge
- Tool result consolidation — persist tool results to long-term memory via daily consolidation
- Procedures/knowledge separated injection into system prompt (distinct budget allocation)
- `write_memory_file` enables `common_knowledge/` writes with improved hints
- `read_file` hardening — dynamic line limits, line numbers, code block formatting, safety notes, partial reads

#### Communication & UI
- Messaging data model unification — DM/Message event names consolidated, `dm_logs` deprecated (activity_log is primary)
- Board reverse pagination — newest messages first with infinite scroll
- Board DM list UI improvements — mini avatars, sorting, layout optimization
- Activity timeline — per-anima selection fix and trigger-based grouping
- Chatwork `files`/`download` subcommands

#### Configuration
- `status.json` as Single Source of Truth for Anima model configuration (2-layer resolution: status.json → anima_defaults)
- DM log rotation registered as daily system cron in LifecycleManager
- Orphan Anima archival before auto-deletion

### Fixed

- Context window exceeded: automatic tier downgrade with hard truncation fallback
- `max_tokens` default raised from 4096 → 8192
- LiteLLM streaming empty response diagnostics and ContextVar reset safety
- MCP integer type validation auto-relaxation and rate limit error messages
- Setup page password configuration failure
- Activity timeline grouping — per-anima tracking eliminates cross-anima orphans
- Command meta-character blanket rejection relaxed to blocklist approach
- Final iteration tool exclusion to force final text answer
- DM display issues — dedup, garbage pair filter, arrow notation
- Board offset calculation for 3+ page channels
- Board infinite scroll completion
- Skill descriptions included in system prompt `memory_guide` section
- Heartbeat tool instruction and org context directory scan
- `check_permissions` external tool enumeration bug and `task_tracker` private method usage
- `permissions.md` section header inconsistency and DM question intent
- 3-path execution review fixes — `state_file_lock`, inbox status, wake signal
- 24 failing tests updated to match current source code

### Changed

- `injection.md` model info abolished — `status.json` is now the sole model config source
- `identity.md`/`injection.md` placed immediately after Group 1 to guarantee personality resolution before any context
- Remove system prompt duplicates and unify legacy terminology

## [0.3.1] - 2026-02-25

### Changed

- Update all default models to current generation: Opus 4 → Opus 4.6 ($5/$25, 67% cheaper), Sonnet 4 → Sonnet 4.6 (same price, 1M context), Haiku 4.5 → GPT-4.1-mini / Gemini 2.5 Flash
- Role templates updated: engineer/manager use claude-opus-4-6, writer/general/researcher use claude-sonnet-4-6
- Context window map: add 1M entries for Opus 4.6, Sonnet 4.6, GPT-4.1 family
- Setup wizard: update provider model lists to current generation
- Centralize default model name into `DEFAULT_ANIMA_MODEL` constant — future model updates only need 1 line change + role templates

### Fixed

- Orphan directory prevention: 3-layer defense (pre-creation validation, automatic cleanup, config consistency check)
- `read_memory_file` returns directory listing on File not found instead of bare error
- ToolCallRecord dataclass JSON serialization error
- ARG_MAX exceeded: oversized system prompts passed via temp file

### Added

- Azure OpenAI `api_version` / Vertex AI credential passthrough to LiteLLM
- `CHANGELOG.md` with auto-generation script (`scripts/generate_changelog.py`)
- SSE/IPC layer separation — producer task decoupled architecture
- Unified outbound rate limiting for `send_message` / `post_channel`

### Performance

- Reduce system prompt bloat: remove s_builtin section, add knowledge budget cap



## [0.3.0] - 2026-02-25

First official release. AnimaWorks is a framework that treats AI agents not as
tools but as autonomous individuals ("Anima"), each with their own identity,
memory, and decision-making criteria.

### Added

#### Core Framework
- Anima lifecycle management — create, delete, disable, enable with CLI and API
- Process Supervisor — each Anima runs as an isolated child process with Unix Domain Socket IPC
- Hierarchical organization — `supervisor` field defines reporting structure, messaging-based communication
- Role templates — 6 preset roles (engineer, manager, writer, researcher, ops, general) with model/parameter defaults
- 3-layer config resolution — per-anima override > role template > global defaults
- Unified credential management with config.json cascade

#### Execution Engine
- Mode S (SDK) — Claude Agent SDK with Claude Code subprocess, streaming, PreCompact hooks
- Mode A (Autonomous) — LiteLLM + tool_use loop for GPT-4o, Gemini Pro, Ollama models with tool support
- Mode B (Basic) — framework-mediated I/O for lightweight/tool-less models
- Automatic mode resolution via wildcard pattern matching on model names
- Session chaining — automatic context overflow detection and new session creation
- Streaming support across all execution modes with SSE relay
- ARG_MAX protection — oversized system prompts passed via temp file
- Context tracking with message_start event parsing (S mode)

#### Memory System
- RAG engine — ChromaDB + intfloat/multilingual-e5-small (384-dim) with incremental indexing
- Knowledge graph — NetworkX-based spreading activation with Personalized PageRank
- Priming layer — 5-channel parallel automatic recall injected into system prompt
  - A: Sender profile, B: Recent activity, C: Related knowledge, D: Skill match, E: Pending tasks
- Dynamic budget allocation by message type (greeting/question/request/heartbeat)
- Consolidation — daily episode→knowledge synthesis (NREM sleep analog) + weekly merge/compression
- Active forgetting — 3-stage synaptic homeostasis (downscaling → reorganization → complete forgetting)
- Unified activity log — all interactions recorded as JSONL timeline per Anima
- Streaming journal — crash-resistant Write-Ahead Log for streaming output recovery
- Conversation memory with automatic compression (display 20 / trigger 50 / retain 20)
- Shared user memory — cross-Anima user profiles in shared/users/
- Atomic file writes with fsync and two-stage recovery

#### Communication
- Internal messaging via Messenger (send_message) with async delivery
- Board — shared channels (append-only JSONL) with mentions and DM history
- External messaging — Slack (Socket Mode + Webhook) and Chatwork integration
- Unified outbound routing — auto-detect internal Anima vs external platform
- Human notification — call_human with multi-channel support (Slack, Chatwork, LINE, Telegram, ntfy)
- Outbound rate limiting — 3-layer cascade prevention for message storms
- DM gratitude loop and board pollution suppression

#### Autonomy
- Heartbeat — periodic self-check with customizable checklist
- Cron — scheduled tasks with YAML definition, async parallel execution
- Background task submission and execution
- Task queue with persistence, deadline enforcement, and delegation prompt injection
- Heartbeat/conversation parallelization with lock separation

#### System Prompt
- 6-group structured prompt builder (environment → identity → situation → memory → organization → meta)
- Distilled knowledge injection (knowledge/ + procedures/, 10% of context budget)
- Dynamic tool guide generation per execution mode
- Behavior rules with MUST constraints

#### Web UI
- FastAPI server with WebSocket real-time updates
- SPA dashboard with activity timeline, status panels, and memory viewer
- 3D office workspace with pathfinding, idle behaviors, and desk layout
- Visual novel-style conversation screen with expression variants
- Board UI — channel/DM browsing and posting
- Setup wizard (GUI) with language selection (17 languages)
- Multi-user authentication (password + localhost trust)
- Mobile responsive design (iPad Safari viewport fix, touch support)
- SSE streaming for chat and heartbeat responses
- Infinite scroll pagination for conversation history
- Multimodal image input in chat

#### Tools
- External tool framework — auto-discovery, creation, hot-reload, unified dispatch
- Web search and X (Twitter) search
- Slack and Chatwork messaging
- Gmail integration
- GitHub and AWS integration
- Image generation — NovelAI API, fal.ai (Flux), Meshy (3D models)
- Transcription (Whisper) and local LLM (Ollama)
- Supervisor model control — parent Anima can change child's model and restart

#### Asset System
- Character image generation with bust-up expression variants
- Vibe Transfer for style consistency across team
- 3D model generation via Meshy API with FBX→glTF conversion
- Asset reconciler — periodic batch generation for missing assets
- 3-layer cache (API / delivery / compression) for 3D models

#### CLI
- `animaworks init` — workspace initialization with safe merge and full reset modes
- `animaworks server` — start/stop/restart with PID file management
- `animaworks chat` / `animaworks send` — interactive and one-shot messaging
- `animaworks create-anima` / `animaworks delete-anima` — Anima management from character sheets
- `animaworks index` — RAG index management
- `animaworks config` — configuration management with export-sections
- `animaworks board` — Board channel management
- One-liner setup script for quick installation

#### DevOps
- Publish script — private→public repo sync with rsync, PII scan (Claude Code), and changelog
- Apache-2.0 license with SPDX headers
- Memory evaluation framework — 3 ablation experiments with synthetic datasets
- Comprehensive test suite (unit + E2E)

### Changed
- Migrated from distributed architecture (Gateway + Worker + Redis) to monolithic FastAPI server
- Renamed execution modes from A1/A2/B to S/A/B
- Switched license from AGPL-3.0 to Apache-2.0
- Moved model mode patterns from config.json to models.json
- Tool permissions changed from whitelist to default-allow (blacklist) model

[Unreleased]: https://github.com/xuiltul/animaworks/compare/v0.17.0...HEAD
[0.17.0]: https://github.com/xuiltul/animaworks/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/xuiltul/animaworks/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/xuiltul/animaworks/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/xuiltul/animaworks/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/xuiltul/animaworks/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/xuiltul/animaworks/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/xuiltul/animaworks/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/xuiltul/animaworks/compare/v0.9.2...v0.10.0
[0.9.2]: https://github.com/xuiltul/animaworks/compare/v0.9.1...v0.9.2
[0.9.1]: https://github.com/xuiltul/animaworks/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/xuiltul/animaworks/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/xuiltul/animaworks/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/xuiltul/animaworks/compare/v0.6.3...v0.7.0
[0.6.3]: https://github.com/xuiltul/animaworks/compare/v0.6.2...v0.6.3
[0.6.2]: https://github.com/xuiltul/animaworks/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/xuiltul/animaworks/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/xuiltul/animaworks/compare/v0.5.5...v0.6.0
[0.4.3]: https://github.com/xuiltul/animaworks/compare/v0.4.2...v0.4.3
[0.4.0]: https://github.com/xuiltul/animaworks/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/xuiltul/animaworks/compare/v0.3.0...v0.3.1
