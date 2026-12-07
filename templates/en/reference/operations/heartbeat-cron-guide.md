# Scheduled Execution Configuration and Operations

Configuration and operations guide for Heartbeat (periodic patrol) and Cron (scheduled tasks).
Refer to this when you want to change the behavior of scheduled execution or add a new scheduled task.

## What Is a Heartbeat

A heartbeat is a mechanism in which a Digital Anima automatically starts periodically, checks the situation, and plans.
It automates the same behavior as a human periodically checking their inbox and reviewing work in progress.

### The Role of the Heartbeat: Responding to Change and Taking a Step Toward Goals

The heartbeat receives the input gathered by the harness (the reason it woke up, changes since last time, goals, spontaneous cases, and the remaining number of contacts to people) and proceeds in the following order.

1. Among changes, handle those that the inbox, cron, and automatic resumption of waits do not pick up.
2. Advance one spontaneous case whose triggers are all present, and leave a deliverable.
3. If there is none, take just one step, within the permitted scope, on the goal with the largest gap, and register it as a spontaneous case.
4. Prepare for upcoming scheduled events.
5. Finally, call `heartbeat_done` and record the outcome, how it was presented, and the time you want to wake next.

Long work (coding, large numbers of tool calls) is handed to your own TaskExec via `submit_tasks`, or delegated via `delegate_task` if you have subordinates.

Submitted tasks are executed by the **TaskExec path**, independently of the periodic Heartbeat.
TaskExec obtains executable persistent tasks from the authoritative TaskStore. Wake notifications and recovery are managed by the host, and the old LLM JSON files are not monitored.

### Parallel Operation of Heartbeat and Conversation

Because the heartbeat and conversation with humans are managed with **separate locks**, they can operate simultaneously.
Even during heartbeat execution, messages from humans can be responded to immediately.

### Submitting tasks with submit_tasks

When a task to be executed is discovered during a heartbeat, submit the task with the `submit_tasks` tool:

```
submit_tasks(batch_id="hb-20260301-api-test", tasks=[
  {"task_id": "api-test", "title": "APIテスト実施",
   "description": "Slack API接続テストを実施し、全エンドポイントの結果をレポートにまとめる。完了後 aoi に報告する。"}
])
```

After validation, `submit_tasks` saves the task and the complete execution input together in a single authoritative TaskStore.
Acquisition of execution rights and attempt history are managed by the host. `in_progress` is for viewing, and the agent declares `done` / `pending` / `cancelled` via `update_task`. An interrupted pending task is explicitly resumed by specifying `resume: true` for the same ID, and is not replaced by a separate task.

**Long-running CLI tools** (`animaworks-tool submit …`) are registered in the TaskStore as `task_type="command"`, and the PendingTaskExecutor acquires an attempt and runs it in the background. Check the completion result via `state/background_tasks/{task_id}.json` and the notification. For details, see `common_knowledge/operations/background-tasks.md`.

**Note**: Do not edit the storage destination directly. The old `state/task_queue.jsonl` and `state/pending/` are kept as evidence for migration/export and are not used as the active submission destination.

Even for a single task, use `submit_tasks` (one entry in the tasks array).
Run multiple independent tasks in parallel with `parallel: true`, and specify `depends_on` when there are dependencies.
For details, see task-management.

### Heartbeat trigger types

There are two types of heartbeat triggers:

| Trigger | Description |
|---------|------|
| Periodic heartbeat | Started periodically by APScheduler according to `config.json`'s `heartbeat.interval_minutes` |
| Message trigger | Started immediately when an unread message arrives in the Inbox (processed as an Inbox path) |

The message trigger is started by a JSON file change notification in the Inbox. In case a notification is missed, unread messages are rechecked every 45 seconds.
Only one Inbox process runs at a time, and messages that arrive during execution are processed together in the next round. On a Provider error, wait for the recovery time in `rate_guard` and leave the unread messages.
There is no startup filter by received intent, and no message-originated cooldown / cascade suppression. The reply policy is in the system prompt's behavior rules.

## HEARTBEAT.md Configuration

`HEARTBEAT.md` is the configuration file for each Anima, defining active hours and check items.
The heartbeat execution interval can be set via `heartbeat.interval_minutes` in `config.json` (1–1440 minutes, default 30). It cannot be changed in `HEARTBEAT.md`.
Each Anima is assigned a name-based offset of 0–9 minutes to distribute simultaneous startups.
File path: `~/.animaworks/animas/{name}/HEARTBEAT.md`

When a supervisor edits the `HEARTBEAT.md` of a subordinate Anima, use `read_memory_file` / `write_memory_file` rather than direct file operations, and specify with a relative path such as `../{anima_name}/HEARTBEAT.md`.

### Format

```markdown
# Heartbeat: {name}

## 活動時間
9:00 - 22:00

## 目標
1. 顧客の未解決を Issue につなぐ
   - 目的: 約束台帳の全件が Issue につながっている
   - 測る物: Issue の無い件数
   - データの場所: 約束台帳
   - してよい範囲: Issue の起票と担当の割り当て
   - 出し方: 下書き（既定）／黙ってやる／知らせる／聞く

## 変化の材料
digest_command: scripts/open-promises.sh
```

### Configuration Fields

**Execution interval**:
- Set via `heartbeat.interval_minutes` in `config.json` (1–1440 minutes, default 30), or via `heartbeat_interval_minutes` in `status.json`
- With `next_wake_minutes` in `heartbeat_done`, the next wake can be brought forward to a minimum of 20 minutes (`heartbeat.min_next_wake_minutes`). It can be delayed only up to the current interval, and if not called, the current interval remains

**Active hours**:
- Written in `HH:MM - HH:MM` format (e.g., `9:00 - 22:00`)
- Outside these hours, the heartbeat does not start
- Default when unset: 24 hours (all time slots)
- The timezone can be set via `system.timezone` in `config.json`. When unset, the system timezone is automatically detected

**Goals**:
- 1–3 entries. For each entry, write the purpose, what to measure, where the data is, the permitted scope, and how to present it
- The contents of HEARTBEAT.md excluding active hours and change materials enter the prompt directly as "goals"
- Reading the inbox, time-driven work, and cron inspection are handled by their respective paths (inbox, cron, time-waiting tasks)

**Change materials** (optional):
- One line in `digest_command: <シェルコマンド>`. Executed immediately before the heartbeat using the same mechanism as cron commands, and the output is appended to "changes since last time"
- If the output is the same as last time, it becomes a single line: "Unchanged: … (checked at time T)"

### Execution Model (Cost Optimization)

When `background_model` is configured, Heartbeat / Inbox / Cron are executed with that model instead of the main model.
Chat (dialogue with humans) and TaskExec (actual work) maintain the main model.

Configuration method: `animaworks anima set-background-model {名前} claude-sonnet-5-5`
See the "Background Model" section in `reference/operations/model-guide.md` for details.

### Heartbeat internal behavior

- **Crash recovery**: If the previous heartbeat failed, error information is saved in `state/recovery_note.md`. It is injected into the prompt on the next startup, and the file is deleted after recovery.
- **Changes since last time**: From the activity_log, cron logs, and task status, messages per sender, cron starts/skips/failures, task status changes, resolved waits, human replies, and fallbacks are gathered into the prompt (with an upper size limit).
- **Self-initiated items**: Self-initiated items registered/recorded in `heartbeat_done` remain in `state/initiatives.jsonl` (up to 10 open). A weekly evaluation (supervisor's `review_initiative`, GitHub status, 7 days of no response) assigns accepted/ignored/rejected, and the acceptance rate appears in the next heartbeat.
- **Session time limit** (`config.json`'s `heartbeat`): After `soft_timeout_seconds` (default 300 seconds) elapses, a wrap-up reminder is injected; if `hard_timeout_seconds` is set, the session is forcibly terminated at that number of seconds (default 0 = disabled).
- **Automatic compaction when idle**: `heartbeat.idle_compaction_minutes` (default 10 minutes) — idle automatic compaction runs after this time has elapsed since the stream ended (a setting on the execution engine side).

### Scheduling Method for Periodic Heartbeats

The heartbeat fires via **polling every minute** (`_heartbeat_check`). It starts when the effective interval (after Activity Level application, minimum 5-minute rounding, name-based 0–9 minute offset) has passed since the previous `heartbeat_start`, or when the time reserved by the previous `heartbeat_done` (`state/heartbeat_next.json`) arrives. Reservations persist across restarts, and when the file is missing or corrupted, it runs according to the interval.

For full-profile models (when `harness_profile` in models.json is absent or `full`) and for rounds where fallback switched to a full model, it wakes according to the interval without using reservations, and is cut off at `heartbeat.full_profile_hard_timeout_seconds` (default 900 seconds).

### Background tools (core/tasks/background.py）

`core/tasks/background.py` is not the heartbeat/Cron schedule itself, but handles **background execution of long-running tool calls** (including JSON persistence of status). For operational details and CLI paths, see `common_knowledge/operations/background-tasks.md` as well.

#### BackgroundTaskManager

- **Storage location**: `state/background_tasks/{task_id}.json`. `task_id` is the first 12 characters of the UUID (hex). Each file records `task_id`, `anima_name`, `tool_name`, `tool_args`, `status`, `created_at`, `completed_at`, `result`, `error`.
- **Status (`TaskStatus`)**: `pending` / `running` / `completed` / `failed`. In `submit` / `submit_async`, JSON is written with `running` immediately after submission, and updated to `completed` / `failed` on completion or exception.
- **Execution API**: `submit(tool_name, tool_args, execute_fn)` executes a synchronous callable in a thread pool via `run_in_executor` in `asyncio`. `submit_async` awaits an asynchronous callable as-is. It provides `get_task` (memory first, disk if absent), `list_tasks` (also merges JSON on disk, newest creation time first), and `active_count` (the number of `running` in memory).
- **Completion callback**: The async function passed to `on_complete` is called after the task is saved. Even if an exception occurs in the callback, the task result is retained and only logged (typically combined with writing to `state/background_notifications/`, a path where it is read and deleted at the **next heartbeat** and incorporated into the conversation context).
- **Candidate determination `is_eligible(tool_name)`**: If a key exists in the map, it is a background target. Keys accept both of the following: (1) **schema name** (e.g., `generate_3d_model`) — such as Mode A external tool dispatch. (2) **`ツール名:サブコマンド`** (e.g., `image_gen:pipeline`) — entries in `background_eligible: true` in each tool module's `EXECUTION_PROFILE` are registered in this format by `get_eligible_tools_from_profiles()` (such as the Mode S `submit` path).
- **Building the candidate tool map `from_profiles()`**: The following three layers are merged with dict `update`, with **later entries winning** and overriding. (1) `_DEFAULT_ELIGIBLE_TOOLS` (code default) (2) argument `profiles` (`EXECUTION_PROFILE` aggregation) (3) argument `config_eligible` (usually `名前 → 秒` expanded from `threshold_s` in `background_task.eligible_tools` of `config.json`). Values are expected seconds (integers) for profile integration.
- **Code defaults `_DEFAULT_ELIGIBLE_TOOLS` (seconds)**: `generate_character_assets` 30, `generate_fullbody` / `generate_bustup` / `generate_icon` / `generate_chibi` 30 each, `generate_3d_model` / `generate_rigged_model` / `generate_animations` 30 each, `local_llm` 60, `run_command` 60.
- **Cleanup `cleanup_old_tasks(max_age_hours=24)`**: `status` deletes JSON where `completed_at` in `completed` / `failed` is **older than the time specified by the argument (default 24 hours)**. In addition, files that remain in `running` and have passed **more than 48 hours** since `created_at` are deleted as crash orphans. The return value is the number deleted.
- **Retention time**: The completed task retention time for `cleanup_old_tasks` is specified by the argument `max_age_hours` (default 24 hours). There is no corresponding `config.json` configuration key.

- **Other server scheduled jobs**: Separately from the per-Anima `cron.md`, the lifecycle registers system Crons such as memory maintenance and RAG (e.g., daily consolidation at 02:00, daily indexing at 04:00). Times are based on the configured timezone.

### Hot Reload of Heartbeat Configuration

When HEARTBEAT.md is updated on the filesystem, `_check_schedule_freshness()` detects the change at the next heartbeat execution, and SchedulerManager automatically reloads the schedule.
No server restart is required (MAY skip restart). APScheduler jobs are re-registered.

## Per-anima Heartbeat Interval Configuration

### Configuration in status.json

The root administrator can configure Anima-specific `heartbeat_interval_minutes` in root CLI/API. Values are stored in a root-owned `status.json` and are not edited by the Anima process.

```json
{
  "heartbeat_interval_minutes": 60
}
```

- Configurable range: 1–1440 minutes (1 day)
- If unset: falls back to `heartbeat.interval_minutes` of `config.json` (default 30 minutes)
- `status.json` is root-owned. The administrator can set individual overrides in `animaworks config set animas.<name>.heartbeat_interval_minutes <minutes>` while the server is stopped. While the server is running, the CLI applies them via the root API. The Anima process does not edit this file.

### Recommended Guidelines

| Situation | Recommended interval | Reason |
|------|----------|------|
| During an active development project | 15–30 minutes | Frequent status checks are needed |
| Normal operations | 30–60 minutes | Default. A balanced frequency |
| Low load / standby state | 60–120 minutes | Cost saving. Longer when there are no tasks |
| Long-term dormancy / inactive | 120–1440 minutes | Minimal polling to check status |

### Relationship with Activity Level

When a global Activity Level (10%–400%) is configured, the effective interval is calculated with the following formula:

```
実効間隔 = ベース間隔 / (Activity Level / 100)
```

Example: base 30 minutes, Activity Level 50% → effective 60 minutes
Example: base 30 minutes, Activity Level 200% → effective 15 minutes

- The lower bound of the effective interval is 5 minutes (no matter how much it is boosted, it never goes below 5 minutes)

### Activity Schedule (automatic switching by time slot / night mode)

A mechanism that automatically switches the Activity Level according to time slots.
Use it when you want to reduce costs at night or on holidays, or when you want it to be active only during business hours.

#### Mechanism

- Set time-slot entries in `activity_schedule` of `config.json`
- Check the current time every minute and automatically change the Activity Level to the level of the matching time slot
- When the Activity Level changes, the heartbeats of all Anima are immediately rescheduled

#### Configuration format

Each entry has three fields: `start` (start time), `end` (end time), and `level` (Activity Level %):

```json
{
  "activity_schedule": [
    {"start": "09:00", "end": "22:00", "level": 100},
    {"start": "22:00", "end": "06:00", "level": 30}
  ]
}
```

- Times are in `HH:MM` format (24-hour notation)
- **Cross-day support**: start > end can be specified, such as `"22:00"` to `"06:00"` (covers late-night hours)
- `level` is in the range 10–400
- Up to 24 entries
- An empty array `[]` disables schedule mode (returns to a fixed Activity Level)

#### Configuration method

- **Settings UI**: Night mode checkbox + time slot and level settings
- **API**: Send the above JSON to `PUT /api/settings/activity-schedule`
- **root configuration API**: Use the Settings UI, or send the above JSON to `PUT /api/settings/activity-schedule`. Do not edit `config.json` directly from the Anima process

#### Notes

- When the Activity Level is changed manually, the schedule entry matching the current time slot is also updated accordingly
- The schedule is also applied immediately at server startup (set to the matching level based on the time at startup)
- If no time slot matches, the last configured Activity Level is maintained

## What is a Cron task

Cron is "a task that runs automatically at a fixed time." Whereas heartbeat is "periodic polling," Cron is "scheduled work."

Examples:
- Create a work plan every morning at 9:00
- Do a weekly review every Friday at 17:00
- Run a backup script every day at 2:00

## Configuration of cron.md

Cron tasks are defined in `cron.md` in Markdown + YAML format.
File path: `~/.animaworks/animas/{name}/cron.md`

When a supervisor edits the `cron.md` of a subordinate Anima, use `read_memory_file` / `write_memory_file` rather than direct file operations, and specify it with a relative path such as `../{anima_name}/cron.md`.

### Basic format

Each task begins with a `## タスク名` heading, and a standard 5-field cron expression is written at the beginning of the body with a `schedule:` directive.

```markdown
# Cron: {name}

## 毎朝の業務計画
schedule: 0 9 * * *
type: llm
長期記憶から昨日の進捗を確認し、今日のタスクを計画する。
理念と目標に照らして優先順位を判断する。
結果は state/current_state.md に書き出す。

## 週次振り返り
schedule: 0 17 * * 5
type: llm
今週のepisodes/を読み返し、パターンを抽出してknowledge/に統合する。
```

The old format (a format that writes the schedule inside parentheses, such as `## タスク名（毎日 9:00 JST）`) is automatically converted to the new format at server startup or with `animaworks migrate`.

### CronTask schema

Each task is internally parsed into the following `CronTask` model:

| Field | Type | Default | Description |
|-----------|------|-----------|------|
| `name` | str | (required) | Task name. Extracted from the `##` heading |
| `schedule` | str | (required) | Standard 5-field cron expression. Extracted from the `schedule:` directive |
| `type` | str | `"llm"` | Task type: `"llm"` or `"command"` |
| `description` | str | `""` | LLM-type instruction text (used with type: llm) |
| `command` | str \| None | `None` | Command-type bash command |
| `tool` | str \| None | `None` | Command-type internal tool name |
| `args` | dict \| None | `None` | Tool arguments (YAML format) |
| `skip_pattern` | str \| None | `None` | Command type: skip the follow-up LLM if stdout matches this regular expression |
| `trigger_heartbeat` | bool | `True` | Command type: if `False`, skip the follow-up cron LLM after command output |

## LLM-type Cron task

`type: llm` is a task executed by an agent (LLM) with judgment and thinking.
The instruction written in description is passed to the agent as a prompt.

### Characteristics

- The agent uses tools, searches memory, and makes judgments
- Results are non-deterministic (output differs per task)
- Execution requires model API calls (costs are incurred)

### Description example

```markdown
## 毎朝の業務計画
schedule: 0 9 * * *
type: llm
昨日の episodes/ を読み返し、今日のタスクを計画する。
優先順位は理念と目標に照らして判断する。
結果は state/current_state.md に書き出す。
正本タスク一覧（`list_tasks`） の未着手タスクも確認し、必要なら優先度を見直す。
```

description (the body after the `type:` line) SHOULD include the following:
- What to check (input)
- How to judge (criteria)
- What to output (deliverable)

## Command-type Cron task

`type: command` is a task that executes a fixed command or tool without going through the agent's judgment.
It is suitable for deterministic processing (backup, notification sending, etc.).

### bash command type

```markdown
## バックアップ実行
schedule: 0 2 * * *
type: command
command: /usr/local/bin/backup.sh
```

Write the bash command on a single line in `command:`.
The command is executed via the shell.

### Internal tool type

```markdown
## Slack朝の挨拶
schedule: 0 9 * * 1-5
type: command
tool: slack_send
args:
  channel: "#general"
  message: "おはようございます！本日もよろしくお願いします。"
```

Write the internal tool name in `tool:` and the arguments in YAML format in `args:`.
args is parsed as a YAML indented block (2-space indent).

### Command-type follow-up control

For a Command-type task, if the command exits normally and there is stdout, its output is passed to the LLM for follow-up analysis (executed in a context equivalent to heartbeat).

- **`trigger_heartbeat: false`** — Skip the follow-up LLM (when analysis of the output is unnecessary)
- **`skip_pattern: <正規表現>`** — Skip the follow-up if stdout matches this regular expression

```markdown
## ログ取得（出力分析不要）
schedule: 0 8 * * *
type: command
trigger_heartbeat: false
command: /usr/local/bin/fetch-logs.sh

## 監視チェック（"OK" のときは分析不要）
schedule: */15 * * * *
type: command
skip_pattern: ^OK$
command: /usr/local/bin/health-check.sh
```

### Choosing between LLM type and Command type

| Aspect | LLM type | Command type |
|------|--------|-----------|
| Is judgment needed? | Yes | No |
| API cost | Yes | No |
| Output predictability | Non-deterministic | Deterministic |
| Suitable tasks | Planning, review, writing | Backup, notification sending, data retrieval |
| Handling on error | Agent handles autonomously | Only recorded in the log |

Guidelines when unsure:
- "Just doing the same thing every time" → Command type (SHOULD)
- "Judgment changes depending on the situation" → LLM type (SHOULD)
- "Command execution + interpretation of results" → LLM type, with command execution instructed in description

## Schedule notation

Write a **standard 5-field cron expression** in the `schedule:` directive of cron.md.

### Standard cron expression (required)

```
分 時 日 月 曜日
```

Examples:
- `0 9 * * *` — every day at 9:00
- `0 9 * * 1-5` — weekdays at 9:00
- `*/30 9-17 * * *` — every 30 minutes from 9:00 to 17:00
- `0 2 1 * *` — the 1st of every month at 2:00
- `0 17 * * 5` — every Friday at 17:00

The time zone can be configured in `system.timezone` of `config.json`. If unset, the system time zone is automatically detected.

### Migration from Japanese schedules

cron.md written in the old format (`## タスク名（毎日 9:00 JST）`) is automatically converted to standard cron expressions at server startup or with `animaworks migrate`. Conversion mapping table:

| Japanese notation | cron expression example |
|-----------|----------|
| `毎日 HH:MM` | `0 9 * * *` |
| `平日 HH:MM` | `0 9 * * 1-5` |
| `毎週{曜日} HH:MM` | `0 17 * * 5` (Friday) |
| `毎月N日 HH:MM` | `0 9 1 * *` |
| `X分毎` | `*/5 * * * *` |
| `X時間毎` | `0 */2 * * *` |

`隔週`, `毎月最終日`, and `第N曜日` cannot be automatically converted. Write the cron expression manually.

## How to check cron_logs

Cron task execution results are recorded in the server log.
They are also broadcast as `anima.cron` events via WebSocket.

How to check the logs:
- Server log: INFO level of the `animaworks.lifecycle` logger
- Web UI: Displayed in the dashboard activity feed
- episodes/: For LLM-type tasks, the agent itself writes logs to episodes/ (SHOULD)

The results of LLM-type tasks are recorded as `CycleResult` and include the following information:
- `trigger`: `"cron"`
- `action`: Summary of the agent's actions
- `summary`: Summary text of the result
- `duration_ms`: Execution time (milliseconds)
- `context_usage_ratio`: Context usage rate

## Common Cron configuration examples

### Basic set (recommended for all Anima)

```markdown
# Cron: {name}

## 毎朝の業務計画
schedule: 0 9 * * *
type: llm
episodes/ から昨日の行動を確認し、正本タスク一覧（`list_tasks`） の未着手タスクを見直す。
今日の優先タスクを決め、state/current_state.md を更新する。

## 週次振り返り
schedule: 0 17 * * 5
type: llm
今週の episodes/ を読み返し、パターンや教訓を抽出する。
重要な知見は knowledge/ に書き出す。
繰り返し行った作業があれば procedures/ に手順化を検討する。
```

### External integration tasks

```markdown
## Slack日報送信
schedule: 0 18 * * 1-5
type: command
tool: slack_send
args:
  channel: "#daily-report"
  message: "本日の業務完了しました。詳細は明日の朝礼で共有します。"

## GitHub Issue 確認
schedule: 0 10 * * 1-5
type: llm
担当リポジトリの新しい Issue と PR を確認する。
重要なものがあれば supervisor に報告する。
```

### Memory maintenance

```markdown
## 知識の棚卸し
schedule: 0 10 1 * *
type: llm
knowledge/ の全ファイルを確認し、古い情報や矛盾する記載を整理する。
重要度の低い知識はアーカイブを検討する。

## 手順書の更新確認
schedule: 0 10 * * 1
type: llm
procedures/ の手順書を確認し、実際の運用と乖離がないか見直す。
変更があれば手順書を更新する。
```

### Commenting out

Wrap tasks you do not want to run in HTML comments:

```markdown
<!--
## 一時停止中のタスク
schedule: 0 15 * * *
type: llm
このタスクは一時的に停止中。
-->
```

`## ` headings inside comments are ignored by the parser.

## Hot reload of Cron configuration

When cron.md is updated, the schedule is automatically reloaded just like HEARTBEAT.md.
If an Anima itself rewrites cron.md, it is also reflected immediately (self-modify pattern).
A supervisor can edit a subordinate's `cron.md` / `HEARTBEAT.md` with the write memory tool. `AGENTS.md` change requests from authorized supervisors are also forwarded to root and authorized. To change `status.json`, use the corresponding supervisor-facing tool or root CLI/API. Do not write directly to root-owned files via Read / Write / Edit / apply_patch / `Path.write_text` / shell redirection, etc.

Behavior on reload:
1. Delete all existing cron jobs of the relevant Anima
2. Parse the updated cron.md and register new jobs
3. `Schedule reloaded for '{name}'` is output to the log

Notes when updating cron.md yourself:
- Place the `schedule:` directive immediately after the heading (`## タスク名`) (MUST)
- Write the schedule as a standard 5-field cron expression (MUST)
- Place the type line immediately after schedule (SHOULD)
