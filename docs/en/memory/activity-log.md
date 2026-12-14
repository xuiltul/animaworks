<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/memory/activity-log.md -->
<!-- i18n: source-sha256=ad8f3019d84b0a0b9d8f556b4bd3c74e0a08a92384cc02353589afc3ff1aed3d generated=2026-12-14 engine=codex model=gpt-6 translator=2 -->

> Confirmed commit: d6bad2fc4

# Activity Log

`core/activity/` records Anima's messages, executions, memory operations, and more in chronological order. The public API is `core/activity/logger.py`'s `ActivityLogger`, and records are appended to `{anima_dir}/activity_log/{date}.jsonl`.

## Entries

Each JSONL line is a single event. The basic fields are `ts` (timestamp), `type` (event type), `content`, `summary`, `from`, `to`, `channel`, `tool`, `meta`, `origin`, `origin_chain`, and `ctx`. Empty values are omitted at save time. Internally, `from_person` and `to_person` are used, and in JSON they are output as `from` and `to`, respectively.

There is no closed enum for event types; the caller records them according to the use case. Current representative examples are as follows.

| Category | Event Examples |
|---|---|
| Conversation and communication | `message_received`, `response_sent`, `message_sent`, `channel_post`, `channel_read`, `human_notify`, `human_reply` |
| Execution and status | `tool_use`, `tool_result`, `error`, `heartbeat_start`, `heartbeat_end`, `cron_executed`, `inbox_processing_start`, `inbox_processing_end` |
| Memory and integration | `memory_write`, `issue_resolved`, `knowledge_outcome`, `consolidation_start`, `consolidation_end` |
| Tasks and skills | `task_created`, `task_updated`, `task_exec_start`, `task_exec_end`, `task_wait_resumed` |

Old `dm_sent` and `dm_received` are treated as `message_sent` and `message_received`, respectively, at load time.

## Streaming Journal

`core/memory/conversation/streaming_journal.py`'s `StreamingJournal` sequentially records text fragments and tool start and end events to `shortterm/streaming_journal_{session_type}.jsonl` during LLM response streaming. On normal completion, `done` is recorded to close the journal. If the process terminates abnormally, the response text and tool execution status can be recovered from the remaining records at the next startup. Writes occur when 500 characters are reached, or when 1 second has elapsed since the last flush.

## Retention and Rotation

`ActivityLogger` also provides read access for search, timeline display, and more. Log retention volume, duration, and rotation timing are managed via `activity_log` configuration, with execution handled by the supervisor. See the [configuration reference](../reference/config.md) for the list of configuration items.
