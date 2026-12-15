<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/memory/consolidation.md -->
<!-- i18n: source-sha256=6def11ed57b2a5b903d2ee0fe7413dc8e009ba771fd1a1de95ee66f81f6773dd generated=2026-12-15 engine=codex model=gpt-6 translator=2 -->

# Memory consolidation and review

Record decisions, failures and reusable procedures during work. Keep context in `episodes/`, verified knowledge in `knowledge/` and procedures in `procedures/`.

## Periodic reviews

Automatic daily and weekly consolidation and startup catch-up have been retired. The old `daily_enabled` and `weekly_enabled` flags have no effect. Specify the scope and frequency in the relevant Anima’s `cron.md` if periodic review is needed. Existing individual cron jobs still run.

## Runtime context

Heartbeat receives the task list, new results and outstanding inbox notices. Recent outgoing messages appear in Inbox and Heartbeat. Human notifications appear in chat and Heartbeat. Use `list_tasks` elsewhere. Idle time alone does not discard a session. Manual compaction and context-limit handoff remain available.

## Procedure Usage Tracking

Report incorrect or outdated procedures with `report_procedure_outcome` and a note. The outcome updates `success_count`, `failure_count` and `confidence` in frontmatter. The Anima that used the procedure edits it with `write_memory_file`.
