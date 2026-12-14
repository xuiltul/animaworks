<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/operations/recovery.md -->
<!-- i18n: source-sha256=db660014e88667a176baa5ed82906ab848781aedf4d58ec5de4b5215383a1e28 generated=2026-12-14 engine=codex model=gpt-6 translator=2 -->

> Confirmed commit: d6bad2fc4

# Shift handover and recovery

## When work looks stalled

Use the same data directory and gateway. Start with read-only checks.

```sh
animaworks status
animaworks anima list --local
animaworks task board --all
animaworks cost --today
```

A local listing does not establish liveness. Check server response, member status and recent activity in order. Use the actual ID with `animaworks task show TASK_ID`. A deadline passing does not establish that an external action succeeded.

Compare chat, scheduled runs and retries over the same interval. Estimates depend on configuration and recorded usage. Reconcile billing against provider statements.

## Preserve state

1. Pause intake and record in-flight work and completed side effects. Assess downtime, then confirm the target server and writers have stopped.
2. Capture a consistent copy of the full data root in approved storage. Copying `shared/taskboard.sqlite3` alone misses settings, conversations and results. Inventory separately managed shared storage too.
3. Archives can contain credentials and personal information. Restrict access and retention. Keep them out of public repositories and sites.

## Before resuming

Restore separately with outbound delivery and automated runs blocked. Reconcile unfinished IDs, the last send and external outcomes before an owner decides what to retry. Avoid running both copies. Verify one job and its report before reopening intake. See [migration notes](slim-runtime-migration.md).
