<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/guides/routine-work.md -->
<!-- i18n: source-sha256=f9e1ca7ad90f036148f95ff50491eebb3e7081e3fb4d3ecdc0b056bdd4cf3927 generated=2026-12-14 engine=codex model=gpt-6 translator=2 -->

> Verified commit: d6bad2fc4

# Design recurring work

Use Heartbeat to look for changes in work awaiting a reply. Use Cron to review the week every Friday at 17:00. For a one-time retest, [delegate the task](handoffs.md).

## 1. Rehearse the decision

A backlog led one team to consider starting a nightly job earlier. The monitoring specialist provided two nights of records. Both runs finished before the deadline, so the engineering lead kept the start time.

Before changing any settings, give Kaito this fictional example.

> The deadline is 06:00 every morning. Monday finished at 05:40, Tuesday at 06:10 and Wednesday has no record. Classify each day as on time, late or unknown. Tell me what needs attention. Do not change any settings.

Tuesday was ten minutes late. Wednesday is unknown. If the answer treats missing data as success, specify what to check when evidence is missing.

## 2. Give Heartbeat one objective

Paths are relative to the data directory (default `~/.animaworks`). Keep existing hours and goals in `animas/kaito/HEARTBEAT.md`. Add the following objective. Kaito only needs to check work he delegated.

> **Pending resend reviews**
>
> - Goal — Turn a review result into a decision.
> - Read delegated tasks and the previous report. Compare revisions and verdicts.
> - For a new verdict, summarize the revision, evidence and question for the human once.
> - Keep quiet if nothing changed. Mark inaccessible records as unknown. Do not reassign work or send external messages.

Active hours define a window. Check the [configuration](../operations/configuration.md) for the interval. Scheduled model calls also count toward usage.

## 3. Schedule a weekly review

This review runs at 17:00 on Fridays. Check `animas/kaito/cron.md` for a similar job first. Add a separate section only if it would not duplicate existing work. Times use the server’s configured time zone.

```markdown
## Weekly review of resend decisions
schedule: 0 17 * * 5
type: llm
Review this week's delegated resend tasks. Draft a summary of decisions,
open questions and missing evidence. Do not send or reassign anything.
```

The title and instructions can use the team’s language. This example asks for a draft of decisions, open questions and missing evidence, without sending or reassigning anything.

## 4. Verify the first run and stop if needed

Check the [activity log](../memory/activity-log.md) for the scheduled run and its outcome. If missing, check server and member availability, time zone, heading, five-field schedule and registration warnings. Read the draft to assess the result.

To end the trial, remove only the added goal and Cron section. Check the next scheduled time after the change takes effect. Inspect previously submitted work separately on the [task board](../architecture/tasks.md).

[How runs start](../architecture/lifecycle.md) · [All guides](../README.md)
