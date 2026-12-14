<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/guides/handoffs.md -->
<!-- i18n: source-sha256=b8db5353ba3db4dfb1fee66c56de61c98d712ea4148f6dfa3465702adec5a713 generated=2026-12-14 engine=codex model=gpt-6 translator=2 -->

> Verified commit: d6bad2fc4

# Hand off work and verify results

In [your first team](first-team.md), you decided to let users preview text before resending. Now check the proposed behavior on paper.

## Choose how to pass work on

One research team approved a change on its board. Two days later the researcher still listed it as awaiting a decision. A direct follow-up got the change and report moving. Choose a channel based on what you expect next.

|Goal|Method|Example|
|---|---|---|
|Inform everyone|Board|We decided to preview the text.|
|Ask one person|Direct message|What if the text is empty?|
|Track an outcome|Use `delegate_task` with a direct report|Return a verdict and evidence for v1.|

## Try a revision cycle

The assignee may not see the original conversation. Give Kaito the revision, criteria, limits and return address together.

> Spec v1 says “Pressing Resend sends immediately.” Acceptance requires “Users can review the text and cancel before sending.” Give Sora both sentences and delegate a spec review only. Do not send anything. Have Sora return the revision, verdict and reason to Kaito, then report to me.

Expect **v1 fails because there is no chance to review or cancel**. The review task can be complete while the design remains unapproved. Wait for that result before sending the next request.

> In v2, Resend shows the text. Confirm sends and Cancel stops. Delegate another review to Sora using the same criteria. Separate why the verdict changed from what still needs testing on a device.

V2 satisfies the written criteria. Repeated clicks still need a real test for duplicate sends. When a revision changes, verify the affected behavior before carrying approval forward.

## If the reply is missing

Open the task board for the same workspace. These CLI examples assume a regular installation. For the demo, use a second terminal and set `ANIMAWORKS_DATA_DIR` to the same location as the launch option `--data-dir`.

```sh
uv run --no-sync animaworks task board --anima kaito
uv run --no-sync animaworks task board --anima sora
```

Replace the placeholder in `uv run --no-sync animaworks task show TASK_ID` with the listed ID. The delegator’s `TASK_ID` can be an alias for the assignee’s task.

- **Waiting** — Identify the missing reply or external result and supply the missing information on the original request.
- **Done** — Check the result and revision. A missing report alone is no reason to repeat the operation.
- **Missing** — Check the [activity log](../memory/activity-log.md) for receipt and delegation separately. Verify the owner and workspace.

[Task mechanics](../architecture/tasks.md) · [Design recurring work](routine-work.md) · [All guides](../README.md)
