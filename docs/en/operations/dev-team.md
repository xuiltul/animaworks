<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/operations/dev-team.md -->
<!-- i18n: source-sha256=cf80f73c60a34073090bad29dcee0d4a01d7476dbb31239187156e9dd97da798 generated=2026-12-14 engine=codex model=gpt-6 translator=2 -->

> Verified commit: d6bad2fc4

# Development Team Structure

AnimaWorks includes role templates for development teams. Templates serve as a starting point for launching a team, and specific development procedures and knowledge should be tailored to each team's operations.

## Role Examples

| Template | Primary Role |
|---|---|
| `dev-lead` | Break down work, delegate to implementation and investigation assignees, and perform quality checks and escalation. |
| `dev-engineer` | Implement in an isolated work environment, and report tests and changes made. |
| `dev-researcher` | Investigate in read-only mode, and report evidence and unconfirmed items separately. |

The number of roles and the hierarchy are not fixed. In small teams, one person should not hold multiple responsibilities; create only the necessary roles.

## Create members

Try a single member from a template.

```sh
animaworks anima create --name lead --template dev-lead
animaworks anima info lead
```

Using `--template` with `--supervisor` in the CLI does not save a reporting line. To create a team, follow [your first team](../guides/first-team.md) using `--from-md`. Check each member’s `Supervisor` separately from the template role.

## Connecting to the Development Pipeline

Enabling the GitHub webhook allows notifications to be sent to a designated dispatcher Anima for target events. Notification handling and the implementation/review process are separate responsibilities, and received events do not automatically guarantee safe changes or merges. Repository permissions, CI, review approvals, and branch protection should also be configured on the GitHub side.

For work handled by the team, as a rule, separate the work tree, clarify the scope of changes, and run tests. Investigation reports should include the referenced paths and symbols, and implementation results should include validation details and any remaining constraints.
