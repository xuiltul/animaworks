<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/guides/first-team.md -->
<!-- i18n: source-sha256=1083ff36585573c1fc74a1dbb2e405a8b6bccf9b5ec9d2c52d51d646e560b455 generated=2026-12-14 engine=codex model=gpt-6 translator=2 -->

> Verified commit: d6bad2fc4

# Build your first team

Explore how to resend saved text unchanged. One teammate considers the user experience and another looks for technical risks. The goal is for the lead to gather both views and bring you one decision. Nothing should be sent.

## 1. Choose a workspace

**To try the workflow**, launch the [demo](../../../demo/README.ja.md) ([English](../../../demo/README.md)) with `ja-anime` and skip to step 3. It includes all three members and sample history.

**For your own team**, run `uv sync --all-extras` from the repository root, then start the regular server with `uv run --no-sync animaworks start`. On first launch use the setup page to configure your model and authentication. Keep using the same data directory.

## 2. Register three members

Create members from the bundled character sheets. This does not copy demo images or history. Check the list first. If a name is taken, choose a different one with `--name` before creating the member and update `--supervisor` and the examples accordingly.

```sh
uv run --no-sync animaworks anima list --local
```

```sh
uv run --no-sync animaworks anima create --from-md demo/presets/ja-anime/characters/kaito.md --role manager
uv run --no-sync animaworks anima create --from-md demo/presets/ja-anime/characters/hina.md --role general --supervisor kaito
uv run --no-sync animaworks anima create --from-md demo/presets/ja-anime/characters/sora.md --role engineer --supervisor kaito
uv run --no-sync animaworks anima info hina
uv run --no-sync animaworks anima info sora
uv run --no-sync animaworks anima permissions sora
```

Check that both show `Supervisor` as `kaito`, `Enabled` as `True` and an available `Model`. Role defaults can differ. If you created the members offline, start the server. Wait for initial setup to finish.

## 3. Send the first request

Send this to Kaito in chat.

> We want to resend saved text unchanged. Delegate one question each. Ask Hina what users should see before sending and Sora how to test for duplicate sends. Identify each response and bring me one decision. Proposals only. Do not change code or send anything outside the team.

Check the timestamps and authors in the activity feed. For example, Hina might suggest showing the recipient and text, Sora might test repeated clicks, and Kaito might ask whether to require confirmation. If Kaito answers alone, ask about both assignments.

## 4. Set standing boundaries

Put recurring instructions in each member’s `AGENTS.md`. For example, “Propose a design and wait for human approval before sending.” Check effective access in `permissions.json` and the [global policy](../security.md). Leave unused integrations disabled.

[Next — Hand off work and verify results](handoffs.md) · [All guides](../README.md)
