<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/README.md -->
<!-- i18n: source-sha256=211828d037e8010fe58401ed064df90a4e0c6c78ba25533306f73836fd9d34c5 generated=2026-12-14 engine=codex model=gpt-6 translator=2 -->

> Confirmed commit: d6bad2fc4

# AnimaWorks guides

Start with the [three-person demo](../../demo/README.ja.md) ([English instructions](../../demo/README.md)). To follow work already in progress, open [task management](architecture/tasks.md) and the [activity log](memory/activity-log.md).

## Build a team and give it work

|Guide|What you will practice|
|---|---|
|1. [Build your first team](guides/first-team.md)|Check roles and reporting lines. Ask a lead to combine two replies.|
|2. [Hand off work and verify results](guides/handoffs.md)|Follow a failed review through revision and retesting.|
|3. [Design recurring work](guides/routine-work.md)|Watch for changes and schedule a weekly review.|

## Find a topic

- **Run a team** · [Configuration](operations/configuration.md) · [Companies](operations/company.md) · [Permissions](security.md) · [Operations](operations/index.md)
- **Connect services** · [Integrations](integrations/index.md) · [Receive Zoom transcripts](integrations/zoom.md) · [Join meetings](../../deploy/meeting/README.md)
- **Explore the system** · [Architecture](architecture/index.md) · [Memory search](memory/retrieval.md) · [Reference](reference/README.md)

## Document Structure

| Document | Content |
|---|---|
| [Design Philosophy](vision.md) | The design philosophy and values that AnimaWorks aims for. |
| [Feature Overview](overview.md) | The overall picture of features and entry points to detailed chapters. |
| [Correspondence with Neuroscience](brain-mapping.md) | The correspondence between memory, attention, and autonomous mechanisms and neuroscience, and the design rationale. |
| [Overall Architecture](architecture/index.md) | The system configuration and a guide to each architecture chapter. |
| [Anima Files](architecture/anima-files.md) | Definition files, configuration, and status files for each Anima. |
| [Process Structure](architecture/process.md) | server, root, task runner, IPC, restart. |
| [Execution Modes](architecture/execution.md) | Execution engine, model resolution, fallback, context management. |
| [Lifecycle](architecture/lifecycle.md) | Startup paths and locks for chat, inbox, heartbeat, cron, and task. |
| [Prompt Construction](architecture/prompt.md) | The composition of the system prompt and runtime context. |
| [Task Management](architecture/tasks.md) | Task Board, delegation, background task. |
| [Messaging](architecture/messaging.md) | DM, Board, notifications to humans, Inbox wake and message processing, external integrations. |
| [Memory System](memory/index.md) | Memory design, directories, frontmatter. |
| [Automatic Recall](memory/priming.md) | The method for bringing memory into context at runtime. |
| [Intentional Recall and Search](memory/retrieval.md) | `search_memory`, search processing, RAG, repair. |
| [Integration and Forgetting](memory/consolidation.md) | Daily and weekly processing, memory review, procedural memory. |
| [Activity Log](memory/activity-log.md) | JSONL activity records and recovery records during streaming. |
| [Security](security.md) | Permission boundaries, protection, security operations. |
| [Enclave](enclave.md) | Construction of the isolated runtime, data reference, inspection and audit. |
| [Configuration](operations/configuration.md) | Global configuration and per-Anima configuration methods. |
| [Company Management](operations/company.md) | Management of organization and company information. |
| [GPU Operations](operations/gpu.md) | Operations of components that use the GPU. |
| [Development Team](operations/dev-team.md) | Development environment and team operations. |
| [Slim Runtime Migration](operations/slim-runtime-migration.md) | Migration procedure for Slim Runtime. |
| [Slack Integration](integrations/slack.md) | Configuration and operations for Slack connection. |
| [Zoom Integration](integrations/zoom.md) | Configuration and operations for Zoom RTMS connection. |
| [AnimaWorks Hub Integration](integrations/hub.md) | Configuration, roster, and avatars for having external AI participate in the Hub Board. |
| [CLI Reference](reference/cli.md) | Auto-generated reference for `animaworks` commands. |
| [Tool CLI Reference](reference/tool-cli.md) | Auto-generated reference for `animaworks-tool`. |
| [API Reference](reference/api.md) | Auto-generated reference for the HTTP API. |
| [Configuration Reference](reference/config.md) | Auto-generated reference for configuration items and default values. |
| [Module Reference](reference/modules.md) | Module guide generated from the `core/` structure. |

## Design and field notes

- [Eight roles and three decisions](case-studies/team.md)
- [Design choices](concepts/decisions.md)
- [Meetings and transcripts](integrations/meetings.md)
- [Investigate stalled work](operations/recovery.md)

## For Writers

`docs/ja/` is the authoritative Japanese source for public documentation. The English and Korean versions are generated by the R22 translation pipeline; do not edit `docs/en/` or `docs/ko/` directly. `docs/ja/reference/` is also generated from code by R21, so do not edit it directly.

- Use the "である" style. Place `> 確認したコミット: <短縮 sha>` at the top of each file to indicate the code revision against which the content was verified.
- For code references, write the path and symbol name as in `core/memory/priming/engine.py`'s `prime_memories`. Do not include line numbers.
- Enclose identifiers, configuration keys, paths, and commands in backticks so they can be protected during translation.
- Do not create a list of configuration keys in the body; link to the [Configuration Reference](reference/config.md) instead. In the body, only mention keys needed to explain behavior.
- Do not describe deprecated features or past implementation history. Change history is the role of the CHANGELOG.
- Headings serve as translation diff units. Keep each section to roughly 2,000 characters or less.
- As a rule, record each fact in one place, and link to detailed chapters from overviews and correspondence tables.
