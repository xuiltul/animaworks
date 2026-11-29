# Common Knowledge — Table of Contents & Quick Guide

Table of contents for the reference documentation shared by all Anima in AnimaWorks.
When you are stuck or unsure of a procedure, use this file to locate the relevant document, and refer to `read_memory_file(path="common_knowledge/...")` for details.

> 💡 Detailed technical references (configuration file specifications, model configuration, authentication configuration, etc.) have been moved to `reference/`.
> Table of contents: `reference/00_index.md`

---

## ⭐ Start Here

If you are new to AnimaWorks or want to organize the big picture, read the following single file first.
The key points of Heartbeat / Cron / team design / memory / cost optimization are consolidated into one page.

| File | Content |
|---------|------|
| **`anatomy/essentials.md`** | **AnimaWorks Essential Guide** — Overview of the big picture, 5 execution paths, Heartbeat vs Cron, team design, how to flow tasks, memory system, and cost optimization in one page |

After reading, follow the table of contents below for details on each topic.

---

## Quick Guide for When You Are Stuck

### Communication

| Problem | Reference |
|---------|--------|
| Don't know how to send a message | `reference/communication/messaging-guide.md` |
| Don't know how to use the Board (shared channel) | `communication/board-guide.md` |
| Don't know how to connect an external AI to the Hub | `communication/hub-guide.md` |
| Don't know how to give instructions or report | `reference/communication/instruction-patterns.md` / `reference/communication/reporting-guide.md` |
| Want to check the items to write when requesting work | `communication/message-quality-protocol.md` |
| Want to check the behavior of Inbox startup and message sending | `communication/sending-limits.md` |
| Don't know how to notify humans | `communication/call-human-guide.md` |
| Don't know how to configure the Slack bot token | `reference/communication/slack-bot-token-guide.md` *Technical reference |

### Organization & Hierarchy

| Issue | Reference |
|---------|--------|
| I don't know the organizational structure or who to contact | `reference/organization/structure.md` ※ Technical reference |
| I want to check roles and areas of responsibility | `reference/organization/roles.md` |
| I don't know the communication rules between hierarchy levels | `organization/hierarchy-rules.md` |

### Tasks and Operations

| Problem | Reference |
|---------|--------|
| Don't know how to manage tasks | `reference/operations/task-management.md` |
| Want to use the task board (human-facing dashboard) | `operations/task-board-guide.md` |
| Don't know how to configure heartbeats or cron | `reference/operations/heartbeat-cron-guide.md` |
| Don't know how to run long-running tools | `operations/background-tasks.md` |
| Don't know how to register or use a workspace | `operations/workspace-guide.md` |
| Where to place worktrees, temporary files, and caches | `operations/scratch-and-worktrees.md` |
| Want to check how to create new skills and their metadata | `common_skills/skill-creator/SKILL.md` |
| Want to change project configuration | `reference/operations/project-setup.md` * Technical reference |

### Tools, Models & Technology

| Issue | Reference |
|---------|--------|
| I don't know how to use or call tools | `reference/operations/tool-usage-overview.md` |
| I don't know how to choose or change models | `reference/operations/model-guide.md` ※ Technical reference |
| I want to change the Mode S authentication method | `reference/operations/mode-s-auth-guide.md` ※ Technical reference |
| I don't know how to configure or use voice chat | `reference/operations/voice-chat-guide.md` ※ Technical reference |

### Understanding Yourself

| Issue | Reference |
|---------|--------|
| I want to know what an Anima is | `anatomy/what-is-anima.md` |
| I want to know the role of my configuration file | `reference/anatomy/anima-anatomy.md` ※ Technical reference |
| I want to know the mechanism and types of memory | `reference/anatomy/memory-system.md` |

### Troubleshooting

| Issue | Reference |
|---------|--------|
| Tools or commands don't work / errors occur | `reference/troubleshooting/common-issues.md` |
| A task is blocked / I'm unsure how to decide | `reference/troubleshooting/escalation-flowchart.md` |
| Gmail tool authentication configuration isn't working | `reference/troubleshooting/gmail-credential-setup.md` ※ Technical reference |

### Security

| Issue | Reference |
|---------|--------|
| I'm concerned about the reliability of external data | `security/prompt-injection-awareness.md` |

### Use Cases

| Issue | Reference |
|---------|--------|
| I want to know what can be done with AnimaWorks | `reference/usecases/usecase-overview.md` |

**If not covered above** → Search using `search_memory(query="キーワード", scope="common_knowledge")`

---

## Keyword Index

| Keyword | Reference |
|-----------|--------|
| Basics, Introduction, Overview, Essential, Getting Started, Summary | `anatomy/essentials.md` |
| message, send_message, send, reply, thread, inbox | `reference/communication/messaging-guide.md` |
| Board, channel, `animaworks-tool board read`, `animaworks-tool board post` | `communication/board-guide.md` |
| DM history, `animaworks-tool board dm-history`, past conversations | `communication/board-guide.md` |
| instruction, delegation, task request, delegation | `reference/communication/instruction-patterns.md` |
| report, daily report, summary, completion report, escalation | `reference/communication/reporting-guide.md` |
| quality protocol, delegation, completion conditions, delegation check | `communication/message-quality-protocol.md` |
| Inbox wake, message aggregation, duplicate send prevention, conversation loop | `communication/sending-limits.md` |
| call_human, human notification, contact human, notification channel | `communication/call-human-guide.md` |
| Slack, bot token, SLACK_BOT_TOKEN, not_in_channel | `reference/communication/slack-bot-token-guide.md` |
| organization, supervisor, supervisor, subordinate, colleague | `reference/organization/structure.md` |
| role, responsibility, speciality, specialty | `reference/organization/roles.md` |
| hierarchy, communication path, org_dashboard, ping_subordinate | `organization/hierarchy-rules.md` |
| delegate_task, task delegation, task_tracker | `organization/hierarchy-rules.md`, `reference/operations/task-management.md` |
| task, current_state, pending, progress, priority | `reference/operations/task-management.md` |
| task queue, submit_tasks, update_task, TaskExec, animaworks-tool task list | `reference/operations/task-management.md` |
| task board, dashboard, for humans | `operations/task-board-guide.md` |
| configuration, config, status.json, SSoT, reload | `reference/operations/project-setup.md` |
| heartbeat, heartbeat, periodic check | `reference/operations/heartbeat-cron-guide.md` |
| cron, schedule, scheduled task | `reference/operations/heartbeat-cron-guide.md` |
| tool, animaworks-tool, MCP, skill | `reference/operations/tool-usage-overview.md` |
| execution mode, S-mode, C-mode, D-mode, G-mode, A-mode, B-mode | `reference/operations/tool-usage-overview.md` |
| background, submit, long-running tool | `operations/background-tasks.md` |
| workspace, workspace, working directory, working_directory | `operations/workspace-guide.md` |
| scratch, worktree, temporary file, cache, ANIMAWORKS_SCRATCH_DIR | `operations/scratch-and-worktrees.md` |
| model, models.json, credential, set-model, context window | `reference/operations/model-guide.md` |
| background_model, background model, cost optimization | `reference/operations/model-guide.md` |
| Mode S, authentication, direct API, Bedrock, Vertex AI, Max plan | `reference/operations/mode-s-auth-guide.md` |
| voice, voice, STT, TTS, VOICEVOX, ElevenLabs | `reference/operations/voice-chat-guide.md` |
| WebSocket, /ws/voice, barge-in, VAD, PTT | `reference/operations/voice-chat-guide.md` |
| Anima, self, composition, design, lifecycle | `anatomy/what-is-anima.md` |
| IDENTITY.md, SOUL.md, AGENTS.md, personality, profile, behavioral guidelines, immutable, mutable | `reference/anatomy/anima-anatomy.md` |
| permissions.json, bootstrap, HEARTBEAT.md, cron.md | `reference/anatomy/anima-anatomy.md` |
| memory, memory, episodes, knowledge, procedures | `reference/anatomy/memory-system.md` |
| Priming, RAG, Consolidation, Forgetting, forgetting | `reference/anatomy/memory-system.md` |
| consolidation, 2-phase, multipass, error trace | `reference/anatomy/memory-system.md` |
| search_memory, write_memory_file, memory search | `reference/anatomy/memory-system.md` |
| skills, skill search, common_skills, search_memory scope="skills" | `reference/anatomy/memory-system.md`, `reference/operations/tool-usage-overview.md` |
| activity_log, BM25, RRF, recent log search | `reference/anatomy/memory-system.md`, `reference/troubleshooting/common-issues.md` |
| prompt injection, trust, untrusted, boundary tag | `security/prompt-injection-awareness.md` |
| error, problem, not working, permission, block command | `reference/troubleshooting/common-issues.md` |
| flowchart, judgment, confusion, emergency, security | `reference/troubleshooting/escalation-flowchart.md` |
| Gmail, token.json, OAuth, pickle | `reference/troubleshooting/gmail-credential-setup.md` |
| tier, tiered, T1, T2, T3, T4 | `reference/troubleshooting/common-issues.md` |
| use case, example use, what can be done | `reference/usecases/usecase-overview.md` |

---

## How to Use

```
# キーワードで検索
search_memory(query="メッセージ 送信", scope="common_knowledge")

# パスを直接指定
read_memory_file(path="reference/communication/messaging-guide.md")

# 技術リファレンスを参照
read_memory_file(path="reference/anatomy/anima-anatomy.md")

# このファイル自体を参照
read_memory_file(path="common_knowledge/00_index.md")
```
