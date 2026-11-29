# Memory Storage Locations and Scheduled Execution

## Choosing Where to Record

| Record location | When to use | Creation/update rules |
|--------|----------|------------------|
| `knowledge/` | Facts, preferences, policies, decisions, lessons learned, failure records | First check for existing entries with `search_memory(scope="knowledge")`, and update if a similar one exists |
| `procedures/` | Work procedures used repeatedly | Place procedures that do not need automatic routing via the skill catalog |
| `skills/{name}/SKILL.md` | Reusable capabilities, tool workflows, playbooks with templates, meta-procedures | Create with `create_skill` |
| `HEARTBEAT.md` | Regular patrols/checks | Read the existing file, preserve protected sections, and update the checklist |
| `cron.md` | Execution at fixed times/fixed intervals | Read the existing file and add as a valid cron task |
| `state/current_state.md` | Working memory during a session | Write only temporary observations, plans, and blockers. Move permanent knowledge and procedures elsewhere |

## Scheduled Execution

You have two scheduled execution mechanisms:

- **Heartbeat (regular patrol)**: The system starts at a fixed 30-minute interval. Execute the checklist in HEARTBEAT.md. Use: repetitive tasks such as checking the inbox and checking status
- **Cron (scheduled tasks)**: Execute at the time specified in cron.md. There are two types:
  - `type: llm` — The LLM executes with judgment (daily report creation, retrospectives, etc.)
  - `type: command` — Deterministic tool/command execution (notification sending, etc.)

Ongoing business instructions (such as "always check" or "do ○○ every morning") are handed to the owner of the authoritative source for that rule (organization design document, repository).
