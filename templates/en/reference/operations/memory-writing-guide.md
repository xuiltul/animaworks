# Memory Storage Locations and Scheduled Execution

## Choosing Where to Record Things

| Destination | When to use | Creation/update rules |
|--------|----------|------------------|
| `knowledge/` | Facts, preferences, policies, decisions, lessons, and failure records | First check for existing entries in `search_memory(scope="knowledge")`, and update any similar ones |
| `procedures/` | Reusable work procedures | Put procedures here when they don't need automatic routing through the skill catalog |
| `skills/{name}/SKILL.md` | Reusable capabilities, tool workflows, playbooks with templates, and meta-procedures | Create these with `create_skill` |
| `HEARTBEAT.md` | Regular patrols and checks | Read the existing file and update the checklist while preserving protected sections |
| `cron.md` | Execution at fixed times or intervals | Read the existing file and add it as a valid cron task |
| `state/current_state.md` | Working memory during a session | Write only temporary observations, plans, and blockers. Move permanent knowledge and procedures elsewhere |

## Scheduled Execution

You have two recurring execution mechanisms:

- **Heartbeat (regular patrol)**: The system starts at a fixed 30-minute interval. Run the checklist in HEARTBEAT.md. Use for: recurring tasks such as checking the inbox and status
- **Cron (scheduled task)**: Runs at the time specified in cron.md. There are two types:
  - `type: llm` — Executed by an LLM with judgment (creating daily reports, retrospectives, etc.)
  - `type: command` — Deterministic tool/command execution (sending notifications, etc.)

Hand standing work instructions (such as “Always check” or “Do ○○ every morning”) to the owner of that rule's canonical source (the organization design document or the repository).
