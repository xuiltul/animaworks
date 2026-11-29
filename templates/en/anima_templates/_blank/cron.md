# Cron: {name}

<!-- Format (schedule cron expression, type, options): common_skills/cron-management/SKILL.md -->

## Daily Morning Work Plan
schedule: 0 9 * * *
type: llm
Check yesterday's progress from long-term memory and plan today's tasks.
Prioritize based on the mission and goals.
Write the results to state/current_state.md.

## Weekly Review
schedule: 0 17 * * 5
type: llm
Read through this week's episodes/, extract patterns, and integrate them into knowledge/.
(Memory consolidation = the brain's memory fixation during sleep, as described in neuroscience)

<!--
## Backup Execution
schedule: 0 2 * * *
type: command
command: /usr/local/bin/backup.sh

## Slack Notification
schedule: 0 9 * * 1-5
type: command
tool: slack_send
args:
  channel: "#general"
  message: "Good morning!"
-->
