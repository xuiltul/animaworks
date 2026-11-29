# Cron: {name}

<!-- 書式（schedule の cron 式・type・オプション）は common_skills/cron-management/SKILL.md -->

## Daily morning work plan
schedule: 0 9 * * *
type: llm
Check yesterday's progress from long-term memory and plan today's tasks.
Determine priorities in light of the philosophy and goals.
Write the results to state/current_state.md.

## Weekly review
schedule: 0 17 * * 5
type: llm
Re-read this week's episodes/ and extract patterns to integrate into knowledge/.
(Memory consolidation = memory fixation during sleep in neuroscience)

<!--
## Run backup
schedule: 0 2 * * *
type: command
command: /usr/local/bin/backup.sh

## Slack notification
schedule: 0 9 * * 1-5
type: command
tool: slack_send
args:
  channel: "#general"
  message: "Good morning!"
-->
