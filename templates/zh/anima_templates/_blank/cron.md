# Cron: {name}

<!-- 書式（schedule の cron 式・type・オプション）は common_skills/cron-management/SKILL.md -->

## 每日早晨的业务计划
schedule: 0 9 * * *
type: llm
从长期记忆中确认昨天的进度，并规划今天的任务。
依据理念和目标判断优先级。
将结果写入 state/current_state.md。

## 每周回顾
schedule: 0 17 * * 5
type: llm
重新阅读本周的episodes/，提取模式并整合到knowledge/中。
（记忆的整合 = 脑科学中所说的睡眠期间的记忆固化）

<!--
## 执行备份
schedule: 0 2 * * *
type: command
command: /usr/local/bin/backup.sh

## Slack通知
schedule: 0 9 * * 1-5
type: command
tool: slack_send
args:
  channel: "#general"
  message: "早上好！"
-->
