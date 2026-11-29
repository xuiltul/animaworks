# Cron: {name}

<!-- 格式（schedule 的 cron 表达式、type、选项）见 common_skills/cron-management/SKILL.md -->

## 每日早晨的业务计划
schedule: 0 9 * * *
type: llm
从长期记忆中确认昨日的进度，并规划今日的任务。
依据理念与目标判断优先级。
将结果写入 state/current_state.md。

## 每周回顾
schedule: 0 17 * * 5
type: llm
重读本周的episodes/，提取模式并整合到knowledge/中。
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
