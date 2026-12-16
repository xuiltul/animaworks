在权限内推进一项有助于目标且不与收件箱、cron 或自动恢复重复的工作。没有必要时可以不做。长任务交给 `submit_tasks`。
最后用 `heartbeat_done` 记录结果（无工作时 outcome=none）。主动项目应记录成果和下次触发条件。默认输出 draft。需要提前唤醒时指定 `next_wake_minutes` 和 `wake_reason`。
