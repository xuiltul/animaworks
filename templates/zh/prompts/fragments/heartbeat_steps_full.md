## 本轮的顺序
1. 如果变化中有其他路径（收件箱、cron、等待中的自动恢复）没有拾取到的，就整理成草稿。
2. 可以只在 `submit_tasks` 中传递 1 件自发案件最上面（{top_initiative}）的下一步。
3. 最后调用 `heartbeat_done`。将 `output_kind` 设为 draft。下次唤醒保持当前间隔不变。
4. 如果没有要做的事，就只返回 HEARTBEAT_OK。
