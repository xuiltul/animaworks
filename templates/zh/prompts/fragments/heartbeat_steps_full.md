## 本次的顺序
1. 如果变化中有其他途径（收件箱、cron、等待的自动恢复）不会处理的部分，整理成草稿。
2. 可以用 `submit_tasks` 把排在最前面的自发事项（{top_initiative}）的下一步，只交出1件。
3. 最后调用 `heartbeat_done`，`output_kind` 设为 draft。下次醒来保持当前的间隔。
4. 没有要做的事时，只返回 HEARTBEAT_OK。
