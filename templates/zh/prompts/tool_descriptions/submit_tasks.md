为以后执行的剩余工作指定 task_id、title、description。Cron 新建的每项任务都需要 waiting_for。task 和 time（带时区的未来时间）自动恢复。message 和 external 在确认条件满足后用原 task_id 和 resume=true 恢复。不要恢复正在执行或已结束的任务。委派给下属时用 delegate_task。
