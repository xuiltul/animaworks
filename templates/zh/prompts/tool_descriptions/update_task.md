声明任务结果。验证后为 status='done'，等待时保持 'pending' 并在 waiting_for 中写明需要哪些条件才能推进，中止时为 'cancelled'。in_progress 由主机管理，不自行设置。若要刻意恢复中断的未完成任务，向 submit_tasks 传入已有 task_id 和 resume=true。保留已保存的输入与历史。
