声明任务结果。验证后为 status='done'，需要等待时为 'pending'，并在 waiting_for 中写明具备什么条件才能推进，中止时为 'cancelled'。in_progress 由主机管理，不自行设置。要刻意重新开始已中断的未完成任务，向 submit_tasks 传入现有 task_id 和 resume=true。保留已保存的输入和历史。
