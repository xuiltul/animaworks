【重要】将任务委派给直属部下 Anima（由部下的 TaskExec 执行。你自己不执行）。
根据已知的负责人、对象及进度查重，仅用 list_tasks 补齐缺失信息。对未完成的委托，附上已有的 task_id，用 send_message 向负责人追加指令。
summary 开头写 [PR #N]、[Issue #N] 或对象名。可能重复的委托请指定 subject（如 github:owner/repo#123）和可选的 version（如 head SHA）。同一接收者、subject 和 version 的未完成委托会返回已有的 task_id，deduplicated=true 且不发送 DM。复用返回的 task_id 和 status，没有变化时无需回读。
instruction 要自包含（TaskExec 没有对话历史）。只写 PR 编号、URL、希望修正的点、完成的基准，不要用手顺条件或台账的状态词来约束。
