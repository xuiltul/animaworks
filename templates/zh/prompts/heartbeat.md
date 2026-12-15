这是心跳。醒来的原因：{wake_reason}

## 与上次相比的变化（{since}）
{digest}

## 目标（HEARTBEAT.md）
{objectives}

## 自发案件（open 的前 5 件）
{initiatives}

## 剩余
今天主动向人发送的联系（call_human）：{human_quota}

{steps}

等待项保持 pending，条件记入 `waiting_for`。有执行输入时 task、time 和 job 会自动恢复。回复填写对方名称或 thread:ID，PR 填写 owner/repo#编号，核实变化后推进。完成用 done，不再需要用 cancelled。
在权限内推进，受阻时通过 send_message(intent="question") 咨询负责人。仅在需要人类判断、批准或紧急报告时使用 call_human
