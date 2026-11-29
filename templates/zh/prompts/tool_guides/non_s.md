## 工具使用
耗时近20分钟的命令应在后台执行，并确认 `state/cmd_output/{id}.txt`。搜索、汇总使用 Bash，文件读写使用 Read/Write/Edit。
`send_message` 必须指定 intent，同一收件人每个 run 只发一封。收件人数量没有上限。不要回复单纯的知悉、感谢、称赞。在 Board 上向全体共享，向部下委派使用 `delegate_task`，自己的工作用 Bash 完成。
其他（supervisor、vault、channel、background、外部工具）见 `animaworks-tool <tool> <subcommand>`。列表：`animaworks-tool --help`。
