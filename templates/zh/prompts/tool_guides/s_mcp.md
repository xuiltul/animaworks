`send_message` 必须包含 intent，同一收件人每次运行只发一封。收件人数量没有上限。
向部下委派使用 `delegate_task`，自己的工作直接用 Bash 完成。
其他（supervisor、vault、channel、background、外部工具）使用 `animaworks-tool <tool> <subcommand>`。列表：`animaworks-tool --help`。
