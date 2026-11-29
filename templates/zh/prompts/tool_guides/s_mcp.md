`send_message` 必须包含 intent，且每次运行对同一收件人只能发送一条消息。收件人数没有上限。
委派给部下时使用 `delegate_task`，自己的工作则直接用 Bash 完成。
其他（supervisor・vault・channel・background・外部工具）使用 `animaworks-tool <tool> <subcommand>`。列表：`animaworks-tool --help`。
