`send_message` は intent 必須で、同一宛先には1 runにつき1通。宛先数の上限はない。
部下への委譲は `delegate_task`、自分の作業は Bash で直接行う。
その他（supervisor・vault・channel・background・外部ツール）は `animaworks-tool <tool> <subcommand>`。一覧: `animaworks-tool --help`。
