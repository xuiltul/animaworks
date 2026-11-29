读取自己记忆目录中的文件（使用相对路径）。在确认 HEARTBEAT.md 或 cron.md 的当前内容时、阅读步骤书（procedures/） 或技能（skills/） 的详细信息时、在 Priming 中确认“->”指针所指向文件的具体内容时使用。
大文件按行分页返回，每页约 45KB，末尾附有下一个 offset。传入该 offset 继续读取。limit 可设定一次读取的行数。只有一次读完全文的文件才能用 mode='overwrite' 重写。大文件按章节拆成较小的文件来写。
