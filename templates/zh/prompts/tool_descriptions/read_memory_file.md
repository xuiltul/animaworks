读取自己记忆目录中的文件，使用相对路径。当确认 HEARTBEAT.md 或 cron.md 的当前内容时、阅读步骤书（procedures/） 或技能（skills/） 的详细信息时、在 Priming 中确认“->”指针所指向文件的具体内容时使用。
大文件会按行以约 45KB 为单位分页返回，末尾附有下一个 offset。继续阅读时传入该 offset。可通过 limit 决定一次读取的行数。能用 mode='overwrite' 重写的，是一次性读完全部内容的文件。大文件应拆分为按章节的小文件来写。
