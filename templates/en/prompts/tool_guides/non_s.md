## Tool Usage
Commands that take nearly 20 minutes should be run in the background, and check `state/cmd_output/{id}.txt`. Use Bash for search and aggregation, and use Read/Write/Edit for reading and writing files.
`send_message` requires an intent, and send one message per run to the same recipient. There is no upper limit on the number of recipients. Do not reply to mere acknowledgments, thanks, or praise. Share everything on the Board, delegate to subordinates with `delegate_task`, and do your own work with Bash.
For everything else (supervisor, vault, channel, background, external tool), use `animaworks-tool <tool> <subcommand>`. List: `animaworks-tool --help`.
