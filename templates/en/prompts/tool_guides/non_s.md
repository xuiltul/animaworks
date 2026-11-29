## Tool usage
Run commands that may take nearly 20 minutes in the background; check `state/cmd_output/{id}.txt`. Use Bash for search/aggregation and Read/Write/Edit for file I/O.
`send_message`: one message per recipient per run; no recipient-count cap; `intent` required. Do not reply to acknowledgements or thanks alone; use `animaworks-tool board post` for team-wide sharing. Delegate via `delegate_task`; own work via Bash.
Other tools (supervisor, vault, channels, background, external): `animaworks-tool <tool> <subcommand>`; list: `animaworks-tool --help`.
