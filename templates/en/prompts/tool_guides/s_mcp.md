`send_message` requires intent, and one message per run per destination. There is no upper limit on the number of destinations.
Delegation to subordinates is done via `delegate_task`, while your own work is done directly with Bash.
Everything else (supervisor, vault, channel, background, external tool) is `animaworks-tool <tool> <subcommand>`. List: `animaworks-tool --help`.
