`send_message`는 intent가 필수이며, 동일 수신자에게는 1 run당 1통. 수신자 수의 상한은 없다.
부하에게 위임하는 것은 `delegate_task`, 자신의 작업은 Bash로 직접 수행한다.
그 외(supervisor·vault·channel·background·외부 도구)는 `animaworks-tool <tool> <subcommand>`. 목록: `animaworks-tool --help`.
