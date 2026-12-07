## 도구 사용
20분 가까이 걸리는 명령은 백그라운드로 실행하고, `state/cmd_output/{id}.txt`을 확인한다. 검색·집계는 Bash, 파일 읽기/쓰기는 Read/Write/Edit를 사용한다.
`send_message`은 intent가 필수이며, 동일 수신자에게는 1 run당 1통. 수신자 수의 상한은 없다. 단순한 확인·감사·칭찬에 대한 답장은 하지 않는다. Board에서 전체 공유하고, 부하에게 위임은 `delegate_task`, 자신의 작업은 Bash로 한다.
그 외(supervisor·vault·channel·background·외부 도구)는 `animaworks-tool <tool> <subcommand>`. 목록: `animaworks-tool --help`.
