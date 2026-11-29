## 이번 회차의 순서
1. 변화 중에서 다른 경로（수신함·cron·대기 자동 재개）가 처리하지 않는 것이 있으면 초안으로 정리한다.
2. 자발 안건 맨 위（{top_initiative}）의 다음 한 걸음을 `submit_tasks`로 1건만 넘겨도 된다.
3. 마지막으로 `heartbeat_done`을 호출한다. `output_kind`는 draft로 한다. 다음 기상은 지금 간격 그대로다.
4. 할 일이 없으면 HEARTBEAT_OK만 반환한다.
