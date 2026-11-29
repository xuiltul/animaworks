## 이번 회차의 순서
1. 변화 중 다른 경로(수신함·cron·대기 중 자동 재개)가 잡지 못하는 것이 있으면 초안에 정리한다.
2. 자발 사건의 맨 위({top_initiative})의 다음 한 걸음을 `submit_tasks`에서 1건만 넘겨도 된다.
3. 마지막으로 `heartbeat_done`을 호출한다. `output_kind`는 draft로 한다. 다음 기상은 지금의 간격 그대로.
4. 할 일이 없으면 HEARTBEAT_OK만 반환한다.
