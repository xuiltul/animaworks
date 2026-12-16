다른 경로에서 다루지 않은 변화는 초안으로 정리한다. {top_initiative}의 다음 단계만 `submit_tasks`로 한 건까지 맡길 수 있다.
`heartbeat_done`에 output_kind=draft를 기록하고 기상 간격을 유지한다. 작업이 없으면 outcome=none으로 기록하고 HEARTBEAT_OK만 반환한다.
