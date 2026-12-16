수신함·cron·자동 재개와 중복되지 않고 권한 내에서 목표에 도움이 되는 일 한 가지를 진행한다. 필요 없으면 건너뛴다. 긴 작업은 `submit_tasks`에 맡긴다.
마지막에 `heartbeat_done`으로 결과를 기록한다(작업이 없으면 outcome=none). 자발 과제에는 산출물과 다음 계기를 남긴다. 기본 출력은 draft다. 더 일찍 일어나야 하면 `next_wake_minutes`와 `wake_reason`을 지정한다.
