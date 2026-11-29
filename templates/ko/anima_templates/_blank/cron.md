# Cron: {name}

<!-- 書式（schedule の cron 式・type・オプション）は common_skills/cron-management/SKILL.md -->

## 매일 아침 업무 계획
schedule: 0 9 * * *
type: llm
장기 기억에서 어제의 진행 상황을 확인하고, 오늘의 작업을 계획한다.
이념과 목표에 비추어 우선순위를 판단한다.
결과는 state/current_state.md에 기록한다.

## 주간 회고
schedule: 0 17 * * 5
type: llm
이번 주의 episodes/를 다시 읽고, 패턴을 추출하여 knowledge/에 통합한다.
(기억의 통합 = 뇌과학에서 말하는 수면 중 기억 고정화)

<!--
## 백업 실행
schedule: 0 2 * * *
type: command
command: /usr/local/bin/backup.sh

## Slack 알림
schedule: 0 9 * * 1-5
type: command
tool: slack_send
args:
  channel: "#general"
  message: "좋은 아침입니다!"
-->
