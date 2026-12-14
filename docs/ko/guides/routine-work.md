<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/guides/routine-work.md -->
<!-- i18n: source-sha256=f9e1ca7ad90f036148f95ff50491eebb3e7081e3fb4d3ecdc0b056bdd4cf3927 generated=2026-12-14 engine=codex model=gpt-6 translator=2 -->

> 확인한 커밋: d6bad2fc4

# 정기 업무 설계

답변 대기 중인 업무의 변화를 확인할 때는 Heartbeat가 적합하다. 매주 금요일 17시에 한 주를 돌아볼 때는 Cron을 사용한다. 일회성 재검증은 [담당자에게 위임한다](handoffs.md).

## 1. 판단 연습하기

한 팀에서는 야간 작업이 밀려 시작 시각을 앞당기는 방안을 검토했다. 모니터링 담당자가 이틀간의 기록을 전달했다. 개발 책임자는 두 번 모두 기한 안에 끝난 것을 확인하고 시작 시각을 유지했다.

설정을 바꾸기 전에 Kaito에게 다음 가상 데이터를 준다.

> 매일 아침 6시가 마감입니다. 월요일은 5시 40분, 화요일은 6시 10분에 끝났고 수요일은 기록이 없습니다. 각 날짜를 기한 내, 초과, 미확인으로 구분하고 확인할 점을 알려 주세요. 설정은 변경하지 마세요.

화요일은 10분 초과, 수요일은 미확인이다. 기록이 없는 날을 정상으로 판단한다면 자료가 없을 때 확인할 사항부터 정한다.

## 2. Heartbeat에 목표 하나 지정하기

경로는 데이터 디렉터리(기본값 `~/.animaworks`)를 기준으로 한다. `animas/kaito/HEARTBEAT.md`에서 기존 활동 시간과 목표를 유지하고 다음 항목을 목표에 추가한다. Kaito가 직접 위임한 일만 확인한다.

> **재전송 명세 검토 대기**
>
> - 목적은 담당자의 판정을 다음 결정으로 연결하는 것이다.
> - 위임한 작업과 이전 보고에서 대상 버전과 판정을 비교한다.
> - 새 판정이 있으면 버전과 근거, 사람에게 물을 내용을 한 번만 정리한다.
> - 변화가 없으면 알리지 않는다. 기록을 읽지 못하면 미확인으로 두고 재위임과 외부 전송은 하지 않는다.

활동 시간은 실행 가능한 시간대다. 실행 간격은 [설정](../operations/configuration.md)에서 확인한다. 정기 실행도 모델 사용량에 포함된다.

## 3. 주간 회고 예약하기

금요일 17시에 기록을 검토하는 예시다. `animas/kaito/cron.md`에 같은 목적의 일정이 없는 경우에만 독립된 절로 추가한다. 서버에 설정된 시간대를 따른다.

```markdown
## Weekly review of resend decisions
schedule: 0 17 * * 5
type: llm
Review this week's delegated resend tasks. Draft a summary of decisions,
open questions and missing evidence. Do not send or reassign anything.
```

제목과 설명은 팀의 언어로 작성해도 된다. 이번 주 결정 사항과 미결 사항, 부족한 근거를 초안으로 정리하고 전송이나 재위임은 하지 않도록 한 예시다.

## 4. 첫 실행 확인 및 중지

[활동 기록](../memory/activity-log.md)에서 예정 시각의 실행과 결과를 확인한다. 기록이 없으면 서버와 담당자 상태, 시간대, 제목, 다섯 필드의 식, 등록 실패 알림을 확인한다. 초안도 읽고 결과를 판단한다.

시험을 마칠 때는 추가한 목표와 Cron 절만 지운다. 변경이 반영된 뒤 다음 예정 시각을 확인한다. 이미 등록한 일은 [작업 보드](../architecture/tasks.md)에서 따로 확인한다.

[실행 방식](../architecture/lifecycle.md) · [가이드 목록](../README.md)
