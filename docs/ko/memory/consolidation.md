<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/memory/consolidation.md -->
<!-- i18n: source-sha256=6def11ed57b2a5b903d2ee0fe7413dc8e009ba771fd1a1de95ee66f81f6773dd generated=2026-12-15 engine=codex model=gpt-6 translator=2 -->

# 기억 통합과 검토

결정, 실패 원인, 재사용할 절차를 작업 중 기록한다. 경위는 `episodes/`, 확인한 지식은 `knowledge/`, 절차는 `procedures/`에 저장한다.

## 정기 검토

일간·주간 일괄 통합과 시작 시 누락분 재실행은 폐지했다. 기존 `daily_enabled`, `weekly_enabled`는 적용되지 않는다. 정기 검토가 필요하면 해당 Anima의 `cron.md`에 범위와 주기를 정한다. 기존 개별 cron 작업은 계속 실행된다.

## 실행 시 문맥

Heartbeat는 작업 목록, 새 결과, 미처리 수신 정보를 받는다. Inbox와 Heartbeat는 최근 발신 기록을, 채팅과 Heartbeat는 사용자 알림을 받는다. 다른 실행에서는 `list_tasks`를 사용한다. 유휴 시간만으로 세션을 버리지 않는다. 수동 압축과 문맥 한도 도달 시 인수인계는 유지한다.

## 절차의 이용 추적

잘못되거나 오래된 절차는 `report_procedure_outcome`으로 메모와 함께 보고한다. 결과는 frontmatter의 `success_count`, `failure_count`, `confidence`를 갱신한다. 절차를 사용한 Anima가 `write_memory_file`로 수정한다.
