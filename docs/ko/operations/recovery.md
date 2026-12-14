<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/operations/recovery.md -->
<!-- i18n: source-sha256=db660014e88667a176baa5ed82906ab848781aedf4d58ec5de4b5215383a1e28 generated=2026-12-14 engine=codex model=gpt-6 translator=2 -->

> 확인한 커밋: d6bad2fc4

# 인수인계와 복구

## 업무가 멈춘 것처럼 보일 때

같은 데이터 디렉터리와 게이트웨이에서 먼저 조회만 한다.

```sh
animaworks status
animaworks anima list --local
animaworks task board --all
animaworks cost --today
```

목록에 있어도 실행 중이라는 보장은 없다. 서버 응답, 담당자 활성 상태, 최근 활동 순으로 확인한다. `animaworks task show TASK_ID`에 실제 ID를 넣는다. 기한 도래와 외부 작업 성공 여부는 별도로 확인한다.

같은 기간의 대화, 정기 실행, 재시도를 구분한다. 표시액은 설정과 사용 기록에 따라 달라진다. 청구액은 제공자 명세로 확인한다.

## 상태 보존

1. 접수를 멈추고 진행 중인 일과 이미 실행한 외부 작업을 기록한다. 중단 영향을 검토한 뒤 서버와 기록 프로세스가 중지됐는지 확인한다.
2. 데이터 루트 전체를 승인된 저장소에 일관된 상태로 보관한다. `shared/taskboard.sqlite3`만 복사하면 설정, 대화와 결과가 빠진다. 별도 관리하는 공유 영역도 기록한다.
3. 백업에는 인증 정보와 개인정보가 포함될 수 있다. 접근과 보존 기간을 제한하고 공개 저장소나 사이트에 올리지 않는다.

## 재개 조건

별도 환경에서 외부 발송과 자동 실행을 차단한 채 복원한다. 미완료 ID, 마지막 발송과 외부 결과를 대조해 담당자가 재시도를 결정한다. 두 환경의 동시 실행을 피한다. 한 건의 실행과 보고를 확인한 뒤 접수를 재개한다. [이전 안내](slim-runtime-migration.md)도 참고한다.
