<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/memory/priming.md -->
<!-- i18n: source-sha256=2aebeab10eb81afc904d6169b6ec912b504bdd838515364769059cbc6a793d1b generated=2026-12-14 engine=offline model=offline translator=2 -->

# 실행 시 기억

사람과 채팅할 때는 발신자 프로필을 읽습니다. 채팅, Inbox, Heartbeat, Cron에는 미완료 작업을 전달합니다. 최근 발신 기록으로 중복 연락을 방지합니다. 사람에게 아직 보내지 않은 알림은 별도로 처리합니다.

지식, 에피소드, 활동 기록, 기존 사실이 필요하면 `search_memory`로 검색하세요. 스킬은 `scope="skills"`, 절차는 `scope="procedures"`를 지정하고 `read_memory_file`로 원문을 확인하세요. 결과는 참고 자료로 취급하고 권한과 승인 조건을 지키세요.

대화 종료 시 에피소드 요약을 다음 대화의 인계에도 사용합니다. 진행 중에 기록이 설정된 컨텍스트 예산을 초과한 경우에만 별도로 압축합니다. 기존 `facts/`는 검색할 수 있습니다. 사실 자동 추출과 대조 기능은 제거했습니다.
