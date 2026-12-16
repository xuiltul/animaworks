<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/memory/priming.md -->
<!-- i18n: source-sha256=b5f221216e80660ef0d439ef109cde94596d918ec00fdeb8ee9a2015b1fc65c1 generated=2026-12-16 engine=codex model=gpt-6 translator=2 -->

# 실행 시 기억

채팅은 사용자 프로필을, Inbox와 Heartbeat는 최근 발신 기록을 참조합니다. 사용자 알림은 채팅과 Heartbeat로 전달됩니다. 작업 목록은 Heartbeat에서 확인하고 그 외에는 필요할 때 list_tasks를 사용합니다.

필요할 때 [파일을 직접 탐색](retrieval.md)하여 지식과 과거 대화를 확인한다. 결과는 참고 자료로 취급하고 권한과 승인 조건을 지킨다.

대화 종료 시 에피소드 요약을 다음 대화의 인계에도 사용합니다. 진행 중에 기록이 설정된 컨텍스트 예산을 초과한 경우에만 별도로 압축합니다. 기존 `facts/`는 일반 파일로 남습니다. 사실 자동 추출과 대조 기능은 제거했습니다.
