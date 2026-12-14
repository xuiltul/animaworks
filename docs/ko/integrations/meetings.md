<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/integrations/meetings.md -->
<!-- i18n: source-sha256=f7883c269c8cf675cf638bb7da913689a5ecb6a64c88fda3ca6414795bde6e49 generated=2026-12-14 engine=codex model=gpt-6 translator=2 -->

> 확인한 커밋: d6bad2fc4

# 회의 참가

[Zoom RTMS](zoom.md)는 대화 기록을 수신한다. Anima의 이름과 영상으로 참가해 호명에 응답하려면 Zoom 클라이언트 전용 실행 환경이 필요하다.

```mermaid
flowchart LR
    Controller[anima-meeting] --> Body[Meeting host]
    Body --> Zoom[Zoom client]
    Zoom <-->|Audio| Bridge[Browser bridge]
    Bridge <--> Server[AnimaWorks voice]
    Server --> Board[Board window]
    Board -->|Share| Zoom
```

## 첫 리허설

1. [환경별 절차](../../../deploy/meeting/README.md)에 따라 브라우저, 가상 카메라와 오디오 입출력을 준비한다. 컨트롤러에서 대상 기기와 담당자를 확인한다.
2. 테스트 회의에서 표시 이름과 영상을 확인한다. 상대방 음성과 Anima의 응답을 따로 확인한다. 소리가 반복되면 공유 전에 연결을 점검한다.
3. 보드 공유는 macOS와 Ubuntu에서 가능하다. Windows 환경은 지원하지 않는다. 회의의 공유 권한을 확인하고 공개 가능한 짧은 자료로 참가자 화면, 공유 중지와 퇴장을 확인한다.

## 정보 범위

참가자에게 AI 참가와 처리 내용을 설명하고 필요한 동의를 확인한다. 게시할 때마다 보드 전체가 교체된다. 계속 표시할 내용도 포함해 교체할 문서 전체를 확인한다.
