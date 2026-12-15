<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/concepts/decisions.md -->
<!-- i18n: source-sha256=c89b098f823aaf9bc45ebaa533e90b1d52e1613efb3b3e1889cb7e3e61868d95 generated=2026-12-15 engine=codex model=gpt-6 translator=2 -->

> 확인한 커밋: d6bad2fc4

# 업무 흐름으로 보는 설계 결정

요청을 받은 뒤 이전 기록을 찾고 다른 담당자에게 위임해 결과를 돌려주는 과정에서 자동으로 전달되는 정보와 직접 지정할 사항을 살펴본다.

## 대화 시작

```mermaid
sequenceDiagram
    participant U as User
    participant R as Anima root
    participant T as Task runner
    participant M as Memory
    U->>R: Chat via server
    R->>T: Start turn
    T->>M: Sender and open work
    M-->>T: Context
    opt Evidence needed
        T->>M: Glob / Grep
        M-->>T: Matches
        T->>M: read_memory_file
    end
    T-->>R: Answer and events
    R-->>U: Stream via server
```

사람과의 채팅에서는 발신자 프로필과 미완료 업무가 단서가 된다. 이전 승인이 어느 버전에 해당하는지는 기록을 검색해 원문에서 확인한다. 최근 발신 기록은 중복 연락 방지에 쓴다. [실행 시 기억](../memory/priming.md)을 참고한다.

## 기록과 판단을 구분하는 이유

```mermaid
flowchart LR
    Logs[Activity] --> Summary[Episode summary]
    Summary --> Next[Next chat]
    Files[Knowledge and procedures] --> Index[Search index]
    Summary --> Index
    Index --> Hits[Matches]
    Hits --> Check[Read original]
    Check --> Review[Review or update]
    Review --> Files
```

세션 요약은 인수인계에도 쓰인다. 빠진 조건은 원문에서 확인한다. 기록을 잃으면 근거도 사라지므로 요약과 지식 본문 편집은 별도로 진행한다.

## 자율성 평가

사람의 상담을 받은 담당자가 직접 작업을 등록할 수 있다. 등록자만 세면 최초 요청이 빠진다. 발단과 담당자, 판정, 결과를 건별로 연결한다. 전송 요청이라면 규칙을 정한 사람, 검증한 버전, 전송을 승인한 사람을 따로 기록한다.

[운영 사례](../case-studies/team.md) · [위임 실습](../guides/handoffs.md)
