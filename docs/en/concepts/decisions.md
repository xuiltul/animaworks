<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/concepts/decisions.md -->
<!-- i18n: source-sha256=544694d8c67d4fb2071df2b5dc9a6624f290d26f3e7cd1f5523a9da5d4a2e972 generated=2026-12-14 engine=codex model=gpt-6 translator=2 -->

> Confirmed commit: d6bad2fc4

# Design decisions along the path of a request

Follow a request through recall, delegation and reporting. Each step has a different balance between automatic context and explicit instructions.

## Starting a conversation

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
        T->>M: search_memory
        M-->>T: Matches
        T->>M: read_memory_file
    end
    T-->>R: Answer and events
    R-->>U: Stream via server
```

A human chat can start with a sender profile and unfinished work. To find which revision someone approved, search the record and read the original. Recent outbound messages help prevent duplicate replies. See [runtime memory](../memory/priming.md).

## Separating records from decisions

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

The session summary also provides the next handoff. Read the underlying record for conditions omitted from the summary. An index can be rebuilt, but losing a record loses the evidence. This is why summaries, index maintenance and edits to knowledge have separate roles.

## Evaluating autonomy

An assignee can register a task after a human asks for help. Counting the creator alone drops that request. Link each trigger, assignee, decision and outcome. For a send request, record who defined the rule, which revision was tested and who authorized sending.

[Field notes](../case-studies/team.md) · [Practice delegation](../guides/handoffs.md)
