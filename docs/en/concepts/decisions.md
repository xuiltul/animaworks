<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/concepts/decisions.md -->
<!-- i18n: source-sha256=c89b098f823aaf9bc45ebaa533e90b1d52e1613efb3b3e1889cb7e3e61868d95 generated=2026-12-15 engine=codex model=gpt-6 translator=2 -->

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
        T->>M: Glob / Grep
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

Session summaries help with handoff. Reopen the original records to recover missing conditions. Because losing those records would remove the evidence, summarization and editing the knowledge files are separate operations.

## Evaluating autonomy

An assignee can register a task after a human asks for help. Counting the creator alone drops that request. Link each trigger, assignee, decision and outcome. For a send request, record who defined the rule, which revision was tested and who authorized sending.

[Field notes](../case-studies/team.md) · [Practice delegation](../guides/handoffs.md)
