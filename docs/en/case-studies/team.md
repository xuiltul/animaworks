<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/case-studies/team.md -->
<!-- i18n: source-sha256=f16a1e114d8d4be768197e802499db4b979ff01f74b2dadfabdf762084e9007c generated=2026-12-14 engine=codex model=gpt-6 translator=2 -->

> Confirmed commit: d6bad2fc4

# Three decisions from a team of eight

These examples reconstruct how one organization of humans and eight Animas worked in November and December 2026. Roles replace names, and customer details, quotes and ticket IDs are omitted. The team chose this division of labor.

## Engineering — A change stopped after provisional approval

```mermaid
flowchart TD
    Support --> Product
    Monitoring --> Product
    Research --> Product
    Product --> Lead
    Lead --> Engineer
    Engineer <--> Reviewer
    Engineer <--> Tester
    Engineer -->|Ready request| Lead
```

1. Support brought the request to the product lead. Engineering found the existing resend action regenerated the text. The acceptance criterion was preserving the original wording.
2. A reviewer provisionally approved revision A. The tester ran A and requested changes. A separate finding went back to the product lead for a scope decision.
3. The code changed again after B passed. The next morning C passed, the lead marked the change ready, and it landed that day.

Match each verdict to a revision. Git history confirmed integration. It cannot establish customer recovery or the extent of human involvement.

## Operations — Why the start time stayed the same

A growing backlog prompted a proposal to start earlier. The monitoring reports showed the queue clearing at 02:40 and 02:50 on consecutive nights, ahead of the 03:30 target. The engineering lead kept the start time and tracked workload reduction separately.

Peak queue length alone can mistake incoming work for a stall. Tell the next operator what must finish and by when.

## Research — Approved on the board, still waiting in practice

The lead approved checking product and pricing pages directly in a reply to the weekly report. Two days later the researcher was still waiting. The lead followed up directly. The researcher changed the method and agreed to revert if the weekly comparison showed no new information for two weeks.

Records confirm the new collection ran. Its effectiveness remains unmeasured. To try this, [assign an owner and recipient](../guides/handoffs.md) and [schedule a review](../guides/routine-work.md).
