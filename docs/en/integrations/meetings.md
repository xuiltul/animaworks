<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/integrations/meetings.md -->
<!-- i18n: source-sha256=f7883c269c8cf675cf638bb7da913689a5ecb6a64c88fda3ca6414795bde6e49 generated=2026-12-14 engine=codex model=gpt-6 translator=2 -->

> Confirmed commit: d6bad2fc4

# Joining meetings

[Zoom RTMS](zoom.md) receives transcripts. To join under an Anima’s name, show a camera image and respond when addressed, provide a dedicated environment running the Zoom client.

```mermaid
flowchart LR
    Controller[anima-meeting] --> Body[Meeting host]
    Body --> Zoom[Zoom client]
    Zoom <-->|Audio| Bridge[Browser bridge]
    Bridge <--> Server[AnimaWorks voice]
    Server --> Board[Board window]
    Board -->|Share| Zoom
```

## First rehearsal

1. Follow the [host instructions](../../../deploy/meeting/README.md) to prepare the browser, virtual camera and audio routing. Verify the host and member in the controller.
2. Check the display name and video in a test meeting. Verify incoming speech and outgoing replies separately. Resolve any audio loop before sharing.
3. Board sharing is available on macOS and Ubuntu hosts. The Windows host lacks this feature. Check meeting permissions, share a short public sample, verify the participant view, stop sharing and leave.

## Information boundaries

Explain AI participation and processing to attendees and confirm necessary consent. Each board update replaces the whole document. Review the complete replacement, including anything that should remain visible.
