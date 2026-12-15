<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/memory/priming.md -->
<!-- i18n: source-sha256=9de5508d304ce5c5877d7b690d8f9a3f87c8338a669fb76fbd48817a1898d522 generated=2026-12-15 engine=codex model=gpt-6 translator=2 -->

# Memory at runtime

Human chats include the sender profile. Inbox and Heartbeat include recent outbound messages. Human notifications go to chat and Heartbeat. Heartbeat includes the task queue. Use list_tasks elsewhere as needed.

When needed, [explore files directly](retrieval.md) for past conversations and knowledge. Treat results as reference material and respect permissions and approval requirements.

At session end, the episode summary also serves as the handoff. Separate compression runs only when the conversation exceeds its configured context budget during a session. Existing `facts/` remain searchable. Automatic fact extraction and reconciliation have been retired.
