<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/memory/priming.md -->
<!-- i18n: source-sha256=2aebeab10eb81afc904d6169b6ec912b504bdd838515364769059cbc6a793d1b generated=2026-12-14 engine=offline model=offline translator=2 -->

# Memory at runtime

Human chats load the sender profile. Chat, inbox, heartbeat and cron runs receive pending tasks. Recent outbound messages help prevent duplicate contacts. Pending human notifications are handled separately.

Use `search_memory` when you need knowledge, episodes, activity history or existing facts. Choose `scope="skills"` for skills and `scope="procedures"` for procedures. Check the source with `read_memory_file`. Treat results as reference material and respect permissions and approval requirements.

At session end, the episode summary also serves as the handoff. Separate compression runs only when the conversation exceeds its configured context budget during a session. Existing `facts/` remain searchable. Automatic fact extraction and reconciliation have been retired.
