<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/memory/consolidation.md -->
<!-- i18n: source-sha256=18722d7fe7aaa796d90d31013facd973706236bacd00d6c617169123f71a30e9 generated=2026-11-29 engine=local model=deepseek-v4.1-flash-1017-abl translator=2 -->

> Confirmed commit: 193a5e72

# Memory Consolidation and Forgetting

Memory consolidation consists of judgment by Anima and candidate collection and index maintenance performed by the framework. The timing is configurable, with the default daily consolidation at 02:00 and weekly consolidation on Sunday at 03:00. Weekly consolidation runs when `weekly_enabled` is enabled.

## Daily Processing

`server/supervisor/_mgr_scheduler.py` registers the daily job, and `_handle_daily_consolidation` in `core/lifecycle/system_consolidation.py` selects the target Anima. Depending on inactivity periods or the number of records in the last 24 hours, execution may be skipped.

The Anima's `run_consolidation` summarizes the previous day's activity log into date-tagged episodes and extracts atomic facts from the summary. In the subsequent framework post-processing, `ForgettingEngine.synaptic_downscaling` marks low-activity candidates on the index. There is no nightly processing that rewrites the body of knowledge or procedure files.

## Weekly Processing

The weekly Anima cycle is handled by `_run_weekly_consolidation` in `core/anima/lifecycle.py`. `ConsolidationEngine` prepares merges, conflicts between facts, and forgetting candidates, while `hygiene.py` reports candidates for format or size checks on knowledge files. These are included in the weekly prompt, and the Anima judges the content and updates and stores memory files. The hygiene scan itself does not move or delete memory files.

## Forgetting Candidates and Thresholds

`core/memory/maintenance/forgetting.py`'s daily downscaling marks regular knowledge and episodes as low-activity if more than 90 days have passed since last use and usage count is fewer than 3. Procedures use a different criterion: they are marked as low-activity if unused for more than 180 days with total usage below 3, or if there are 3 or more failures and utility is below 0.3. Protected or reused memories are excluded from consideration.

Weekly forgetting candidates include memories that have been in a low-activity state for more than 90 days with usage count of 2 or fewer. This is not a deletion command but a candidate list for Anima to decide whether to retain based on the content and surrounding context. Candidate presentation scope and protection rule implementation are handled by `ForgettingEngine`.

## Procedure Usage Tracking

When a procedure was wrong or outdated, record a note with `report_procedure_outcome`. The results are used to update `success_count`, `failure_count`, and `confidence` in the frontmatter, and are used to determine forgetting candidates. Rewriting procedures is done with `write_memory_file` by the Anima that uses the procedure.

## Periodic Update of the RAG Index

The RAG index update is a single schedule separate from the weekly integration. `server/supervisor/_mgr_scheduler.py`'s daily indexing job reflects memory files, facts, and shared data at the default time of 04:00, and also updates the BM25 and entity indexes. There is no path where weekly post-processing separately rebuilds the entire RAG. For the index and recovery paths, refer to [Intentional Recall and Search](retrieval.md).
