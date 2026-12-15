# 記憶の統合と見直し

既定の日次統合は 02:00、週次統合は日曜 03:00 である。週次統合は `weekly_enabled` が有効な場合に実行される。

## 日次処理

`server/supervisor/_mgr_scheduler.py` が日次 job を登録し、`core/lifecycle/system_consolidation.py` の `_handle_daily_consolidation` が対象 Anima を選ぶ。無活動期間や直近 24 時間の記録数に応じて、実行を見送ることがある。

日次処理は活動ログを日付付きのエピソードに要約する。

## 週次処理

週次統合では知識ファイルの形式とサイズを確認し、Anima が更新や保管を判断する。

## 手続きの利用追跡

手順が間違っていた・古かったときは `report_procedure_outcome` でメモをつけて記録する。結果は frontmatter の `success_count`、`failure_count` と `confidence` の更新に使われる。手順の書き直しは、手順を使う Anima が `write_memory_file` で行う。
