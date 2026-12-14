> 確認したコミット: 193a5e72

# 記憶の統合と忘却

記憶の統合は Anima による判断と、フレームワークが行う候補収集・索引保守から成る。時刻は設定可能であり、既定の日次統合は 02:00、週次統合は日曜 03:00 である。週次統合は `weekly_enabled` が有効な場合に実行される。

## 日次処理

`server/supervisor/_mgr_scheduler.py` が日次 job を登録し、`core/lifecycle/system_consolidation.py` の `_handle_daily_consolidation` が対象 Anima を選ぶ。無活動期間や直近 24 時間の記録数に応じて、実行を見送ることがある。

日次処理は活動ログを日付付きのエピソードに要約します。低活性の候補を索引上に記録し、知識・手順の本文は保持します。

## 週次処理

週次統合では重複や忘却の候補、知識ファイルの形式とサイズを確認し、Anima が更新や保管を判断します。

## 忘却候補と閾値

`core/memory/maintenance/forgetting.py` の日次 downscaling は、通常の知識・エピソードについて、最終利用から 90 日を超え、利用回数が 3 未満の場合に低活性として印を付ける。手順は別基準で、180 日を超えて未使用かつ利用合計が 3 未満の場合、または失敗が 3 回以上で効用が 0.3 未満の場合に低活性として印を付ける。保護済みの記憶や再利用されている記憶は対象から除外される。

週次の忘却候補には、低活性状態が 90 日を超え、利用回数が 2 以下の記憶が含まれる。これは削除命令ではなく、Anima が本文や周辺情報を見て保管するかを決めるための候補である。候補提示の対象や保護規則の実装は `ForgettingEngine` が担う。

## 手続きの利用追跡

手順が間違っていた・古かったときは `report_procedure_outcome` でメモをつけて記録する。結果は frontmatter の `success_count`、`failure_count` と `confidence` の更新に使われ、忘却候補の判定に使われる。手順の書き直しは、手順を使う Anima が `write_memory_file` で行う。

## RAG 索引の定期更新

RAG 索引更新は週次統合とは別の単一スケジュールである。`server/supervisor/_mgr_scheduler.py` の日次 indexing job が既定 04:00 に記憶ファイル、facts、共有データを反映し、BM25 と entity 索引も更新する。週次 post-processing が別途 RAG 全体を再構築する経路はない。索引と復旧経路は[意図的想起と検索](retrieval.md)を参照する。
