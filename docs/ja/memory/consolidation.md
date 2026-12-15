# 記憶の統合と見直し

重要な決定、失敗の原因、再利用できる手順は作業中に記録する。経緯は `episodes/`、確認済みの知識は `knowledge/`、手順は `procedures/` に保存する。

## 定期的な見直し

全員を対象とした日次・週次統合と起動時の未実行分の再処理は廃止した。旧設定 `daily_enabled` と `weekly_enabled` は無効になる。定期的な見直しが必要な場合は、対象の Anima の `cron.md` に範囲と頻度を指定する。個別に登録した cron はそのまま動作する。

## 実行時の文脈

Heartbeat には既存のタスク一覧と新しい結果、未処理の受信情報を渡す。直近の送信記録は Inbox と Heartbeat に、人間向け通知はチャットと Heartbeat に渡す。他のタスクを確認するには `list_tasks` を使う。会話が途切れても時間だけを理由にセッションを破棄しない。手動圧縮とコンテキスト上限時の引き継ぎは利用できる。

## 手続きの利用追跡

手順が間違っていた・古かったときは `report_procedure_outcome` でメモをつけて記録する。結果は frontmatter の `success_count`、`failure_count` と `confidence` の更新に使われる。手順の書き直しは、手順を使う Anima が `write_memory_file` で行う。
