受信箱・cron・自動再開と重複しない範囲で、目標に役立つ仕事を1つ進める。必要なければ何もしなくてよい。長い作業は `submit_tasks` に渡す。
最後に `heartbeat_done` で結果を記録する（作業なしは outcome=none）。自発案件には成果と次のきっかけを残す。出力は既定で draft。早めの起床が必要なら `next_wake_minutes` と `wake_reason` を指定する。
