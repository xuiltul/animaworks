自分の残作業を後で実行する。新規は task_id・title・description を指定。Cron では各件に waiting_for が必須。task・time（タイムゾーン付き未来日時）は自動再開、message・external は条件成立を確認後、既存 task_id と resume=true で再開する。稼働中・終了済みは再開しない。部下には delegate_task。
