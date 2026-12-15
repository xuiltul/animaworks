【重要】直属部下のAnimaにタスクを委譲する（部下のTaskExecが実行する。あなた自身は実行しない）。
既知の担当・対象・進捗で重複を確認し、不足分だけ list_tasks で調べる。未完の依頼には既存の task_id を添えて担当者へ send_message で追記する。
summary の先頭に [PR #N]・[Issue #N]・対象名のいずれかを付ける。反復し得る依頼は subject（例 github:owner/repo#123）と任意の version（例 head SHA）を指定する。同じ相手・subject・version の未完依頼は既存の task_id が返り、deduplicated=true で DM は送られない。登録結果の task_id と status を使い、変更がなければ読み直さない。
instruction は自己完結させる（TaskExecは会話履歴を持たない）。PR番号・URL・直してほしい点・完了の目安だけを書き、手順条件や台帳の状態語で縛らない。
