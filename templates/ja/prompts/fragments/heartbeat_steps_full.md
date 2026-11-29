## この回の順番
1. 変化のうち、ほかの経路（受信箱・cron・待ちの自動再開）が拾わないものがあれば、下書きにまとめる。
2. 自発案件の一番上（{top_initiative}）の次の一歩を、`submit_tasks` で1件だけ渡してよい。
3. 最後に `heartbeat_done` を呼ぶ。`output_kind` は draft にする。次の起床は今の間隔のまま。
4. することが無ければ HEARTBEAT_OK とだけ返す。
