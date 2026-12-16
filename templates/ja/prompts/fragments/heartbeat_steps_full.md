ほかの経路で扱わない変化は下書きにまとめる。自発案件（{top_initiative}）の次の一歩だけを `submit_tasks` で1件まで渡せる。
`heartbeat_done` で output_kind=draft を記録し、起床間隔は維持する。作業がなければ outcome=none とし、HEARTBEAT_OK とだけ返す。
