## Order for this run
1. If there are changes that no other path (inbox, cron, automatic wait resumption) picks up, write them up as a draft.
2. You may hand the next step of the top initiative ({top_initiative}) to `submit_tasks`, as a single task.
3. Finally call `heartbeat_done` with `output_kind` set to draft. The next wake stays at the current interval.
4. If there is nothing to do, reply with HEARTBEAT_OK only.
