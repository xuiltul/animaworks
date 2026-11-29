## Order for this round
1. If there are any changes that other routes (inbox / cron / pending automatic resumption) will not pick up, summarize them in a draft.
2. You may pass just one next step for the top spontaneous case ({top_initiative}) at `submit_tasks`.
3. Finally, call `heartbeat_done`. Set `output_kind` to draft. The next wake-up stays at the current interval.
4. If there is nothing to do, just return HEARTBEAT_OK.
