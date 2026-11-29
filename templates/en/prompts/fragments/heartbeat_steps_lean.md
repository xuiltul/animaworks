## Order for this run
1. Handle the changes that no other path (inbox, cron, automatic wait resumption) picks up.
2. Advance one initiative whose trigger is met and leave an artifact. Close it when it is finished; when it continues, set its next trigger.
3. If there is none, take one step, within what you may do, on the objective with the largest gap, and register it as an initiative.
4. Prepare for what is coming soon (drafts, reading ahead).
5. Finally call `heartbeat_done`. Put the steps that were empty in `empty_steps` and the output kind in `output_kind`. To wake sooner, give `next_wake_minutes` and `wake_reason`.

Output kinds (default: draft):
- silent: do it quietly (within your own area, and reversible)
- draft: a draft (for the daily report or digest)
- notify: let people know
- ask: ask

Hand long work to `submit_tasks`.
