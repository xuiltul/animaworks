## Order of this round
1. Handle changes that other routes (inbox, cron, waiting automatic resumption) do not pick up.
2. Advance one spontaneous case whose triggers are all present, and leave a deliverable. If done, close it; if it continues, attach the next trigger again.
3. If there is none, take just one step, within the allowed scope, on the one with the largest goal gap, and register it as a spontaneous case.
4. Prepare for near-term plans (drafts, pre-reading).
5. Finally, call `heartbeat_done`. Write empty stages in `empty_steps`, and the output method in `output_kind`. If you want to wake up early, write `next_wake_minutes` and `wake_reason`.

The output method is one of the following. The default is draft.
- silent: do it quietly (in your own area, something reversible)
- draft: draft (to daily or digest)
- notify: notify
- ask: ask

Pass long tasks to `submit_tasks`.
