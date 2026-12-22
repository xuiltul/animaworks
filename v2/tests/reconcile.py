"""Read-only check of dispatch receipts against the workers' own completion records."""
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

root = Path(sys.argv[1]).resolve()
directory = root / "run/cron-v2"
db = sqlite3.connect((directory / "dispatch.sqlite3").as_uri() + "?mode=ro", uri=True)
counts = Counter()
for marker in sorted((directory / "enabled").iterdir()):
    if not marker.is_file() or marker.name.startswith("."):
        continue
    owner = marker.name
    since = marker.stat().st_mtime
    logs = defaultdict(list)
    for path in sorted((root / "animas" / owner / "activity_log").glob("????-??-??.jsonl")):
        if path.stat().st_mtime < since:
            continue
        with path.open() as stream:
            for line in stream:
                if "cron_executed" not in line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    counts["unreadable"] += 1
                    continue
                if event.get("type") != "cron_executed":
                    continue
                ts = datetime.fromisoformat(event["ts"])
                meta = event.get("meta") or {}
                if ts.timestamp() < since or not ({"status", "exit_code"} & meta.keys()):
                    continue
                ok = meta["exit_code"] == 0 if "exit_code" in meta else meta["status"] == "completed"
                logs[meta.get("task_name")].append((ts, ok, "exit_code" in meta))
    for job, status, start, end in db.execute(
        "SELECT job,status,started,ended FROM runs WHERE owner=? ORDER BY minute", (owner,)
    ):
        begin = datetime.fromisoformat(start)
        if begin.timestamp() < since:
            continue
        stop = datetime.fromisoformat(end) if end else datetime.now().astimezone()
        records = logs[job]
        matches = [entry for entry in records if begin <= entry[0] <= stop]
        for record in matches:
            records.remove(record)
        if not end:
            counts["in_progress"] += 1
        elif status != "done":
            counts["failed_or_uncertain"] += 1
        elif len(matches) == 2 and [m[2] for m in sorted(matches)] == [True, False]:
            # A command with output can trigger a separate LLM completion.
            counts["matched_with_followup" if all(m[1] for m in matches) else "disagree"] += 1
        elif len(matches) != 1:
            counts["multiple" if matches else "missing"] += 1
        elif matches[0][1]:
            counts["matched"] += 1
        else:
            counts["disagree"] += 1
    counts["unmatched_logs"] += sum(map(len, logs.values()))
print(dict(counts))
sys.exit(any(n for k, n in counts.items() if k not in {"in_progress", "matched", "matched_with_followup"}))
