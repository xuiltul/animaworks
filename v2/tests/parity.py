"""Read-only comparisons using an owner-only Unix socket. Does not run any job."""

import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
root = Path(sys.argv[1]).resolve()
os.environ["ANIMAWORKS_DATA_DIR"] = str(root)
from core.runtime.schedule_parser import parse_cron_md
from core.tooling.handler import ToolHandler
from core.tooling.permissions import check_tool_access
from core.tooling.policy.command_policy import evaluate_command, load_command_policy_context

cases = []
for p in sorted((root / "animas").iterdir()):
    if not (p / "status.json").exists():
        continue
    handler = ToolHandler(p, memory=None)
    ctx = load_command_policy_context(p, cwd=p)
    for job in parse_cron_md((p / "cron.md").read_text()):
        if job.type == "command":
            expected = evaluate_command(job.command, ctx).allowed
            assert expected, (p.name, "cron permission review required")
            cases.append((p.name, dict(kind="command", value=job.command), expected))
    for action in ["read", "write"]:
        for target in [
            p / "IDENTITY.md",
            p / "notes.md",
            root / "shared" / "notes.md",
            root / "config.json",
            root / "animas/sakura/cron.md",
        ]:
            expected = handler._check_file_permission(str(target), write=action == "write") is None
            cases.append((p.name, dict(kind=action, value=str(target)), expected))
    for tool, act in [
        ("slack", "send"),
        ("chatwork", "send"),
        ("gmail", "unread"),
        ("discord", "guilds"),
        ("google_calendar", "list"),
        ("google_tasks", "tasklists"),
    ]:
        expected = check_tool_access(p, tool, act, origin="core").allowed
        cases.append((p.name, dict(kind="external", value=tool, action=act), expected))

with httpx.Client(
    transport=httpx.HTTPTransport(uds=str(Path(sys.argv[2]) / "api.sock")), base_url="http://localhost", timeout=20
) as c:

    def check(case):
        name, req, expected = case
        result = c.post("/api/policy/" + name, json=req).raise_for_status().json()
        assert result["allowed"] == expected, (name, req["kind"], expected)
        return req["kind"], expected

    with ThreadPoolExecutor(max_workers=5) as pool:
        print(len(cases), Counter(pool.map(check, cases)))
