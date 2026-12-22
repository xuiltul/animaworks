"""No live job is executed. Check every definition against v1 and race a synthetic job."""

import asyncio
import json
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from core.runtime.rust_cron import RustCron
from core.runtime.schedule_parser import parse_cron_md, parse_schedule

binary = root / "v2/target/debug/animaworks-v2"


def enroll(data):
    plan = json.loads(subprocess.check_output([binary, "bridge", "plan", data]))
    d = data / "run/cron-v2"
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    (d / "approved").write_text("".join(j["digest"] + "\n" for j in plan))
    return plan


def check(data):
    # Validation uses the real root without copying job contents or credentials.
    plan = json.loads(subprocess.check_output([binary, "bridge", "plan", data]))
    for j in plan:
        jobs = parse_cron_md((data / "animas" / j["owner"] / "cron.md").read_text())
        t = jobs[j["number"] - 1]
        assert (t.name, t.type, t.schedule) == (j["name"], j["kind"], j["schedule"])
        assert parse_schedule(t.schedule).get_next_fire_time(
            None, datetime.now().astimezone()
        ) == datetime.fromisoformat(j["next"])
        if (data / "run/cron-v2/approved").exists():
            asyncio.run(
                RustCron(binary, data, j["owner"])._invoke("check", j["owner"], payload=t.model_dump_json().encode())
            )
    print(len(plan), "job definitions agree")


async def reserve_together(b, task):
    return await asyncio.gather(*(b.reserve(task) for _ in range(12)))


def race():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp).resolve()
        p = d / "animas/test"
        p.mkdir(parents=True)
        (p / "status.json").write_text('{"model":"test"}')
        text = "## smoke\nschedule: * * * * *\ntype: command\ncommand: printf RECEIPT"
        (p / "cron.md").write_text(text)
        enroll(d)
        b = RustCron(binary, d, "test")
        task = parse_cron_md(text)[0]
        results = asyncio.run(reserve_together(b, task))
        assert results.count("duplicate") == 11
        receipt = next(x for x in results if x != "duplicate")
        assert subprocess.check_output(b.command(receipt)) == b"RECEIPT"
        assert subprocess.run(b.command(receipt), capture_output=True).returncode != 0
        asyncio.run(b.finish(receipt, True, False))
        print("concurrent claims 12, executions 1, replay refused")


race()
if len(sys.argv) > 1:
    check(Path(sys.argv[1]))
