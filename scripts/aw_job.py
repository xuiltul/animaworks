"""Launch a local job in the caller's environment and print its TaskStore wait."""

import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4


def start(anima: Path, command: list[str]) -> dict[str, str]:
    key = uuid4().hex
    job = anima / "state" / "jobs" / key
    job.mkdir(parents=True, mode=0o700)
    # Only the caller executes argv. TaskStore observes an atomic exit marker.
    with (job / "output").open("wb") as log:
        subprocess.Popen(
            ["sh", "-c", 'env "$@"; echo $? > "$0/tmp" && mv "$0/tmp" "$0/exit"', str(job), *command],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
    deadline = datetime.now(UTC) + timedelta(hours=6)
    return {"kind": "external", "ref": "job:" + key, "until": deadline.isoformat()}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python3 run/aw_job.py COMMAND [ARG ...]")
    print(json.dumps(start(Path(__file__).resolve().parents[1], sys.argv[1:])))
