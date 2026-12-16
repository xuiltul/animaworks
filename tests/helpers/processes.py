"""Real subprocess fixtures for CLI runner lifecycle tests."""

import os
import subprocess
import sys


def start_separate_session_grandchild() -> tuple[subprocess.Popen, int]:
    """Start a job with a descendant outside its process group, including on macOS."""
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import subprocess; child = subprocess.Popen(['sleep','300'], start_new_session=True); print(child.pid, flush=True); child.wait()",
        ],
        start_new_session=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    grandchild_pid = int(proc.stdout.readline().strip())
    assert os.getpgid(grandchild_pid) != os.getpgid(proc.pid)
    return proc, grandchild_pid
