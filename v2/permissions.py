"""Use the production worker's policy without executing an operation."""

import json
import signal
import sys
from pathlib import Path


def decide(directory, request):
    kind = request["kind"]
    value = request["value"]
    if kind == "command_batch":
        from core.tooling.policy.command_policy import evaluate_command, load_command_policy_context

        ctx = load_command_policy_context(directory, cwd=directory)
        return (
            isinstance(value, list)
            and bool(value)
            and all(isinstance(cmd, str) and cmd.strip() and evaluate_command(cmd, ctx).allowed for cmd in value)
        )
    if not isinstance(value, str) or not value.strip():
        return False
    if kind == "external":
        from core.tooling.permissions import check_tool_access

        action = request["action"]
        return bool(
            isinstance(action, str)
            and action.strip()
            and check_tool_access(directory, value, action, origin="core").allowed
        )
    if kind == "command":
        from core.tooling.policy.command_policy import evaluate_command, load_command_policy_context

        return evaluate_command(value, load_command_policy_context(directory, cwd=directory)).allowed
    if kind in ("read", "write"):
        from core.tooling.handler import ToolHandler

        handler = ToolHandler(directory, memory=None)
        return handler._check_file_permission(value, write=kind == "write") is None
    return False


if __name__ == "__main__":
    signal.alarm(10)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.exit(0 if decide(Path(sys.argv[1]), json.load(sys.stdin)) else 3)
