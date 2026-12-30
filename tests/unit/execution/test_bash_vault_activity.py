"""Synthetic shell fixtures only: no real vault, credentials or services."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from core.execution.engines.claude._sdk_stream import _handle_tool_result_block, _handle_tool_use_block
from core.execution.tool_evidence import ToolEvidence, sanitise_tool_args, summarise_tool_input
from core.tooling.handler import ToolHandler

VALUE = "synthetic-vault-value-123"
COMMANDS = [
    "animaworks-tool vault get EXAMPLE",
    f"animaworks-tool vault store EXAMPLE {VALUE}",
    "true && animaworks-tool vault get EXAMPLE; true",
    "animaworks-tool vault get EXAMPLE | cat",
    'x=$(animaworks-tool vault get EXAMPLE); printf %s "$x"',
    f'x={VALUE}; animaworks-tool vault store EXAMPLE "$x"',
    "animaworks vault get EXAMPLE",
    'animaworks-tool "vault" get EXAMPLE',
    "animaworks-tool va\\ult get EXAMPLE",
    "animaworks-tool va\\\nult get EXAMPLE",
    "true; " + " " * 2000 + "animaworks-tool vault get EXAMPLE",
]


def read_entries(path: Path) -> list[dict]:
    return [
        json.loads(line) for file in (path / "activity_log").glob("*.jsonl") for line in file.read_text().splitlines()
    ]


@pytest.mark.parametrize("command", COMMANDS)
def test_evidence_masks_only_the_copy(tmp_path, command):
    args = {"command": command, "description": VALUE}
    original = copy.deepcopy(args)
    # A shell function stands in for both CLIs; no vault is accessed.
    setup = f"animaworks-tool() {{ printf %s {VALUE}; }}; animaworks() {{ animaworks-tool; }}; "
    result = subprocess.run(["/bin/bash", "-c", setup + command], capture_output=True, text=True, check=True)
    assert result.stdout == VALUE
    evidence = ToolEvidence(tmp_path)
    evidence.record_tool_call("Bash", args, "synthetic", result.stdout)
    assert args == original
    assert result.stdout == VALUE
    entries = read_entries(tmp_path)
    assert len(entries) == 2
    assert VALUE not in json.dumps(entries)
    assert all(e["content"] == "[REDACTED]" for e in entries)
    assert entries[0]["meta"]["args"] == {"command": "[REDACTED]"}


@pytest.mark.parametrize("command", COMMANDS)
def test_sdk_result_uses_matching_input(tmp_path, command):
    pending = {}
    block = SimpleNamespace(name="Bash", id="synthetic", input={"command": command})
    _handle_tool_use_block(block, pending, None, "claude-sonnet-4-6")
    result = SimpleNamespace(tool_use_id="synthetic", content=VALUE, is_error=False)
    _handle_tool_result_block(result, pending, None, "claude-sonnet-4-6", anima_dir=tmp_path)
    assert result.content == VALUE
    assert read_entries(tmp_path)[0]["content"] == "[REDACTED]"


@pytest.mark.parametrize("name", ["Bash", "execute_command"])
def test_handler_returns_original_value(name):
    handler = ToolHandler.__new__(ToolHandler)
    handler._dispatch = {name: lambda args: VALUE}
    handler._activity = MagicMock()
    args = {"command": f"animaworks-tool vault store EXAMPLE {VALUE}"}
    assert handler.handle(name, args) == VALUE
    assert VALUE not in str(handler._activity.log.call_args_list)
    assert VALUE in args["command"]


def test_ordinary_shell_and_other_tools_unchanged(tmp_path):
    args = {"command": "printf hello", "description": "ordinary"}
    assert sanitise_tool_args("Bash", args) == args
    assert summarise_tool_input("Bash", args) == args["command"]
    evidence = ToolEvidence(tmp_path)
    evidence.record_tool_call("Bash", args, "ordinary", "hello")
    assert read_entries(tmp_path)[1]["content"] == "hello"
    assert sanitise_tool_args("Read", {"file_path": "vault.txt"}) == {"file_path": "vault.txt"}
