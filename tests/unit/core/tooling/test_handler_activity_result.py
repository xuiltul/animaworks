from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from core.tooling.handler import ToolHandler


def test_tool_result_activity_writes_normalized_error_flag(tmp_path: Path) -> None:
    anima_dir = tmp_path / "animas" / "test-anima"
    anima_dir.mkdir(parents=True)
    handler = ToolHandler(anima_dir=anima_dir, memory=MagicMock())
    handler._activity = MagicMock()

    handler._log_tool_result_activity("Bash", "Error: command failed", tool_use_id="tool-1")

    handler._activity.log.assert_called_once()
    args, kwargs = handler._activity.log.call_args
    assert args == ("tool_result",)
    assert kwargs["meta"]["result_status"] == "fail"
    assert kwargs["meta"]["is_error"] is True


def test_tool_result_activity_writes_success_flag(tmp_path: Path) -> None:
    anima_dir = tmp_path / "animas" / "test-anima"
    anima_dir.mkdir(parents=True)
    handler = ToolHandler(anima_dir=anima_dir, memory=MagicMock())
    handler._activity = MagicMock()

    handler._log_tool_result_activity("Read", "contents", tool_use_id="tool-2")

    meta = handler._activity.log.call_args.kwargs["meta"]
    assert meta["result_status"] == "ok"
    assert meta["is_error"] is False


def test_vault_values_reach_the_caller_but_not_the_activity_log(tmp_path: Path, monkeypatch) -> None:
    anima_dir = tmp_path / "animas" / "test-anima"
    anima_dir.mkdir(parents=True)
    vault = MagicMock()
    vault.get.return_value = "synthetic-secret"
    monkeypatch.setattr("core.config.vault.get_vault_manager", lambda: vault)
    handler = ToolHandler(anima_dir=anima_dir, memory=MagicMock())

    assert handler.handle("vault_get", {"key": "TOKEN"}) == "synthetic-secret"
    handler.handle("vault_store", {"key": "TOKEN", "value": "synthetic-secret"})

    vault.store.assert_called_once()
    assert "synthetic-secret" in vault.store.call_args.args
    written = "".join(path.read_text(encoding="utf-8") for path in anima_dir.rglob("*.jsonl"))
    assert "synthetic-secret" not in written
    assert written.count("[REDACTED]") == 2
    assert '"result_bytes": 16' in written
    assert "TOKEN" in written
