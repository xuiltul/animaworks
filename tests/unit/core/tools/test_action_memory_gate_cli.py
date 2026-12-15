from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest


def _install_fake_gmail(monkeypatch: pytest.MonkeyPatch) -> list:
    """Install a fake core.integrations.gmail module so cli_dispatch can run it inline."""
    called: list = []
    fake_mod = types.ModuleType("core.integrations.gmail")

    def fake_cli_main(_argv):
        called.append(_argv)

    fake_mod.cli_main = fake_cli_main
    monkeypatch.setitem(sys.modules, "core.integrations.gmail", fake_mod)
    return called


def test_cli_without_rules_still_executes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from cli.tool_dispatch import cli_dispatch

    anima_dir = tmp_path / "animas" / "mei"
    (anima_dir / "knowledge").mkdir(parents=True)
    monkeypatch.setenv("ANIMAWORKS_ANIMA_DIR", str(anima_dir))
    monkeypatch.setattr(sys, "argv", ["animaworks-tool", "gmail", "draft", "--to", "a@example.com"])

    called = _install_fake_gmail(monkeypatch)

    cli_dispatch()

    assert capsys.readouterr().err == ""
    assert called == [["draft", "--to", "a@example.com"]]
