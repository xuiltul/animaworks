from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
"""Thinking effort chosen per model, including fallback models."""

import argparse
import json
from pathlib import Path

import pytest

from core.config import model_mode
from core.config.model_config import effort_for_model, with_fixed_effort
from core.schemas import ModelConfig

DEEPSEEK = "openai/deepseek-v4.1-flash-1017"


@pytest.fixture
def table(monkeypatch):
    entries: dict[str, dict] = {}
    monkeypatch.setattr(model_mode, "_match_models_json", entries.get)
    return entries


def test_order_is_anima_model_then_models_json_then_anima_default(table):
    cfg = ModelConfig(model=DEEPSEEK, thinking_effort="medium")
    assert effort_for_model(cfg) == "medium"
    table[DEEPSEEK] = {"reasoning_effort": "high"}
    assert effort_for_model(cfg) == "high"
    cfg = cfg.model_copy(update={"model_thinking_efforts": {DEEPSEEK: "low"}})
    assert effort_for_model(cfg) == "low"


def test_exact_name_beats_pattern_and_other_models_are_untouched(table):
    cfg = ModelConfig(
        model=DEEPSEEK,
        thinking_effort="medium",
        model_thinking_efforts={"openai/*": "low", "openai/deepseek-*": "high", DEEPSEEK: "max"},
    )
    assert effort_for_model(cfg) == "max"
    assert effort_for_model(cfg.model_copy(update={"model": "openai/deepseek-x"})) == "high"
    assert effort_for_model(cfg.model_copy(update={"model": "codex/gpt-6.3-astra"})) == "medium"


def test_fixed_voice_effort_beats_model_settings(table):
    table[DEEPSEEK] = {"reasoning_effort": "high"}
    cfg = ModelConfig(model=DEEPSEEK, model_thinking_efforts={DEEPSEEK: "max"})
    assert effort_for_model(with_fixed_effort(cfg, "low")) == "low"


def test_deepseek_request_uses_model_effort(table, tmp_path: Path, monkeypatch):
    from core.execution.engines.litellm._litellm_context import ContextMixin

    monkeypatch.setattr(ContextMixin, "_thinking_format", lambda self: "deepseek")
    table[DEEPSEEK] = {"reasoning_effort": "high"}
    executor = ContextMixin()
    executor._model_config = ModelConfig(model=DEEPSEEK, thinking_effort="medium")
    kwargs: dict = {}
    executor._apply_deepseek_thinking(kwargs, True)
    assert kwargs["extra_body"]["reasoning_effort"] == "high"


def test_grok_gets_effort_only_when_set_for_the_model(table, tmp_path: Path, monkeypatch):
    from core.execution.engines.grok import executor as grok

    monkeypatch.setattr(grok, "_find_grok_binary", lambda: "grok")
    engine = object.__new__(grok.GrokCLIExecutor)
    engine._model_config = ModelConfig(model="grok/grok-4.7", thinking_effort="medium")
    assert "--reasoning-effort" not in engine._build_command()
    engine._model_config = engine._model_config.model_copy(update={"model_thinking_efforts": {"grok/*": "low"}})
    command = engine._build_command()
    assert command[-3:] == ["--reasoning-effort", "low", "stdio"]


def test_cli_sets_and_clears_one_model(tmp_path: Path, monkeypatch):
    from cli.commands.anima_mgmt import cmd_anima_set_effort

    monkeypatch.setattr("core.paths.get_data_dir", lambda: tmp_path)
    status = tmp_path / "animas" / "aoi" / "status.json"
    status.parent.mkdir(parents=True)
    status.write_text(json.dumps({"model": "codex/x", "thinking_effort": "medium"}))

    def run(effort=None, clear=False, model=DEEPSEEK):
        cmd_anima_set_effort(argparse.Namespace(anima="aoi", model=model, effort=effort, clear=clear))
        return json.loads(status.read_text())

    run("low", model="codex/x")
    assert run("high") == {
        "model": "codex/x",
        "thinking_effort": "medium",
        "model_thinking_efforts": {"codex/x": "low", DEEPSEEK: "high"},
    }
    assert run(clear=True)["model_thinking_efforts"] == {"codex/x": "low"}
    with pytest.raises(SystemExit):
        run("hihg")


def test_cli_goes_through_a_running_server(tmp_path: Path, monkeypatch, capsys):
    from unittest.mock import MagicMock

    from cli.commands import anima_mgmt

    monkeypatch.setattr("core.paths.get_data_dir", lambda: tmp_path)
    status = tmp_path / "animas" / "aoi" / "status.json"
    status.parent.mkdir(parents=True)
    status.write_text("{}")
    (tmp_path / "server.pid").write_text("1")
    gateway = MagicMock()
    gateway.return_value.json.return_value = {"model_thinking_efforts": {DEEPSEEK: "high"}}
    monkeypatch.setattr(anima_mgmt, "gateway_request", gateway)

    anima_mgmt.cmd_anima_set_effort(argparse.Namespace(anima="aoi", model=DEEPSEEK, effort="high", clear=False))

    assert gateway.call_args.args[1:] == ("PUT", "/api/animas/aoi/model-effort")
    assert gateway.call_args.kwargs["json"] == {"model": DEEPSEEK, "effort": "high"}
    assert status.read_text() == "{}"
    assert "high" in capsys.readouterr().out
