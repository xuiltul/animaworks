from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from core.memory.priming.channel_a import channel_a_sender_profile
from core.memory.priming.channel_e import channel_e_pending_tasks
from core.prompt.org_context import _build_org_context, _discover_other_animas


def _write_permissions(anima_dir: Path, denied: list[Path]) -> None:
    anima_dir.mkdir(parents=True, exist_ok=True)
    (anima_dir / "permissions.json").write_text(
        json.dumps({"version": 1, "file_roots_denied": [str(path) for path in denied]}),
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_channel_a_omits_denied_sender_profile_symlink(tmp_path: Path) -> None:
    anima_dir = tmp_path / "animas" / "agent"
    shared = tmp_path / "shared"
    denied = tmp_path / "private"
    denied.mkdir()
    secret = denied / "profile.md"
    secret.write_text("DENIED PROFILE CANARY", encoding="utf-8")
    profile_dir = shared / "users" / "alice"
    profile_dir.mkdir(parents=True)
    (profile_dir / "index.md").symlink_to(secret)
    _write_permissions(anima_dir, [denied])

    with patch("core.paths.get_shared_dir", return_value=shared):
        result = await channel_a_sender_profile(anima_dir, "alice")

    assert result == ""


async def test_channel_e_omits_denied_task_result(tmp_path: Path) -> None:
    anima_dir = tmp_path / "animas" / "agent"
    result_dir = anima_dir / "state" / "task_results"
    result_dir.mkdir(parents=True)
    denied_result = result_dir / "secret.md"
    denied_result.write_text("DENIED TASK RESULT CANARY", encoding="utf-8")
    _write_permissions(anima_dir, [denied_result])

    result = await channel_e_pending_tasks(anima_dir)

    assert "DENIED TASK RESULT CANARY" not in result
    assert "secret.md" not in result


def test_org_context_omits_denied_anima_tree_and_status(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    current = data_dir / "animas" / "agent"
    peer = data_dir / "animas" / "secret-peer"
    for path in (current, peer):
        path.mkdir(parents=True)
        (path / "IDENTITY.md").write_text("identity", encoding="utf-8")
    (current / "status.json").write_text('{"supervisor": null, "role": "main"}', encoding="utf-8")
    (peer / "status.json").write_text(
        '{"supervisor": "agent", "speciality": "DENIED STATUS CANARY"}',
        encoding="utf-8",
    )
    _write_permissions(current, [peer])

    config = SimpleNamespace(animas={})
    with (
        patch("core.prompt.org_context.get_data_dir", return_value=data_dir),
        patch("core.config.load_config", return_value=config),
        patch(
            "core.prompt.org_context.load_prompt",
            side_effect=lambda _name, **kwargs: str(kwargs.get("tree_text", kwargs)),
        ),
        patch("core.prompt.org_context._load_fallback_strings", return_value={}),
    ):
        assert _discover_other_animas(current) == []
        result = _build_org_context("agent", ["secret-peer"])

    assert "secret-peer" not in result
    assert "DENIED STATUS CANARY" not in result
