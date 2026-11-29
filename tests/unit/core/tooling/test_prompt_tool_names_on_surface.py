"""Every AnimaWorks tool a prompt names is one the model can call.

A prompt that names a built-in tool missing from every
``resolve_tool_surface`` result points the model at a tool it does not have
(``backlog_task`` was named by behavior_rules and the heartbeat reminders
while no surface listed it).
"""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from core.i18n import _STRINGS
from core.tooling.handler import ToolHandler
from core.tooling.policy.surface import ToolSurfaceContext, resolve_tool_surface

_ROOT = Path(__file__).resolve().parents[4]
_TEMPLATES = _ROOT / "templates"
_LOCALES = ("ja", "en", "ko", "zh")
_MODES = ("S", "C", "D", "G", "X", "Y", "A")
_TRIGGERS = (
    "",
    "chat",
    "message:web",
    "inbox:peer",
    "heartbeat",
    "cron:daily",
    "task:abc",
    "background",
    "consolidation:daily",
)
_FULL_CONTEXT = ToolSurfaceContext(
    has_subordinates=True,
    has_newstaff_skill=True,
    include_notification_tools=True,
)

# (tool, path under templates/<locale>/) pairs that another PR rewrites.
# org_context_toplevel.md line 11 is reworded by the template-wording PR.
_PENDING_REWRITE: frozenset[tuple[str, str]] = frozenset(
    {("backlog_task", "prompts/builder/org_context_toplevel.md")},
)


@pytest.fixture(scope="module")
def builtin_tool_names(tmp_path_factory: pytest.TempPathFactory) -> frozenset[str]:
    anima_dir = tmp_path_factory.mktemp("animas") / "probe"
    anima_dir.mkdir()
    (anima_dir / "permissions.md").write_text("", encoding="utf-8")
    memory = MagicMock()
    memory.read_permissions.return_value = ""
    handler = ToolHandler(anima_dir=anima_dir, memory=memory, messenger=None, tool_registry=[])
    return frozenset(handler._dispatch)


@pytest.fixture(scope="module")
def surface_union() -> frozenset[str]:
    names: set[str] = set()
    for mode in _MODES:
        for trigger in _TRIGGERS:
            names.update(resolve_tool_surface(_FULL_CONTEXT, trigger, mode))
    return frozenset(names)


def _named_tools(text: str, candidates: frozenset[str]) -> set[str]:
    return {name for name in candidates if re.search(rf"(?<![\w/.-]){re.escape(name)}(?!\w)", text)}


def test_prompt_templates_name_only_surface_tools(
    builtin_tool_names: frozenset[str], surface_union: frozenset[str]
) -> None:
    off_surface = builtin_tool_names - surface_union
    problems: list[str] = []
    for locale in _LOCALES:
        prompts_dir = _TEMPLATES / locale / "prompts"
        for path in sorted(prompts_dir.rglob("*.md")):
            rel = path.relative_to(_TEMPLATES / locale).as_posix()
            for name in sorted(_named_tools(path.read_text(encoding="utf-8"), off_surface)):
                if (name, rel) not in _PENDING_REWRITE:
                    problems.append(f"{locale}/{rel}: {name}")
    assert not problems, "prompts name tools that no surface exposes:\n" + "\n".join(problems)


@pytest.mark.parametrize("key", ["reminder.hb_time_limit", "reminder.hb_hard_timeout_recovery"])
def test_heartbeat_reminders_name_heartbeat_tools(key: str, builtin_tool_names: frozenset[str]) -> None:
    heartbeat_tools: set[str] = set()
    for mode in _MODES:
        heartbeat_tools.update(resolve_tool_surface(_FULL_CONTEXT, "heartbeat", mode))
    for locale, text in _STRINGS[key].items():
        named = _named_tools(text, builtin_tool_names)
        assert named, f"{key}[{locale}] names no tool"
        missing = named - heartbeat_tools
        assert not missing, f"{key}[{locale}] names tools missing from heartbeat: {sorted(missing)}"
        assert "[REFLECTION]" not in text


def test_backlog_task_is_not_named_in_reminders() -> None:
    for key, entry in _STRINGS.items():
        if key.startswith("reminder."):
            for locale, text in entry.items():
                assert "backlog_task" not in text, f"{key}[{locale}]"
