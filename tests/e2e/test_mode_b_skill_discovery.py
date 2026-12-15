from __future__ import annotations

import pytest

from tests.helpers.mocks import make_litellm_response, patch_litellm


@pytest.mark.timeout(20)
async def test_mode_a_discovers_skills_without_injecting_catalog(make_agent_core, monkeypatch):
    agent = make_agent_core(name="a-ranked-skills", model="ollama/gemma3:27b", execution_mode="autonomous")

    def write_skill(name: str, description: str, extra: str = "") -> None:
        path = agent.anima_dir / "skills" / name / "SKILL.md"
        path.parent.mkdir(parents=True)
        path.write_text(
            f"---\nname: {name}\ndescription: {description}\n{extra}---\n# Fixture\nRead synthetic evidence."
        )

    for index in range(30):
        write_skill(f"aaa-filler-{index:02}", "Unrelated gardening notes.")
    write_skill(
        "zzz-release-audit", "Verify quasar release manifest.", "trigger_phrases: [verify quasar release manifest]\n"
    )
    write_skill(
        "zzz-blocked-audit",
        "Verify quasar release manifest.",
        "trust_level: blocked\ntrigger_phrases: [verify quasar release manifest]\n",
    )
    with patch_litellm(make_litellm_response(content="Synthetic response.")) as mock_call:
        await agent.run_cycle("Please verify quasar release manifest.")

    messages = mock_call.await_args.kwargs["messages"]
    captured = [message["content"] for message in messages if message.get("role") == "system"]
    assert captured
    assert "skill_catalog" not in captured[0]
    assert "skills/" in captured[0]
    assert "rg" in captured[0] and "read_memory_file" in captured[0]
    assert "zzz-release-audit" not in captured[0]
    assert "zzz-blocked-audit" not in captured[0]
