# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for S-mode memory encoding gap fixes.

Validates three fixes that close the memory encoding gap for S-mode
(Claude Agent SDK) Animas:

Fix 1: S mode now saves conversation turns (``if mode != "s":`` guards removed)
Fix 3: activity_log is collected as consolidation input
"""

from __future__ import annotations

import inspect
from pathlib import Path

from core.memory.conversation.memory import ConversationMemory, ToolRecord

# =====================================================================
# =====================================================================


class TestSModeAppendTurn:
    """Verify that S-mode Animas persist conversation turns."""

    def test_s_mode_append_turn_direct(self, data_dir: Path, make_anima) -> None:
        """S-mode conversation memory saves human + assistant turns with tool_records."""
        anima_dir = make_anima(name="test-s", model="claude-sonnet-4-6")
        from core.schemas import ModelConfig

        model_config = ModelConfig(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            credential="anthropic",
        )
        conv = ConversationMemory(anima_dir, model_config)

        # Append human turn
        conv.append_turn("human", "S-mode test message")
        # Append assistant turn with tool records
        conv.append_turn(
            "assistant",
            "Here is my response with tool usage.",
            tool_records=[
                ToolRecord(
                    tool_name="Read",
                    tool_id="t1",
                    input_summary="file.py",
                    result_summary="contents of file.py",
                ),
                ToolRecord(
                    tool_name="Write",
                    tool_id="t2",
                    input_summary="output.py",
                    result_summary="file written successfully",
                    is_error=False,
                ),
            ],
        )
        conv.save()

        # Reload from disk
        conv2 = ConversationMemory(anima_dir, model_config)
        state = conv2.load()

        assert len(state.turns) == 2

        # Verify human turn
        human_turn = state.turns[0]
        assert human_turn.role == "human"
        assert human_turn.content == "S-mode test message"

        # Verify assistant turn
        assistant_turn = state.turns[1]
        assert assistant_turn.role == "assistant"
        assert "tool usage" in assistant_turn.content
        assert len(assistant_turn.tool_records) == 2
        assert assistant_turn.tool_records[0].tool_name == "Read"
        assert assistant_turn.tool_records[0].tool_id == "t1"
        assert assistant_turn.tool_records[1].tool_name == "Write"

    def test_s_mode_no_more_guard(self) -> None:
        """Verify that the ``if mode != "s":`` guards have been removed from anima.py.

        This is a meta-test ensuring the guards that previously prevented
        S-mode from saving conversation turns are no longer present in
        the source code.
        """
        import core.anima.digital_anima as anima_module

        source = inspect.getsource(anima_module)

        # The old guard patterns that should no longer exist
        assert 'if mode != "s":' not in source, (
            "Found 'if mode != \"s\":' guard in core/anima/digital_anima.py -- "
            "this should have been removed to allow S-mode memory encoding"
        )
        assert "if mode != 's':" not in source, (
            "Found \"if mode != 's':\" guard in core/anima/digital_anima.py -- "
            "this should have been removed to allow S-mode memory encoding"
        )

    def test_s_mode_process_message_saves_turns(
        self,
        data_dir: Path,
        make_anima,
    ) -> None:
        """Verify process_message code path saves turns for S-mode.

        Inspects the process_message method source to confirm that
        append_turn calls are not guarded by mode checks.
        """
        import core.anima.digital_anima as anima_module

        wrapper_source = inspect.getsource(anima_module.DigitalAnima.process_message)
        stream_source = inspect.getsource(anima_module.DigitalAnima.process_message_stream)

        # process_message drains the stream (18b30d5c); StateWriter owns persistence (169aca61).
        assert "process_message_stream" in wrapper_source
        assert "append_turn" in stream_source, "process_message_stream should append turns"
        assert "_persist_conversation" in stream_source, "process_message_stream should persist turns"

    def test_s_mode_streaming_saves_turns(self) -> None:
        """Verify process_message_stream code path saves turns for S-mode."""
        import core.anima.digital_anima as anima_module

        source = inspect.getsource(anima_module.DigitalAnima.process_message_stream)

        # Must contain append_turn calls
        assert "append_turn" in source, "process_message_stream should call append_turn"


# =====================================================================
# Fix 3: activity_log as consolidation input
# =====================================================================


def test_consolidation_uses_2phase_pipeline() -> None:
    """Verify daily consolidation uses Phase A + Phase B pipeline."""
    import core.anima.digital_anima as anima_module
    import core.anima.lifecycle as lifecycle_module

    source = inspect.getsource(
        anima_module.DigitalAnima._run_daily_consolidation,
    )
    assert "_run_daily_episode_summaries" in source, (
        "_run_daily_consolidation should delegate Phase A to _run_daily_episode_summaries"
    )

    phase_a_source = inspect.getsource(
        anima_module.DigitalAnima._run_daily_episode_summaries,
    )
    # Checkpoint-aware collection replaced direct chunk collection (4ea286fc).
    assert "collect_pending_activity_chunks" in phase_a_source
    from core.memory.maintenance.consolidation import ConsolidationEngine

    collector_source = inspect.getsource(ConsolidationEngine.collect_pending_activity_chunks)
    assert "collect_activity_chunks" in collector_source, "Pending collection should use activity chunks"
    assert "_complete_episode_prompt" in phase_a_source, (
        "Phase A episode extraction should complete prompts via _complete_episode_prompt"
    )
    assert "one_shot_completion" in inspect.getsource(lifecycle_module._complete_episode_prompt), (
        "Phase A should use one_shot_completion (no tool loop)"
    )
