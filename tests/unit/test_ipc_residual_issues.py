"""Tests for IPC streaming residual issues — setting_sources and vector clients.

Problem A: ClaudeAgentOptions.setting_sources=[] disables CLI hook loading
Problem B: get_vector_store(anima_name) selects per-anima remote clients
"""
# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

# ── Problem A: setting_sources=[] ──────────────────────────────────


class TestSettingSourcesDisabled:
    """Verify ClaudeAgentOptions receives setting_sources=[] to block CLI hooks."""

    def test_execute_passes_empty_setting_sources(self):
        """_build_sdk_options() should include setting_sources=[] for ClaudeAgentOptions."""
        import inspect

        from core.execution.engines.claude.executor import AgentSDKExecutor

        # Options construction is extracted to _build_sdk_options()
        source = inspect.getsource(AgentSDKExecutor._build_sdk_options)
        assert "setting_sources=[]" in source, "_build_sdk_options() must pass setting_sources=[] to ClaudeAgentOptions"

    def test_execute_aggregates_streaming_path(self):
        """execute() delegates SDK setup to the streaming implementation."""
        import inspect

        from core.execution.engines.claude.executor import AgentSDKExecutor

        exec_source = inspect.getsource(AgentSDKExecutor.execute)
        stream_source = inspect.getsource(AgentSDKExecutor.execute_streaming)
        assert "self.execute_streaming(" in exec_source
        assert "_build_sdk_options" in stream_source, "execute_streaming() must call _build_sdk_options()"
