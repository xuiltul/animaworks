"""E2E tests for IPC streaming residual issues.

Problem A: setting_sources=[] prevents CLI hook loading
"""
# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

# ── Problem A: setting_sources verified in source ──────────────────


class TestSettingSourcesE2E:
    """E2E: Verify setting_sources=[] is present in actual code."""

    def test_both_methods_have_setting_sources(self):
        """_build_sdk_options() (used by execute and execute_streaming) must set setting_sources=[]."""
        import inspect

        from core.execution.engines.claude.executor import AgentSDKExecutor

        # Options construction is centralized in _build_sdk_options()
        options_src = inspect.getsource(AgentSDKExecutor._build_sdk_options)
        assert "setting_sources=[]" in options_src, "_build_sdk_options() missing setting_sources=[]"

        # execute() now aggregates execute_streaming() (2c9ae785).
        execute_src = inspect.getsource(AgentSDKExecutor.execute)
        streaming_src = inspect.getsource(AgentSDKExecutor.execute_streaming)
        assert "execute_streaming" in execute_src, "execute() must delegate to execute_streaming()"
        assert "_build_sdk_options" in streaming_src, "execute_streaming() must call _build_sdk_options()"
