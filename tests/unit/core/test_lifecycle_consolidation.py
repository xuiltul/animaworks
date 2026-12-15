from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.


"""Integration tests for lifecycle consolidation setup."""

from pathlib import Path
from unittest.mock import patch

import pytest


class TestLifecycleConsolidationIntegration:
    """Test lifecycle consolidation setup."""

    @pytest.mark.asyncio
    async def test_system_crons_registered_on_supervisor(self, tmp_path: Path):
        """System-wide crons are registered by ProcessSupervisor."""
        from apscheduler.schedulers.asyncio import AsyncIOScheduler

        from core.time_utils import get_app_timezone
        from server.supervisor.manager import ProcessSupervisor

        supervisor = ProcessSupervisor(
            animas_dir=tmp_path / "animas",
            shared_dir=tmp_path / "shared",
            run_dir=tmp_path / "run",
        )
        supervisor.scheduler = AsyncIOScheduler(timezone=get_app_timezone())
        from core.config.models import AnimaWorksConfig

        config = AnimaWorksConfig.model_validate({"consolidation": {"daily_enabled": True, "weekly_enabled": True}})
        with patch("core.config.load_config", return_value=config):
            supervisor._setup_system_crons()

        jobs = supervisor.scheduler.get_jobs()
        job_ids = [job.id for job in jobs]

        assert "system_daily_consolidation" not in job_ids
        assert "system_weekly_integration" not in job_ids
        assert "system_housekeeping" in job_ids
        assert "system_activity_schedule" in job_ids
