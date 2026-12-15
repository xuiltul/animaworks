"""
System scheduler mixin for ProcessSupervisor.
"""

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta
from pathlib import Path

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from core.anima.workspace_files import IDENTITY_FILE
from core.platform.tasks import spawn
from core.time_utils import get_app_timezone, now_local
from server.supervisor._manager_protocols import _SchedulerMixinHost

logger = logging.getLogger(__name__)

# ── Marker helpers ──────────────────────────────────────────────────
_MARKER_DIR_NAME = "run"


def _marker_dir(data_dir: Path) -> Path:
    d = data_dir / _MARKER_DIR_NAME
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read_marker(marker_path: Path) -> datetime | None:
    """Read an ISO-8601 timestamp from a marker file."""
    try:
        raw = marker_path.read_text().strip()
        return datetime.fromisoformat(raw)
    except Exception:
        return None


def _write_marker(marker_path: Path, ts: datetime | None = None) -> None:
    ts = ts or now_local()
    marker_path.write_text(ts.isoformat())


async def _mark_job_done(data_dir: Path, marker_name: str) -> None:
    """Record a job's completion time without touching the disk on the loop."""

    def _write() -> None:
        _write_marker(_marker_dir(data_dir) / marker_name)

    await asyncio.to_thread(_write)


class SchedulerMixin:
    """System-level cron scheduler for maintenance and activity scheduling."""

    def _start_system_scheduler(self: _SchedulerMixinHost) -> None:
        """Start the system-level scheduler for maintenance."""
        try:
            self.scheduler = AsyncIOScheduler(timezone=get_app_timezone())
            self._setup_system_crons()
            self.scheduler.start()
            self._scheduler_running = True
            logger.info("System scheduler started")
            spawn(self._apply_activity_schedule_tick(), name="scheduler-activity-level-startup")
            spawn(self._catchup_missed_jobs(), name="scheduler-catchup-missed-jobs")
        except Exception:
            logger.exception("Failed to start system scheduler")
            self.scheduler = None
            self._scheduler_running = False

    def _setup_system_crons(self: _SchedulerMixinHost) -> None:
        """Register system-wide cron jobs for maintenance."""
        if not self.scheduler:
            return

        # Activity log rotation
        try:
            from core.config.models import ActivityLogConfig

            activity_cfg: ActivityLogConfig | None = None
            try:
                from core.config import load_config as _load_cfg

                _al = getattr(_load_cfg(), "activity_log", None)
                if isinstance(_al, ActivityLogConfig):
                    activity_cfg = _al
            except Exception:
                logger.debug("Config load failed for activity_log rotation schedule", exc_info=True)

            if activity_cfg is None:
                activity_cfg = ActivityLogConfig()

            if activity_cfg.rotation_enabled:
                r_hour, r_minute = (int(x) for x in activity_cfg.rotation_time.split(":"))
                self.scheduler.add_job(
                    self._run_activity_log_rotation,
                    CronTrigger(hour=r_hour, minute=r_minute),
                    id="system_activity_log_rotation",
                    name="System: Activity Log Rotation",
                    replace_existing=True,
                    misfire_grace_time=600,
                )
                logger.info("System cron: Activity log rotation at %s", activity_cfg.rotation_time)
        except Exception:
            logger.debug("Activity log rotation schedule setup failed", exc_info=True)

        # Housekeeping
        try:
            from core.config.models import HousekeepingConfig

            hk_cfg: HousekeepingConfig | None = None
            try:
                from core.config import load_config as _load_hk

                _hk = getattr(_load_hk(), "housekeeping", None)
                if isinstance(_hk, HousekeepingConfig):
                    hk_cfg = _hk
            except Exception:
                logger.debug("Config load failed for housekeeping schedule", exc_info=True)

            if hk_cfg is None:
                hk_cfg = HousekeepingConfig()

            try:
                if hk_cfg.enabled:
                    hk_hour, hk_minute = (int(x) for x in hk_cfg.run_time.split(":"))
                    self.scheduler.add_job(
                        self._run_housekeeping,
                        CronTrigger(hour=hk_hour, minute=hk_minute),
                        id="system_housekeeping",
                        name="System: Housekeeping",
                        replace_existing=True,
                        misfire_grace_time=600,
                    )
                    logger.info("System cron: Housekeeping at %s", hk_cfg.run_time)
            except Exception:
                logger.debug("Daily housekeeping schedule setup failed", exc_info=True)

            try:
                if hk_cfg.workspace_sweep_enabled:
                    self.scheduler.add_job(
                        self._run_workspace_sweep,
                        CronTrigger(minute=0),
                        id="system_workspace_sweep",
                        name="System: Workspace Sweep",
                        replace_existing=True,
                        misfire_grace_time=600,
                    )
                    logger.info("System cron: Workspace sweep every hour")
            except Exception:
                logger.debug("Workspace sweep schedule setup failed", exc_info=True)
        except Exception:
            logger.debug("Housekeeping schedule setup failed", exc_info=True)

        # Weekly initiative evaluation (signals from outside the anima)
        try:
            from core.config import load_config as _load_eval_cfg

            hb_cfg = _load_eval_cfg().heartbeat
            if hb_cfg.initiative_evaluation_enabled:
                parts = hb_cfg.initiative_evaluation_time.split(":")
                eval_dow = parts[0] if len(parts) == 3 else "thu"
                eval_hour, eval_minute = int(parts[-2]), int(parts[-1])
                self.scheduler.add_job(
                    self._run_initiative_evaluation,
                    CronTrigger(day_of_week=eval_dow, hour=eval_hour, minute=eval_minute),
                    id="system_initiative_evaluation",
                    name="System: Initiative Evaluation",
                    replace_existing=True,
                    misfire_grace_time=3600,
                )
                logger.info("System cron: Initiative evaluation on %s at %02d:%02d", eval_dow, eval_hour, eval_minute)
        except Exception:
            logger.debug("Initiative evaluation schedule setup failed", exc_info=True)

        self.scheduler.add_job(
            self._apply_activity_schedule_tick,
            CronTrigger(minute="*"),
            id="system_activity_schedule",
            name="System: Activity Schedule",
            replace_existing=True,
            misfire_grace_time=120,
            max_instances=1,
        )
        logger.info("System cron: Activity schedule every minute")

    async def _run_initiative_evaluation(self: _SchedulerMixinHost) -> None:
        """Set initiative evaluations from GitHub and silence; never from the anima itself."""
        from core.anima.initiatives import evaluate_initiatives

        for anima_name, anima_dir in self._iter_enabled_animas():
            try:
                counts = await asyncio.to_thread(evaluate_initiatives, anima_dir)
            except Exception:
                logger.exception("Initiative evaluation failed for anima=%s", anima_name)
                continue
            logger.info("Initiative evaluation for %s: %s", anima_name, counts)

    async def _apply_activity_schedule_tick(self: _SchedulerMixinHost) -> None:
        """Apply the active activity-schedule slot once from the root process."""
        from server.supervisor.activity_schedule import apply_activity_schedule

        try:
            update = await asyncio.to_thread(apply_activity_schedule)
        except Exception:
            logger.exception("Root activity schedule application failed")
            return
        if not update.activity_level_changed:
            return

        logger.info("Activity schedule changed global level to %d%%", update.config.activity_level)
        for name in list(self.processes):
            handle = self.processes.get(name)
            if handle is None:
                continue
            try:
                response = await handle.send_request("reschedule_heartbeat", {}, timeout=10.0)
                if response.error:
                    raise RuntimeError(str(response.error))
            except Exception:
                logger.warning("Failed to send reschedule_heartbeat to %s after activity schedule change", name)

    def _iter_enabled_animas(self: _SchedulerMixinHost) -> list[tuple[str, Path]]:
        """Return (anima_name, anima_dir) for all initialized and enabled animas.

        Scans ``self.animas_dir`` on disk so that stopped / crashed animas are
        still included.  Matches the guard pattern used by ``_reconcile()``.
        """
        if not self.animas_dir.exists():
            return []

        targets: list[tuple[str, Path]] = []
        for anima_dir in sorted(self.animas_dir.iterdir()):
            if not anima_dir.is_dir():
                continue
            if not (anima_dir / IDENTITY_FILE).exists():
                continue
            if not (anima_dir / "status.json").exists():
                continue
            if not self.read_anima_enabled(anima_dir):
                continue
            targets.append((anima_dir.name, anima_dir))
        return targets

    def _get_data_dir(self: _SchedulerMixinHost) -> Path:
        """Return the runtime data directory (``~/.animaworks`` or override)."""
        return self.animas_dir.parent

    async def _run_activity_log_rotation(self: _SchedulerMixinHost) -> None:
        """Run activity log rotation for all animas."""
        logger.info("Starting system-wide activity log rotation")

        try:
            from core.config import load_config

            activity_cfg = getattr(load_config(), "activity_log", None)
        except Exception:
            logger.debug("Config load failed for activity log rotation", exc_info=True)
            activity_cfg = None

        from core.config.models import ActivityLogConfig

        defaults = ActivityLogConfig()
        mode = (
            getattr(activity_cfg, "rotation_mode", defaults.rotation_mode) if activity_cfg else defaults.rotation_mode
        )
        max_size_mb = (
            getattr(activity_cfg, "max_size_mb", defaults.max_size_mb) if activity_cfg else defaults.max_size_mb
        )
        max_age_days = (
            getattr(activity_cfg, "max_age_days", defaults.max_age_days) if activity_cfg else defaults.max_age_days
        )
        max_file_size_mb = (
            getattr(activity_cfg, "max_file_size_mb", defaults.max_file_size_mb)
            if activity_cfg
            else defaults.max_file_size_mb
        )

        try:
            from core.activity.logger import ActivityLogger

            results = await asyncio.to_thread(
                ActivityLogger.rotate_all,
                self.animas_dir,
                mode=mode,
                max_size_mb=max_size_mb,
                max_age_days=max_age_days,
                max_file_size_mb=max_file_size_mb,
            )
            if results:
                total_freed = sum(r.get("freed_bytes", 0) for r in results.values())
                total_deleted = sum(r.get("deleted_files", 0) for r in results.values())
                total_bloated = sum(r.get("bloated_rotated_files", 0) for r in results.values())
                logger.info(
                    "Activity log rotation complete: %d animas, %d files deleted, "
                    "%d bloated files rotated, %d bytes freed",
                    len(results),
                    total_deleted,
                    total_bloated,
                    total_freed,
                )
            else:
                logger.info("Activity log rotation: no files needed rotation")
        except Exception:
            logger.exception("Activity log rotation failed")

    def _get_housekeeping_lock(self: _SchedulerMixinHost) -> asyncio.Lock:
        """Return the lazily-created lock guarding housekeeping runs.

        Created on first use so the mixin needs no ``__init__``. Safe under
        asyncio's single-threaded model — there is no await between the
        ``getattr`` check and the assignment.
        """
        lock = getattr(self, "_housekeeping_lock_obj", None)
        if lock is None:
            lock = asyncio.Lock()
            self._housekeeping_lock_obj = lock
        return lock

    async def _run_housekeeping(self: _SchedulerMixinHost) -> None:
        """Run unified housekeeping, guarded against concurrent invocation.

        Both the cron schedule (:222) and the startup catch-up (:1000)
        invoke this; the lock makes the second caller skip rather than run
        cleanup a second time in parallel.
        """
        lock = self._get_housekeeping_lock()
        if lock.locked():
            logger.info("Housekeeping already running; skipping duplicate invocation")
            return
        async with lock:
            await self._run_housekeeping_impl()

    async def _run_workspace_sweep(self: _SchedulerMixinHost) -> None:
        """Run the three frequent workspace cleanup rules under the shared lock."""
        lock = self._get_housekeeping_lock()
        if lock.locked():
            logger.info("Housekeeping already running; skipping workspace sweep")
            return
        async with lock:
            await self._run_housekeeping_impl(
                only={"codex_sessions", "anima_scratch", "shared_worktrees"},
                mark_complete=False,
            )

    async def _run_housekeeping_impl(
        self: _SchedulerMixinHost,
        *,
        only: set[str] | None = None,
        mark_complete: bool = True,
    ) -> None:
        """Run unified housekeeping, optionally restricted to named cleanup rules."""
        logger.info("Starting system-wide housekeeping" if only is None else "Starting workspace sweep")

        try:
            from core.config import load_config
            from core.config.models import HousekeepingConfig, InboxConfig

            cfg = load_config()
            hk_cfg = getattr(cfg, "housekeeping", None)
            if not isinstance(hk_cfg, HousekeepingConfig):
                hk_cfg = HousekeepingConfig()
            inbox_cfg = getattr(cfg, "inbox", None)
            if not isinstance(inbox_cfg, InboxConfig):
                inbox_cfg = InboxConfig()
        except Exception:
            logger.debug("Config load failed for housekeeping", exc_info=True)
            from core.config.models import HousekeepingConfig, InboxConfig

            hk_cfg = HousekeepingConfig()
            inbox_cfg = InboxConfig()

        try:
            from core.memory.maintenance.housekeeping import run_housekeeping

            results = await run_housekeeping(
                self._get_data_dir(),
                housekeeping=hk_cfg,
                inbox=inbox_cfg,
                only=only,
            )
            logger.info("Housekeeping complete: %s", results)
        except Exception:
            logger.exception("Housekeeping failed")

        if mark_complete:
            await _mark_job_done(self._get_data_dir(), "last_housekeeping")

    # ── Catch-up for missed scheduled jobs ──────────────────────────

    _CATCHUP_DELAY_SEC = 90

    async def _catchup_missed_jobs(self: _SchedulerMixinHost) -> None:
        """Run after scheduler start to execute any jobs missed while offline.

        Uses marker files in ``~/.animaworks/run/`` to track the last
        successful execution of each scheduled job.  If the expected interval
        has elapsed since the last marker, the job is scheduled for immediate
        (delayed by ``_CATCHUP_DELAY_SEC`` to let all Anima processes boot).
        """
        await asyncio.sleep(self._CATCHUP_DELAY_SEC)

        now = now_local()
        mdir = _marker_dir(self._get_data_dir())

        # Housekeeping catch-up
        last = _read_marker(mdir / "last_housekeeping")
        if last is None or (now - last) > timedelta(hours=36):
            logger.info(
                "Catch-up: housekeeping missed (last=%s), running now",
                last,
            )
            await self._run_housekeeping()
