"""Durable execution records; the single source of truth for the TaskBoard.

One task owns its complete input. Attempts carry fenced execution identities;
JSONL and pending files are import/export formats, never a second authority.
TaskBoard views read this store directly instead of layering presentation
metadata on top.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from core.platform.env import get_env
from core.schemas import TaskEntry
from core.tasks.waiting import github_wait_key
from core.time_utils import now_iso

logger = logging.getLogger(__name__)

_TERMINAL_STATUSES = frozenset({"done", "cancelled"})


_attempt_identity: ContextVar[dict[str, str] | None] = ContextVar("task_attempt_identity", default=None)


def current_attempt_identity() -> dict[str, str] | None:
    value = _attempt_identity.get()
    if value is not None:
        return value
    raw = get_env("ANIMAWORKS_TASK_IDENTITY", "")
    if not raw:
        return None
    value = json.loads(raw)
    if not isinstance(value, dict) or any(
        not isinstance(value.get(key), str) or not value[key] for key in ("anima", "task_id", "token")
    ):
        raise ValueError("Invalid task execution identity")
    return value


@contextmanager
def attempt_scope(identity: dict[str, str] | None) -> Iterator[None]:
    token = _attempt_identity.set(identity)
    try:
        yield
    finally:
        _attempt_identity.reset(token)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    anima TEXT NOT NULL,
    task_id TEXT NOT NULL,
    entry_json TEXT NOT NULL,
    input_json TEXT,
    ready INTEGER NOT NULL DEFAULT 0 CHECK(ready IN (0,1)),
    current_attempt TEXT,
    archived INTEGER NOT NULL DEFAULT 0 CHECK(archived IN (0,1)),
    PRIMARY KEY(anima, task_id)
);
CREATE TABLE IF NOT EXISTS task_attempts (
    token TEXT PRIMARY KEY,
    anima TEXT NOT NULL,
    task_id TEXT NOT NULL,
    number INTEGER NOT NULL,
    identity_json TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    stop_kind TEXT,
    result_ref TEXT,
    UNIQUE(anima, task_id, number)
);
CREATE INDEX IF NOT EXISTS task_attempts_active ON task_attempts(anima, ended_at);
CREATE TABLE IF NOT EXISTS task_aliases (
    viewer TEXT NOT NULL,
    alias TEXT NOT NULL,
    anima TEXT NOT NULL,
    task_id TEXT NOT NULL,
    PRIMARY KEY(viewer, alias)
);
CREATE TABLE IF NOT EXISTS task_imports (
    anima TEXT PRIMARY KEY,
    imported_at TEXT NOT NULL,
    source_path TEXT NOT NULL,
    report_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS task_wakeups (
    anima TEXT NOT NULL,
    task_id TEXT NOT NULL,
    attempt_token TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    acknowledged_at TEXT,
    PRIMARY KEY(anima, task_id, attempt_token)
);
CREATE TABLE IF NOT EXISTS task_waits (
    anima TEXT NOT NULL,
    task_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    ref_anima TEXT,
    ref_task_id TEXT,
    until TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY(anima, task_id)
);
CREATE INDEX IF NOT EXISTS task_waits_ref ON task_waits(kind, ref_anima, ref_task_id);
CREATE INDEX IF NOT EXISTS task_waits_due ON task_waits(anima, kind, until);
CREATE TABLE IF NOT EXISTS task_claim_control (
    anima TEXT PRIMARY KEY,
    paused INTEGER NOT NULL CHECK(paused IN (0,1))
);
CREATE TABLE IF NOT EXISTS task_leases (
    anima TEXT NOT NULL,
    task_id TEXT NOT NULL,
    holder TEXT NOT NULL,
    acquired_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    PRIMARY KEY(anima, task_id)
);
CREATE TABLE IF NOT EXISTS task_delegation_keys (
    delegator TEXT NOT NULL,
    recipient TEXT NOT NULL,
    subject TEXT NOT NULL,
    version TEXT NOT NULL,
    anima TEXT NOT NULL,
    task_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY(delegator, recipient, subject, version)
);
"""


def task_database_path(anima_dir: Path) -> Path:
    """Use the runtime's existing DB, including isolated fixture runtimes."""
    parent = anima_dir.resolve().parent
    root = parent.parent if parent.name == "animas" else parent
    return root / "shared" / "taskboard.sqlite3"


def _leave_task_store_wal_mode(db: sqlite3.Connection, db_path: Path) -> None:
    """Keep the DB readable from sandboxes that cannot create WAL sidecars.

    A WAL database without its ``-shm`` file cannot be opened from a read-only
    directory (SQLITE_CANTOPEN). Older TaskStore databases may persist WAL, so
    writable startup/open paths switch them to rollback-journal mode.
    """
    if str(db.execute("PRAGMA journal_mode").fetchone()[0]).lower() != "wal":
        return
    try:
        db.execute("PRAGMA journal_mode=DELETE")
        logger.info("Switched task DB out of WAL mode: %s", db_path)
    except sqlite3.OperationalError as exc:
        logger.debug("Could not leave WAL mode for %s: %s", db_path, exc)


def ensure_task_store_schema(db_path: Path) -> None:
    """Create or migrate the TaskStore schema for a writable runtime."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(db_path, timeout=30, isolation_level=None)
    try:
        db.execute("PRAGMA busy_timeout=30000")
        db.execute("PRAGMA synchronous=FULL")
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='task_claim_control'").fetchone():
            db.executescript(_SCHEMA)
        # Keep this migration independent from the older schema sentinel:
        # databases that already have task_claim_control still need leases.
        db.execute(
            "CREATE TABLE IF NOT EXISTS task_leases ("
            "anima TEXT NOT NULL, task_id TEXT NOT NULL, holder TEXT NOT NULL, "
            "acquired_at TEXT NOT NULL, expires_at TEXT NOT NULL, PRIMARY KEY(anima, task_id))"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS task_delegation_keys ("
            "delegator TEXT NOT NULL, recipient TEXT NOT NULL, subject TEXT NOT NULL, "
            "version TEXT NOT NULL, anima TEXT NOT NULL, task_id TEXT NOT NULL, created_at TEXT NOT NULL, "
            "PRIMARY KEY(delegator, recipient, subject, version))"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS task_waits ("
            "anima TEXT NOT NULL, task_id TEXT NOT NULL, kind TEXT NOT NULL, "
            "ref_anima TEXT, ref_task_id TEXT, until TEXT, created_at TEXT NOT NULL, "
            "PRIMARY KEY(anima, task_id))"
        )
        db.execute("CREATE INDEX IF NOT EXISTS task_waits_ref ON task_waits(kind, ref_anima, ref_task_id)")
        db.execute("CREATE INDEX IF NOT EXISTS task_waits_due ON task_waits(anima, kind, until)")
        _leave_task_store_wal_mode(db, db_path)
    finally:
        db.close()


def connect_task_store_for_migration(db_path: Path) -> sqlite3.Connection:
    """Open a raw taskboard connection for the one-time schema/data migration."""
    return sqlite3.connect(db_path)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _parse_iso(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def process_identity() -> dict[str, Any]:
    """PID plus creation time prevents a reused PID from retaining a claim."""
    import psutil

    process = psutil.Process()
    return {"pid": process.pid, "process_start_time": process.create_time()}


def identity_liveness(identity: dict[str, Any]) -> str:
    import psutil

    try:
        pid = int(identity.get("task_pid") or identity["pid"])
        process = psutil.Process(pid)
        if abs(process.create_time() - float(identity["process_start_time"])) > 0.01:
            return "dead"
        return "dead" if process.status() == psutil.STATUS_ZOMBIE else "live"
    except (psutil.NoSuchProcess, ValueError):
        return "dead"
    except (psutil.AccessDenied, KeyError, TypeError, OSError):
        return "unknown"


class TaskStore:
    """Short SQLite transactions; no connection is held during model work."""

    def __init__(self, db_path: Path, *, read_only: bool = False) -> None:
        self.db_path = Path(db_path)
        self.read_only = read_only
        self._local = threading.local()
        if not self.read_only:
            ensure_task_store_schema(self.db_path)

    @classmethod
    def open(cls, db_path: Path, *, read_only: bool) -> TaskStore:
        """Open a store, ensuring schema only for writable access."""
        return cls(db_path, read_only=read_only)

    @property
    def has_database(self) -> bool:
        """Return whether a taskboard file exists without creating it."""
        return self.db_path.is_file()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self.read_only:
            if not self.has_database:
                raise FileNotFoundError(self.db_path)
            uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
            db = sqlite3.connect(uri, uri=True, timeout=30, isolation_level=None)
        else:
            db = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=30000")
        if not self.read_only:
            db.execute("PRAGMA synchronous=FULL")
        try:
            yield db
        finally:
            db.close()

    @contextmanager
    def reader(self) -> Iterator[sqlite3.Connection]:
        if not self.has_database:
            raise FileNotFoundError(self.db_path)
        current = getattr(self._local, "connection", None)
        if current is not None:
            yield current
            return
        with self._connect() as db:
            db.execute("BEGIN")
            self._local.connection = db
            self._local.read_only = True
            try:
                yield db
            finally:
                db.rollback()
                self._local.connection = None
                self._local.read_only = False

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        if self.read_only:
            raise RuntimeError("Cannot mutate a read-only TaskStore")
        current = getattr(self._local, "connection", None)
        if current is not None:
            if getattr(self._local, "read_only", False):
                raise RuntimeError("Cannot mutate tasks inside a read-only snapshot")
            yield current
            return
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._local.connection = db
            self._local.after_commit = []
            committed = False
            try:
                yield db
                db.commit()
                committed = True
            except BaseException:
                db.rollback()
                raise
            finally:
                self._local.connection = None
                callbacks = self._local.after_commit
                self._local.after_commit = []
        if committed:
            for callback in callbacks:
                try:
                    callback()
                except Exception:
                    logger.warning("Task post-commit projection failed", exc_info=True)

    def after_commit(self, callback: Callable[[], Any]) -> None:
        """Presentation writes must not contend with the task's own transaction."""
        if getattr(self._local, "connection", None) is not None:
            self._local.after_commit.append(callback)
        else:
            callback()

    def _resolve(self, db: sqlite3.Connection, anima: str, task_id: str) -> tuple[str, str]:
        # まず既存の alias 優先順位を変えずに解決する。
        alias = db.execute(
            "SELECT anima, task_id FROM task_aliases WHERE viewer=? AND alias=?", (anima, task_id)
        ).fetchone()
        if alias:
            return (alias["anima"], alias["task_id"])
        # 自分が本当に持っているタスクは、後続のフォールバックが横取りしないための門番。
        own = db.execute("SELECT 1 FROM tasks WHERE anima=? AND task_id=?", (anima, task_id)).fetchone()
        if own:
            return (anima, task_id)
        # 受け側フォールバック（旧データ互換）: 部下が、上司の追跡 ID を渡してきた場合に部下自身へ解決する。
        receiver = db.execute("SELECT task_id FROM task_aliases WHERE anima=? AND alias=?", (anima, task_id)).fetchone()
        if receiver:
            return (anima, receiver["task_id"])
        # 委譲側フォールバック（旧データ互換）: 上司が、部下側の実 ID を渡してきた場合に委譲先へ解決する。
        delegator = db.execute(
            "SELECT anima, task_id FROM task_aliases WHERE viewer=? AND task_id=?", (anima, task_id)
        ).fetchone()
        if delegator:
            return (delegator["anima"], delegator["task_id"])
        return (anima, task_id)

    def alias_target(self, viewer: str, alias: str) -> tuple[str, str] | None:
        """Return the foreign canonical target for one viewer-visible task ID."""
        if not self.has_database:
            return None
        with self.reader() as db:
            owner, task_id = self._resolve(db, viewer, alias)
        return (owner, task_id) if owner != viewer else None

    def matching_waits(self, kind: str, refs: set[str], *, anima: str | None = None) -> dict[str, list[str]]:
        """Group matching task IDs by owner for external notifications."""
        matches: dict[str, list[str]] = {}
        for row in self.wait_candidates(kind, refs, anima=anima):
            matches.setdefault(row["anima"], []).append(row["task_id"])
        return matches

    def wait_candidates(self, kind: str, refs: set[str], *, anima: str | None = None) -> list[sqlite3.Row]:
        """Project only pending matches, without loading instructions or delegated copies."""
        if not refs or not self.has_database:
            return []
        query = (
            "SELECT anima,task_id,json_extract(entry_json,'$.meta.waiting_for.ref') AS ref, "
            "json_extract(entry_json,'$.meta.waiting_for.pr') AS pr, "
            "substr(json_extract(entry_json,'$.summary'),1,80) AS summary "
            "FROM tasks WHERE archived=0 AND json_extract(entry_json,'$.status')='pending' "
            "AND json_extract(entry_json,'$.meta.waiting_for.kind')=?"
        )
        args = [kind]
        if anima is not None:
            query += " AND anima=?"
            args.append(anima)
        if kind == "message":
            query += " AND ref IN (SELECT value FROM json_each(?))"
            args.append(_json(sorted(refs)))
        with self.reader() as db:
            rows = db.execute(query, args).fetchall()
        if kind == "external":
            # Existing waits may have only a condition containing one qualified PR.
            return [row for row in rows if (row["pr"] or github_wait_key(str(row["ref"] or ""))) in refs]
        return rows if kind == "message" else [row for row in rows if row["ref"] in refs]

    def recent_result_refs(self, anima: str, *, since: datetime) -> list[tuple[str, str]]:
        """Read just this owner's recent accepted result references, including compacted tasks."""
        if not self.has_database:
            return []
        with self.reader() as db:
            rows = db.execute(
                "SELECT task_id,json_extract(entry_json,'$.meta.last_attempt_token') AS token "
                "FROM tasks WHERE anima=? AND json_extract(entry_json,'$.status')='done' "
                "AND julianday(json_extract(entry_json,'$.updated_at')) >= julianday(?)",
                (anima, since.isoformat()),
            )
            return [(row["task_id"], row["token"]) for row in rows if isinstance(row["token"], str)]

    def read(self, anima: str, *, archived: bool = False) -> dict[str, TaskEntry]:
        if not self.has_database:
            return {}
        with self.reader() as db:
            rows = db.execute(
                "SELECT entry_json FROM tasks WHERE anima=?" + ("" if archived else " AND archived=0"), (anima,)
            ).fetchall()
            result = {entry.task_id: entry for row in rows if (entry := TaskEntry(**json.loads(row[0])))}
            aliases = db.execute(
                "SELECT a.alias, a.anima, a.task_id, t.entry_json FROM task_aliases a "
                "JOIN tasks t ON t.anima=a.anima AND t.task_id=a.task_id WHERE a.viewer=?"
                + ("" if archived else " AND t.archived=0"),
                (anima,),
            ).fetchall()
            for row in aliases:
                entry = TaskEntry(**json.loads(row["entry_json"]))
                delegated_status = entry.status
                entry.task_id = row["alias"]
                if entry.status in {"pending", "in_progress"}:
                    entry.status = "delegated"
                entry.meta = {
                    **entry.meta,
                    "delegated_to": row["anima"],
                    "delegated_task_id": row["task_id"],
                    "delegated_status": delegated_status,
                }
                result[entry.task_id] = entry
            return result

    def apply(self, anima: str, event: dict[str, Any]) -> None:
        """Compatibility entry/update API; merges within the write transaction."""
        with self.transaction() as db:
            owner, task_id = self._resolve(db, anima, str(event["task_id"]))
            existing = db.execute("SELECT * FROM tasks WHERE anima=? AND task_id=?", (owner, task_id)).fetchone()
            identity = current_attempt_identity()
            if identity and (identity["anima"], identity["task_id"]) == (owner, task_id):
                if not existing or existing["current_attempt"] != identity["token"]:
                    raise ValueError("Stale task attempt cannot change the current task")
            if event.get("_event") == "update":
                if not existing:
                    return
                entry = json.loads(existing["entry_json"])
                new_status = event.get("status", entry["status"])
                if entry["status"] == "cancelled" and new_status == "pending" and existing["current_attempt"]:
                    raise ValueError("Cannot reopen a cancelled task until its active attempt stops")
                if entry["status"] == "cancelled" and new_status not in {"cancelled", "pending"}:
                    return
                for key in ("status", "summary", "updated_at"):
                    if key in event:
                        entry[key] = event[key]
                if "meta" in event:
                    entry["meta"] = {**entry.get("meta", {}), **event["meta"]}
                if new_status != "pending":
                    entry.setdefault("meta", {}).pop("waiting_for", None)
                    db.execute("DELETE FROM task_waits WHERE anima=? AND task_id=?", (owner, task_id))
                db.execute(
                    "UPDATE tasks SET entry_json=?, archived=0, ready=CASE WHEN ? IN ('done','cancelled') "
                    "THEN 0 ELSE ready END WHERE anima=? AND task_id=?",
                    (_json(entry), new_status, owner, task_id),
                )
                if new_status in _TERMINAL_STATUSES:
                    db.execute("DELETE FROM task_leases WHERE anima=? AND task_id=?", (owner, task_id))
                    self._satisfy_task_waits(db, owner, task_id)
                return
            entry = TaskEntry(**{key: value for key, value in event.items() if key != "_event"})
            target = entry.meta.get("delegated_to")
            child_id = entry.meta.get("delegated_task_id")
            if entry.status == "delegated" and target and child_id:
                self.alias(anima, entry.task_id, str(target), str(child_id))
                return
            if existing and existing["current_attempt"]:
                raise ValueError(f"Task {task_id} is running; cannot replace its input")
            if existing and existing["input_json"] is not None:
                raise ValueError(f"Task {task_id} already has execution input; use update or explicit resume")
            # Backlog entries are durable but intentionally not scheduled until submit.
            db.execute(
                "INSERT INTO tasks(anima,task_id,entry_json) VALUES(?,?,?) "
                "ON CONFLICT(anima,task_id) DO UPDATE SET entry_json=excluded.entry_json,archived=0",
                (anima, entry.task_id, _json(entry.model_dump())),
            )

    def get(self, anima: str, task_id: str, *, include_archived: bool = True) -> TaskEntry | None:
        """Primary-key lookup, including archived work and requester aliases."""
        if not self.has_database:
            return None
        with self.reader() as db:
            owner, resolved = self._resolve(db, anima, task_id)
            row = db.execute(
                "SELECT entry_json,archived FROM tasks WHERE anima=? AND task_id=?", (owner, resolved)
            ).fetchone()
            if row is None or (row["archived"] and not include_archived):
                return None
            entry = TaskEntry(**json.loads(row["entry_json"]))
            # 受け側フォールバック（owner == anima のまま resolved だけが変わる）では self-delegated にしない。
            if owner != anima:
                entry.meta = {
                    **entry.meta,
                    "delegated_to": owner,
                    "delegated_task_id": resolved,
                    "delegated_status": entry.status,
                }
                entry.task_id = task_id
                if entry.status in {"pending", "in_progress"}:
                    entry.status = "delegated"
            return entry

    def read_selection(self, anima: str, ids: list[str] | None) -> tuple[dict[str, TaskEntry], set[str]]:
        """Read the rows and execution flags from one consistent snapshot."""
        if not self.has_database:
            return {}, set()
        with self.reader() as db:
            if ids is None:
                return self.read(anima), self.executable_ids(anima)
            # Fetch owned rows in one statement. A viewer's alias takes precedence
            # even when a local task has the same ID (see _resolve).
            rows = db.execute(
                "SELECT task_id,entry_json,input_json IS NOT NULL AND archived=0 AS executable "
                "FROM tasks t WHERE anima=? AND task_id IN (SELECT value FROM json_each(?)) "
                "AND NOT EXISTS (SELECT 1 FROM task_aliases WHERE viewer=? AND alias=t.task_id)",
                (anima, _json(ids), anima),
            ).fetchall()
            entries = {row["task_id"]: TaskEntry(**json.loads(row["entry_json"])) for row in rows}
            executable = {row["task_id"] for row in rows if row["executable"]}
            for key in ids:
                if key not in entries and (entry := self.get(anima, key)) is not None:
                    entries[key] = entry
                    if entry.status in {"pending", "in_progress"}:
                        executable.update(self.executable_ids(anima, ids=[entry.task_id]))
            return entries, executable

    def acquire_lease(self, anima: str, task_id: str, holder: str, ttl_seconds: int) -> dict[str, str] | None:
        """Acquire or renew a task lease, atomically rejecting another live holder."""
        if ttl_seconds <= 0:
            raise ValueError("Lease TTL must be positive")
        now = datetime.now(UTC)
        acquired_at = now.isoformat()
        expires_at = (now + timedelta(seconds=ttl_seconds)).isoformat()
        with self.transaction() as db:
            current = db.execute("SELECT * FROM task_leases WHERE anima=? AND task_id=?", (anima, task_id)).fetchone()
            if current and current["holder"] != holder:
                try:
                    current_expiry = datetime.fromisoformat(current["expires_at"])
                    if current_expiry.tzinfo is None:
                        current_expiry = current_expiry.replace(tzinfo=UTC)
                    if current_expiry > now:
                        return None
                except (TypeError, ValueError):
                    # An unreadable expiry cannot safely reserve a task forever.
                    pass
            db.execute(
                "INSERT INTO task_leases(anima,task_id,holder,acquired_at,expires_at) VALUES(?,?,?,?,?) "
                "ON CONFLICT(anima,task_id) DO UPDATE SET holder=excluded.holder, "
                "acquired_at=excluded.acquired_at,expires_at=excluded.expires_at",
                (anima, task_id, holder, acquired_at, expires_at),
            )
            return {
                "anima": anima,
                "task_id": task_id,
                "holder": holder,
                "acquired_at": acquired_at,
                "expires_at": expires_at,
            }

    def release_lease(self, anima: str, task_id: str, holder: str) -> bool:
        with self.transaction() as db:
            cursor = db.execute(
                "DELETE FROM task_leases WHERE anima=? AND task_id=? AND holder=?", (anima, task_id, holder)
            )
            return cursor.rowcount > 0

    def get_lease(self, anima: str, task_id: str) -> dict[str, str] | None:
        if not self.has_database:
            return None
        now = datetime.now(UTC)
        with self.reader() as db:
            row = db.execute("SELECT * FROM task_leases WHERE anima=? AND task_id=?", (anima, task_id)).fetchone()
        if row is None:
            return None
        try:
            expiry = datetime.fromisoformat(row["expires_at"])
            if expiry.tzinfo is None:
                expiry = expiry.replace(tzinfo=UTC)
            if expiry <= now:
                return None
        except (TypeError, ValueError):
            return None
        return dict(row)

    def _unmet_dependencies(self, db: sqlite3.Connection, anima: str, dependencies: list[str]) -> list[str]:
        """Use the same owner resolution and completion condition as claim()."""
        unmet = []
        for dependency in dependencies:
            row = db.execute(
                "SELECT json_extract(entry_json,'$.status'),current_attempt FROM tasks WHERE anima=? AND task_id=?",
                self._resolve(db, anima, dependency),
            ).fetchone()
            if not row or row[0] != "done" or row[1]:
                unmet.append(dependency)
        return unmet

    def board_rows(
        self, anima: str | None = None, viewer: str | None = None, all_viewers: bool = False
    ) -> list[dict[str, Any]]:
        """Return active canonical tasks plus alias-visible delegated work.

        ``all_viewers`` returns alias rows for every viewer instead of restricting
        them to a single ``viewer``; canonical rows are unaffected.
        """
        if not self.has_database:
            return []
        rows: list[dict[str, Any]] = []
        with self.reader() as db:
            where = (
                "WHERE t.archived=0 AND json_extract(t.entry_json,'$.status') IN ('pending','in_progress','delegated')"
            )
            params: list[str] = []
            if anima is not None:
                where += " AND t.anima=?"
                params.append(anima)
            query = (
                "SELECT t.anima,t.task_id,t.entry_json,t.ready,t.input_json IS NOT NULL AS executable, "
                "json_extract(t.input_json,'$.depends_on') AS dependencies, w.kind AS wake_kind, "
                "a.started_at,a.ended_at,a.stop_kind "
                "FROM tasks t LEFT JOIN task_waits w ON w.anima=t.anima AND w.task_id=t.task_id "
                "LEFT JOIN task_attempts a ON a.token=("
                "SELECT token FROM task_attempts x WHERE x.anima=t.anima AND x.task_id=t.task_id "
                "ORDER BY x.number DESC LIMIT 1) "
                f"{where} ORDER BY t.anima,t.task_id"
            )
            for row in db.execute(query, params):
                entry = json.loads(row["entry_json"])
                rows.append(
                    {
                        **entry,
                        "anima": row["anima"],
                        "canonical_task_id": row["task_id"],
                        "waiting": False,
                        "ready": bool(row["ready"]),
                        "executable": bool(row["executable"]),
                        "wake_kind": row["wake_kind"],
                        "blocked_by": self._unmet_dependencies(
                            db, row["anima"], json.loads(row["dependencies"] or "[]")
                        ),
                        "started_at": row["started_at"],
                        "ended_at": row["ended_at"],
                        "stop_kind": row["stop_kind"],
                    }
                )
            if viewer or all_viewers:
                where_viewer_sql = "" if all_viewers else "a.viewer=? AND "
                alias_params: list = [] if all_viewers else [viewer]
                alias_rows = db.execute(
                    "SELECT a.viewer,a.alias,a.anima,a.task_id,t.entry_json, "
                    "x.started_at,x.ended_at,x.stop_kind FROM task_aliases a "
                    "JOIN tasks t ON t.anima=a.anima AND t.task_id=a.task_id "
                    "LEFT JOIN task_attempts x ON x.token=(SELECT token FROM task_attempts y "
                    "WHERE y.anima=t.anima AND y.task_id=t.task_id ORDER BY y.number DESC LIMIT 1) "
                    "WHERE " + where_viewer_sql + "t.archived=0 AND "
                    "json_extract(t.entry_json,'$.status') IN ('pending','in_progress','delegated') "
                    "ORDER BY a.alias",
                    alias_params,
                ).fetchall()
                for row in alias_rows:
                    entry = json.loads(row["entry_json"])
                    entry["task_id"] = row["alias"]
                    rows.append(
                        {
                            **entry,
                            "anima": row["anima"],
                            "canonical_task_id": row["task_id"],
                            "alias_viewer": row["viewer"],
                            "waiting": True,
                            "started_at": row["started_at"],
                            "ended_at": row["ended_at"],
                            "stop_kind": row["stop_kind"],
                        }
                    )
            leases = {(row["anima"], row["task_id"]): dict(row) for row in db.execute("SELECT * FROM task_leases")}
        now = datetime.now(UTC)
        for row in rows:
            lease = leases.get((row["anima"], row["canonical_task_id"]))
            if lease:
                try:
                    expiry = datetime.fromisoformat(lease["expires_at"])
                    if expiry.tzinfo is None:
                        expiry = expiry.replace(tzinfo=UTC)
                    lease = lease if expiry > now else None
                except (TypeError, ValueError):
                    lease = None
            row["lease"] = lease
        return rows

    def history_rows(self, anima: str | None, limit: int) -> list[dict[str, Any]]:
        """Return terminal (done/cancelled) rows, regardless of archived flag.

        Rows are ordered by ``updated_at`` descending (most recent first) and
        limited to ``limit`` entries. ``limit <= 0`` returns an empty list. The
        dict shape matches the canonical rows of ``board_rows`` (``waiting`` is
        ``False`` and ``lease`` is ``None``).
        """
        if limit <= 0 or not self.has_database:
            return []
        rows: list[dict[str, Any]] = []
        with self.reader() as db:
            where = "WHERE json_extract(t.entry_json,'$.status') IN ('done','cancelled')"
            params: list = []
            if anima is not None:
                where += " AND t.anima=?"
                params.append(anima)
            query = (
                "SELECT t.anima,t.task_id,t.entry_json, "
                "a.started_at,a.ended_at,a.stop_kind "
                "FROM tasks t LEFT JOIN task_attempts a ON a.token=("
                "SELECT token FROM task_attempts x WHERE x.anima=t.anima AND x.task_id=t.task_id "
                "ORDER BY x.number DESC LIMIT 1) "
                f"{where} ORDER BY json_extract(t.entry_json,'$.updated_at') DESC, t.task_id LIMIT ?"
            )
            params.append(limit)
            for row in db.execute(query, params):
                entry = json.loads(row["entry_json"])
                rows.append(
                    {
                        **entry,
                        "anima": row["anima"],
                        "canonical_task_id": row["task_id"],
                        "waiting": False,
                        "started_at": row["started_at"],
                        "ended_at": row["ended_at"],
                        "stop_kind": row["stop_kind"],
                        "lease": None,
                    }
                )
        return rows

    def alias(self, viewer: str, alias: str, anima: str, task_id: str) -> None:
        with self.transaction() as db:
            existing = db.execute(
                "SELECT anima,task_id FROM task_aliases WHERE viewer=? AND alias=?", (viewer, alias)
            ).fetchone()
            if existing and tuple(existing) != (anima, task_id):
                raise ValueError("Task alias already names another task")
            db.execute("INSERT OR IGNORE INTO task_aliases VALUES(?,?,?,?)", (viewer, alias, anima, task_id))

    def active_delegation_key(
        self, delegator: str, recipient: str, subject: str, version: str
    ) -> tuple[str, str] | None:
        """Return ``(task_id, status)`` when the matching request is still open.

        The caller must run this inside the publication transaction so that two
        concurrent delegations cannot both miss the key and create a task.
        Terminal requests are intentionally reported as absent: a new request
        for the same subject must create fresh work.
        """
        if not self.has_database:
            return None
        with self.reader() as db:
            key = db.execute(
                "SELECT anima, task_id FROM task_delegation_keys "
                "WHERE delegator=? AND recipient=? AND subject=? AND version=?",
                (delegator, recipient, subject, version),
            ).fetchone()
            if key is None:
                return None
            task = db.execute(
                "SELECT entry_json FROM tasks WHERE anima=? AND task_id=?",
                (key["anima"], key["task_id"]),
            ).fetchone()
            if task is None:
                return None
            entry = json.loads(task["entry_json"])
            status = str(entry.get("status", ""))
            if status in _TERMINAL_STATUSES:
                return None
            return (str(key["task_id"]), status)

    def remember_delegation_key(
        self,
        delegator: str,
        recipient: str,
        subject: str,
        version: str,
        anima: str,
        task_id: str,
    ) -> None:
        """Point one request key at the task that currently fulfils it."""
        with self.transaction() as db:
            db.execute(
                "INSERT INTO task_delegation_keys"
                "(delegator, recipient, subject, version, anima, task_id, created_at) "
                "VALUES(?,?,?,?,?,?,?) ON CONFLICT(delegator, recipient, subject, version) "
                "DO UPDATE SET anima=excluded.anima, task_id=excluded.task_id, created_at=excluded.created_at",
                (delegator, recipient, subject, version, anima, task_id, now_iso()),
            )

    def submit(self, anima: str, entry: TaskEntry, payload: dict[str, Any], *, resume: bool = False) -> bool:
        """Atomically publish both task and complete execution input.

        Re-delivery is idempotent even after completion. Explicit resume may
        reopen an ended attempt; an active attempt must finish/cancel first.
        """
        if payload.get("task_id") != entry.task_id:
            raise ValueError("Task input ID differs from task entry ID")
        with self.transaction() as db:
            previous = db.execute("SELECT * FROM tasks WHERE anima=? AND task_id=?", (anima, entry.task_id)).fetchone()
            identity = current_attempt_identity()
            if identity and (identity["anima"], identity["task_id"]) == (anima, entry.task_id):
                if not previous or previous["current_attempt"] != identity["token"]:
                    raise ValueError("Stale task attempt cannot publish or resume itself")
            if previous:
                if previous["current_attempt"]:
                    if resume:
                        raise ValueError("Cannot resume an active attempt")
                    return False
                if previous["input_json"] is not None and not resume:
                    return False
                if resume and json.loads(previous["entry_json"])["status"] in {"done", "cancelled"}:
                    raise ValueError("A terminal task cannot be resumed; create a new task")
            entry = entry.model_copy(update={"status": "pending", "updated_at": now_iso()})
            db.execute(
                "INSERT INTO tasks(anima,task_id,entry_json,input_json,ready) VALUES(?,?,?,?,1) "
                "ON CONFLICT(anima,task_id) DO UPDATE SET entry_json=excluded.entry_json, "
                "input_json=excluded.input_json,ready=1,archived=0",
                (anima, entry.task_id, _json(entry.model_dump()), _json(payload)),
            )
            db.execute(
                "UPDATE task_wakeups SET acknowledged_at=? WHERE anima=? AND task_id=? AND acknowledged_at IS NULL",
                (now_iso(), anima, entry.task_id),
            )
            db.execute("DELETE FROM task_waits WHERE anima=? AND task_id=?", (anima, entry.task_id))
            if not resume and (wait := (entry.meta or {}).get("waiting_for")):
                self.set_waiting_for(anima, entry.task_id, wait)
            return True

    def resume(self, anima: str, task_id: str) -> TaskEntry:
        """Requeue a task under its original task_id using its saved execution input.

        The saved input is immutable; a resume never accepts new input. Done and
        cancelled tasks may be reopened, matching the canonical re-queue contract
        of update_task(status='pending', resume=True). An active attempt must
        finish/cancel first.
        """
        with self.transaction() as db:
            owner, resolved_id = self._resolve(db, anima, task_id)
            row = db.execute("SELECT * FROM tasks WHERE anima=? AND task_id=?", (owner, resolved_id)).fetchone()
            if row is None:
                raise ValueError(f"Task not found: {task_id}")
            identity = current_attempt_identity()
            if identity and (identity["anima"], identity["task_id"]) == (owner, resolved_id):
                if row["current_attempt"] != identity["token"]:
                    raise ValueError("Stale task attempt cannot resume itself")
            if row["current_attempt"]:
                raise ValueError("Cannot resume an active attempt; stop it first")
            if row["input_json"] is None:
                raise ValueError(
                    "Task has no saved execution input; it is a backlog entry. Publish it with submit_tasks."
                )
            existing = TaskEntry(**json.loads(row["entry_json"]))
            existing.meta.pop("waiting_for", None)
            updated = existing.model_copy(update={"status": "pending", "updated_at": now_iso()})
            db.execute(
                "UPDATE tasks SET entry_json=?, ready=1, archived=0 WHERE anima=? AND task_id=?",
                (_json(updated.model_dump()), owner, resolved_id),
            )
            db.execute("DELETE FROM task_waits WHERE anima=? AND task_id=?", (owner, resolved_id))
            db.execute(
                "UPDATE task_wakeups SET acknowledged_at=? WHERE anima=? AND task_id=? AND acknowledged_at IS NULL",
                (now_iso(), owner, resolved_id),
            )
            return updated

    def set_waiting_for(self, anima: str, task_id: str, waiting_for: dict[str, Any]) -> None:
        """Replace the wake table row for a pending task's declaration."""
        with self.transaction() as db:
            db.execute("DELETE FROM task_waits WHERE anima=? AND task_id=?", (anima, task_id))
            db.execute("UPDATE tasks SET ready=0 WHERE anima=? AND task_id=?", (anima, task_id))
            kind = str(waiting_for["kind"])
            if kind == "task":
                try:
                    ref_anima, ref_task_id = self._resolve(db, anima, str(waiting_for["ref"]))
                except ValueError:
                    # A task may still be submitted by the time the wait is
                    # satisfied; keep the declaration addressable until then.
                    ref_anima, ref_task_id = anima, str(waiting_for["ref"])
                db.execute(
                    "INSERT INTO task_waits(anima,task_id,kind,ref_anima,ref_task_id,until,created_at) "
                    "VALUES(?,?,?,?,?,?,?)",
                    (anima, task_id, kind, ref_anima, ref_task_id, None, now_iso()),
                )
                self._wake_if_ref_ended(db, anima, task_id)
            elif kind == "time" or (kind == "external" and waiting_for["ref"].startswith("job:")):
                db.execute(
                    "INSERT INTO task_waits(anima,task_id,kind,ref_anima,ref_task_id,until,created_at) "
                    "VALUES(?,?,?,?,?,?,?)",
                    (anima, task_id, kind, None, waiting_for.get("ref"), str(waiting_for["until"]), now_iso()),
                )

    def clear_waiting_for(self, anima: str, task_id: str) -> bool:
        """Remove both the declaration and its wake row, keeping other meta."""
        with self.transaction() as db:
            row = db.execute("SELECT entry_json FROM tasks WHERE anima=? AND task_id=?", (anima, task_id)).fetchone()
            removed = db.execute("DELETE FROM task_waits WHERE anima=? AND task_id=?", (anima, task_id)).rowcount
            if row is None:
                return bool(removed)
            entry = json.loads(row["entry_json"])
            meta = entry.get("meta")
            if isinstance(meta, dict) and "waiting_for" in meta:
                meta.pop("waiting_for", None)
                db.execute(
                    "UPDATE tasks SET entry_json=? WHERE anima=? AND task_id=?",
                    (_json(entry), anima, task_id),
                )
                removed = True
            return bool(removed)

    def waiting_rows(self, anima: str) -> list[dict[str, Any]]:
        if not self.has_database:
            return []
        with self.reader() as db:
            return [
                dict(row) for row in db.execute("SELECT * FROM task_waits WHERE anima=? ORDER BY created_at", (anima,))
            ]

    def satisfy_due_time_waits(self, anima: str, *, now: datetime | None = None, jobs: Path | None = None) -> int:
        """Wake at the deadline or earlier if a local job has exited."""
        if not self.has_database:
            return 0
        current = now or datetime.now(UTC)
        current = current.replace(tzinfo=UTC) if current.tzinfo is None else current.astimezone(UTC)
        woken = 0
        with self.transaction() as db:
            for row in db.execute(
                "SELECT * FROM task_waits WHERE anima=? AND kind IN ('time','external') ORDER BY created_at", (anima,)
            ).fetchall():
                until = _parse_iso(row["until"])
                if until is None or until > current:
                    if row["kind"] != "external" or jobs is None:
                        continue
                    key = str(row["ref_task_id"]).removeprefix("job:")
                    if not key.isalnum() or not (jobs / key / "exit").is_file():
                        continue
                if self._wake_waiter(db, dict(row)):
                    woken += 1
        return woken

    def _satisfy_task_waits(self, db: sqlite3.Connection, ref_anima: str, ref_task_id: str) -> int:
        woken = 0
        rows = db.execute(
            "SELECT * FROM task_waits WHERE kind='task' AND ref_anima=? AND ref_task_id=?",
            (ref_anima, ref_task_id),
        ).fetchall()
        for row in rows:
            if self._wake_waiter(db, dict(row)):
                woken += 1
        return woken

    def _wake_if_ref_ended(self, db: sqlite3.Connection, anima: str, task_id: str) -> bool:
        """A wait on a task that already ended is satisfied at once."""
        wait = db.execute(
            "SELECT * FROM task_waits WHERE anima=? AND task_id=? AND kind='task'", (anima, task_id)
        ).fetchone()
        if wait is None:
            return False
        ref = db.execute(
            "SELECT entry_json FROM tasks WHERE anima=? AND task_id=?", (wait["ref_anima"], wait["ref_task_id"])
        ).fetchone()
        if ref is None or json.loads(ref["entry_json"]).get("status") not in _TERMINAL_STATUSES:
            return False
        return self._wake_waiter(db, dict(wait))

    def _wake_waiter(self, db: sqlite3.Connection, wait_row: dict[str, Any]) -> bool:
        """Resume one waiter if possible, otherwise leave a durable wakeup.

        The caller owns the transaction. A pending task with saved input becomes
        ready; a backlog entry cannot run, so the owner is alerted through the
        existing ``task_wakeups`` delivery path.
        """
        anima = str(wait_row["anima"])
        task_id = str(wait_row["task_id"])
        row = db.execute(
            "SELECT entry_json,input_json,current_attempt FROM tasks WHERE anima=? AND task_id=?",
            (anima, task_id),
        ).fetchone()
        if row is not None and row["current_attempt"]:
            # The declaring attempt is still running; finish() re-checks the wait.
            return False
        db.execute("DELETE FROM task_waits WHERE anima=? AND task_id=?", (anima, task_id))
        if row is None:
            return False
        entry = json.loads(row["entry_json"])
        if entry.get("status") != "pending":
            return False
        waiting_for = entry.get("meta", {}).get("waiting_for") if isinstance(entry.get("meta"), dict) else None
        if isinstance(entry.get("meta"), dict):
            entry["meta"].pop("waiting_for", None)
        if wait_row["kind"] == "external":
            entry["meta"]["job_result"] = wait_row["ref_task_id"].removeprefix("job:")
        resumable = bool(row["input_json"])
        if resumable:
            db.execute(
                "UPDATE tasks SET entry_json=?, ready=1, archived=0 WHERE anima=? AND task_id=?",
                (_json(entry), anima, task_id),
            )
        else:
            token = f"wait-{task_id}-{wait_row['kind']}-{wait_row.get('ref_task_id') or wait_row.get('until') or ''}"
            db.execute(
                "INSERT OR IGNORE INTO task_wakeups VALUES(?,?,?,?,?,NULL)",
                (anima, task_id, token, "wait_satisfied", now_iso()),
            )
            db.execute(
                "UPDATE tasks SET entry_json=?, ready=0 WHERE anima=? AND task_id=?",
                (_json(entry), anima, task_id),
            )
        if isinstance(waiting_for, dict):
            self.after_commit(lambda: self._log_wait_resume(anima, task_id, waiting_for))
        return resumable

    def _log_wait_resume(self, anima: str, task_id: str, waiting_for: dict[str, Any]) -> None:
        anima_dir = self.db_path.parent.parent / "animas" / anima
        if not anima_dir.is_dir():
            return
        try:
            from core.activity.logger import ActivityLogger
            from core.i18n import t as _t
            from core.tasks.waiting import waiting_target

            ActivityLogger(anima_dir).log(
                "task_wait_resumed",
                summary=_t("task_wait.resumed", target=waiting_target(waiting_for)),
                ctx=f"task:{task_id}",
                meta={"task_id": task_id, "waiting_for": waiting_for, "event": "task_wait_resumed"},
                safe=True,
            )
        except Exception:
            logger.debug("Could not record task wait resume for %s/%s", anima, task_id, exc_info=True)

    def pending(self, anima: str) -> list[dict[str, Any]]:
        """Return ready tasks in execution order: human-sourced first,
        then by submission order within the same source."""
        if not self.has_database:
            return []
        with self.reader() as db:
            rows = db.execute(
                "SELECT input_json FROM tasks WHERE anima=? AND ready=1 AND current_attempt IS NULL "
                "AND archived=0 "
                "ORDER BY CASE WHEN json_extract(entry_json,'$.source')='human' THEN 0 ELSE 1 END, rowid",
                (anima,),
            ).fetchall()
            return [json.loads(row[0]) for row in rows]

    def executable_ids(self, anima: str, *, ids: list[str] | None = None) -> set[str]:
        if not self.has_database or ids == []:
            return set()
        query = "SELECT task_id FROM tasks WHERE anima=? AND input_json IS NOT NULL AND archived=0"
        args = [anima]
        if ids is not None:
            query += " AND task_id IN (SELECT value FROM json_each(?))"
            args.append(_json(ids))
        with self.reader() as db:
            return {row[0] for row in db.execute(query, args)}

    def claim(
        self, anima: str, task_id: str, identity: dict[str, Any], *, max_active: int = 1
    ) -> dict[str, Any] | None:
        """Claim one ready task. Dependency status is checked in the same transaction."""
        with self.transaction() as db:
            paused = db.execute("SELECT paused FROM task_claim_control WHERE anima=?", (anima,)).fetchone()
            if paused and paused[0]:
                return None
            row = db.execute("SELECT * FROM tasks WHERE anima=? AND task_id=?", (anima, task_id)).fetchone()
            if not row or not row["ready"] or row["current_attempt"] or not row["input_json"]:
                return None
            entry = TaskEntry(**json.loads(row["entry_json"]))
            if entry.status != "pending":
                return None
            payload = json.loads(row["input_json"])
            active = db.execute(
                "SELECT input_json FROM tasks WHERE anima=? AND current_attempt IS NOT NULL", (anima,)
            ).fetchall()
            if len(active) >= max_active:
                return None
            is_serial = bool(payload.get("batch_id")) and not payload.get("parallel", False)
            same_batch = [
                p
                for item in active
                if (p := json.loads(item[0])).get("batch_id") and p.get("batch_id") == payload.get("batch_id")
            ]
            if same_batch and (is_serial or any(not item.get("parallel", False) for item in same_batch)):
                return None
            for dependency in payload.get("depends_on", []):
                dependency_owner, dependency_id = self._resolve(db, anima, dependency)
                dep = db.execute(
                    "SELECT entry_json,current_attempt FROM tasks WHERE anima=? AND task_id=?",
                    (dependency_owner, dependency_id),
                ).fetchone()
                if dep and json.loads(dep["entry_json"])["status"] == "cancelled":
                    db.execute("UPDATE tasks SET ready=0 WHERE anima=? AND task_id=?", (anima, task_id))
                    db.execute(
                        "INSERT OR IGNORE INTO task_wakeups VALUES(?,?,?,?,?,NULL)",
                        (anima, task_id, f"dependency-{task_id}-{dependency}", "dependency_cancelled", now_iso()),
                    )
                    return None
                if not dep or dep["current_attempt"] or json.loads(dep["entry_json"])["status"] != "done":
                    return None
            number = db.execute(
                "SELECT COALESCE(MAX(number),0)+1 FROM task_attempts WHERE anima=? AND task_id=?", (anima, task_id)
            ).fetchone()[0]
            token = uuid.uuid4().hex
            started = now_iso()
            entry.status = "in_progress"
            entry.updated_at = started
            # These fields describe this execution, not the immutable task.
            # Leaving them on a resumed claim can make the runner classify a
            # successful attempt using the previous attempt's crash. Historical
            # outcomes and result references remain in task_attempts.
            for key in ("last_run_stop_kind", "last_run_ended_at", "last_run_note", "last_run_declared_pending"):
                entry.meta.pop(key, None)
            entry.meta.pop("waiting_for", None)
            if job := entry.meta.pop("job_result", None):
                payload["context"] = (
                    f"{payload.get('context') or ''}\nJob state/jobs/{job}/: check exit and output before proceeding. "
                    "Missing exit means deadline reached, not completion. Do not relaunch blindly."
                )
            db.execute("DELETE FROM task_waits WHERE anima=? AND task_id=?", (anima, task_id))
            db.execute(
                "INSERT INTO task_attempts(token,anima,task_id,number,identity_json,started_at) VALUES(?,?,?,?,?,?)",
                (token, anima, task_id, number, _json(identity), started),
            )
            db.execute(
                "UPDATE tasks SET current_attempt=?,ready=0,entry_json=? WHERE anima=? AND task_id=?",
                (token, _json(entry.model_dump()), anima, task_id),
            )
            return {**payload, "_attempt_token": token, "_attempt_number": number}

    def pause_claims(self, anima: str, *, paused: bool = True) -> None:
        """Durable offline-migration gate, checked in each claim transaction."""
        with self.transaction() as db:
            db.execute(
                "INSERT INTO task_claim_control VALUES(?,?) ON CONFLICT(anima) DO UPDATE SET paused=excluded.paused",
                (anima, int(paused)),
            )

    def get_input(self, anima: str, task_id: str) -> dict[str, Any] | None:
        if not self.has_database:
            return None
        with self.reader() as db:
            owner, resolved = self._resolve(db, anima, task_id)
            row = db.execute("SELECT input_json FROM tasks WHERE anima=? AND task_id=?", (owner, resolved)).fetchone()
            return json.loads(row[0]) if row and row[0] else None

    def set_identity(self, token: str, identity: dict[str, Any]) -> bool:
        with self.transaction() as db:
            row = db.execute(
                "SELECT identity_json FROM task_attempts WHERE token=? AND ended_at IS NULL", (token,)
            ).fetchone()
            if not row:
                return False
            merged = {**json.loads(row[0]), **identity}
            db.execute("UPDATE task_attempts SET identity_json=? WHERE token=?", (_json(merged), token))
            return True

    def update_attempt_meta(self, token: str, meta_patch: dict[str, Any]) -> bool:
        """Merge metadata into the task owned by the matching active attempt."""
        with self.transaction() as db:
            row = db.execute(
                "SELECT t.anima,t.task_id,t.entry_json FROM tasks t "
                "JOIN task_attempts a ON a.anima=t.anima AND a.task_id=t.task_id "
                "WHERE a.token=? AND a.ended_at IS NULL AND t.current_attempt=a.token",
                (token,),
            ).fetchone()
            if not row:
                return False
            entry = TaskEntry(**json.loads(row["entry_json"]))
            entry.meta = {**entry.meta, **meta_patch}
            db.execute(
                "UPDATE tasks SET entry_json=? WHERE anima=? AND task_id=? AND current_attempt=?",
                (_json(entry.model_dump()), row["anima"], row["task_id"], token),
            )
            return True

    def finish(
        self,
        token: str,
        *,
        status: str,
        stop_kind: str,
        summary: str | None = None,
        result_ref: str = "",
        wakeup: bool = True,
    ) -> bool:
        """End only the matching attempt. Incomplete work gets one durable wakeup.

        ``delegated`` work is owned by a subordinate and ``wakeup=False`` marks a
        pending the anima declared itself; neither needs a wakeup.
        """
        if status not in {"pending", "done", "cancelled", "delegated"}:
            raise ValueError(f"Invalid attempt outcome: {status}")
        with self.transaction() as db:
            row = db.execute(
                "SELECT t.*,a.token FROM tasks t JOIN task_attempts a ON a.token=t.current_attempt "
                "WHERE a.token=? AND a.ended_at IS NULL",
                (token,),
            ).fetchone()
            if not row:
                return False
            entry = TaskEntry(**json.loads(row["entry_json"]))
            if entry.status == "cancelled":
                status = "cancelled"
            entry.status = status
            entry.updated_at = now_iso()
            if summary is not None:
                entry.summary = summary
            entry.meta = {**entry.meta, "last_run_stop_kind": stop_kind, "last_attempt_token": token}
            if status != "pending":
                entry.meta.pop("waiting_for", None)
                db.execute("DELETE FROM task_waits WHERE anima=? AND task_id=?", (row["anima"], row["task_id"]))
            db.execute(
                "UPDATE task_attempts SET ended_at=?,stop_kind=?,result_ref=? WHERE token=?",
                (entry.updated_at, stop_kind, result_ref, token),
            )
            db.execute(
                "UPDATE tasks SET entry_json=?,current_attempt=NULL,ready=0 WHERE anima=? AND task_id=?",
                (_json(entry.model_dump()), row["anima"], row["task_id"]),
            )
            if status == "pending" and wakeup:
                db.execute(
                    "INSERT OR IGNORE INTO task_wakeups VALUES(?,?,?,?,?,NULL)",
                    (row["anima"], row["task_id"], token, stop_kind, entry.updated_at),
                )
            elif status == "done" and row["input_json"] and json.loads(row["input_json"]).get("reply_to"):
                db.execute(
                    "INSERT OR IGNORE INTO task_wakeups VALUES(?,?,?,?,?,NULL)",
                    (row["anima"], row["task_id"], token, "completion", entry.updated_at),
                )
            if status in _TERMINAL_STATUSES:
                db.execute("DELETE FROM task_leases WHERE anima=? AND task_id=?", (row["anima"], row["task_id"]))
                self._satisfy_task_waits(db, row["anima"], row["task_id"])
            elif status == "pending":
                self._wake_if_ref_ended(db, row["anima"], row["task_id"])
            return True

    def active_attempts(self, anima: str) -> list[dict[str, Any]]:
        if not self.has_database:
            return []
        with self.reader() as db:
            return [
                dict(row)
                for row in db.execute("SELECT * FROM task_attempts WHERE anima=? AND ended_at IS NULL", (anima,))
            ]

    def wakeups(self, anima: str) -> list[dict[str, Any]]:
        if not self.has_database:
            return []
        with self.reader() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM task_wakeups WHERE anima=? AND acknowledged_at IS NULL ORDER BY created_at", (anima,)
                )
            ]

    def acknowledge_wakeup(self, anima: str, token: str) -> None:
        with self.transaction() as db:
            db.execute(
                "UPDATE task_wakeups SET acknowledged_at=? WHERE anima=? AND attempt_token=?",
                (now_iso(), anima, token),
            )

    def compact(self, anima: str) -> int:
        with self.transaction() as db:
            cursor = db.execute(
                "UPDATE tasks SET archived=1 WHERE anima=? AND archived=0 AND current_attempt IS NULL "
                "AND json_extract(entry_json,'$.status') IN ('done','cancelled')",
                (anima,),
            )
            return cursor.rowcount

    def reference_records(self, anima: str) -> dict[str, dict[str, Any]]:
        """Current unfinished task references, including their execution inputs."""
        if not self.has_database:
            return {}
        with self.reader() as db:
            rows = db.execute(
                "SELECT task_id,entry_json,input_json FROM tasks WHERE anima=? AND archived=0 "
                "AND json_extract(entry_json,'$.status') NOT IN ('done','cancelled')",
                (anima,),
            )
            return {
                row["task_id"]: {
                    "entry": json.loads(row["entry_json"]),
                    "input": json.loads(row["input_json"]) if row["input_json"] else None,
                }
                for row in rows
            }

    def rewrite_references(
        self,
        anima: str,
        transform: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Update idle task references atomically without republishing work.

        The transform may change reference fields, but not ownership, ID,
        status, or immutable user instructions. Changed active attempts abort
        the entire operation. Readiness and attempt history remain untouched.
        """
        changes = []
        with self.transaction() as db:
            for task_id, before in self.reference_records(anima).items():
                after = transform(json.loads(_json(before)))
                if before == after:
                    continue
                for field in ("task_id", "assignee", "status", "original_instruction"):
                    if after["entry"].get(field) != before["entry"].get(field):
                        raise ValueError(f"Reference rewrite cannot change {field}")
                if (after["input"] or {}).get("task_id") != (before["input"] or {}).get("task_id"):
                    raise ValueError("Reference rewrite cannot change input task ID")
                if db.execute(
                    "SELECT current_attempt FROM tasks WHERE anima=? AND task_id=?", (anima, task_id)
                ).fetchone()[0]:
                    raise RuntimeError("Cannot rewrite references for an active task attempt")
                TaskEntry(**after["entry"])
                db.execute(
                    "UPDATE tasks SET entry_json=?,input_json=? WHERE anima=? AND task_id=?",
                    (
                        _json(after["entry"]),
                        _json(after["input"]) if after["input"] is not None else None,
                        anima,
                        task_id,
                    ),
                )
                changes.append({"task_id": task_id, "before": before, "after": after})
        return changes

    def maintenance_status(self, anima: str) -> dict[str, Any]:
        """Expose counts for an operator without dumping task instructions."""
        if not self.has_database:
            return {
                "anima": anima,
                "quiesced": False,
                "invalid_import_rows": 0,
                "active_attempts": 0,
                "owned_tasks": 0,
                "ready_tasks": 0,
            }
        with self.reader() as db:
            gate = db.execute("SELECT paused FROM task_claim_control WHERE anima=?", (anima,)).fetchone()
            imported = db.execute("SELECT report_json FROM task_imports WHERE anima=?", (anima,)).fetchone()
            return {
                "anima": anima,
                "quiesced": bool(gate and gate[0]),
                "invalid_import_rows": json.loads(imported[0]).get("invalid_rows", 0) if imported else 0,
                "active_attempts": db.execute(
                    "SELECT COUNT(*) FROM task_attempts WHERE anima=? AND ended_at IS NULL", (anima,)
                ).fetchone()[0],
                "owned_tasks": db.execute("SELECT COUNT(*) FROM tasks WHERE anima=?", (anima,)).fetchone()[0],
                "ready_tasks": db.execute("SELECT COUNT(*) FROM tasks WHERE anima=? AND ready=1", (anima,)).fetchone()[
                    0
                ],
            }

    def export(self, anima_dir: Path, *, destination: Path | None = None, descriptors: bool = False) -> int:
        """Produce a current rollback/export view; never replay old completed work."""
        from core.platform.atomic_io import atomic_write_text

        target_dir = destination or anima_dir
        with self.transaction() as db:
            if descriptors and self.active_attempts(anima_dir.name):
                raise RuntimeError("Cannot export runnable descriptors while attempts are active")
            entries = self.read(anima_dir.name, archived=True)
            payloads = (
                db.execute(
                    "SELECT task_id,input_json FROM tasks WHERE anima=? AND ready=1 AND archived=0 "
                    "AND current_attempt IS NULL AND json_extract(entry_json,'$.status')='pending'",
                    (anima_dir.name,),
                ).fetchall()
                if descriptors
                else []
            )
            pending = target_dir / "state" / "pending"
            if descriptors and pending.exists() and any(pending.iterdir()):
                raise FileExistsError("Export requires an empty pending directory")
            for row in payloads:
                task_id = row["task_id"]
                if Path(task_id).name != task_id or task_id in {".", ".."} or "\\" in task_id:
                    raise ValueError("Task ID cannot be used as a legacy descriptor filename")
            target = target_dir / "state" / "task_queue.jsonl"
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(target, "".join(_json(entry.model_dump()) + "\n" for entry in entries.values()))
            if descriptors:
                pending.mkdir(parents=True, exist_ok=True)
                for row in payloads:
                    atomic_write_text(pending / f"{row['task_id']}.json", row["input_json"] + "\n")
                # Retain inputs for non-runnable unfinished work without publishing it.
                inputs = [
                    dict(row)
                    for row in db.execute(
                        "SELECT task_id,input_json,ready FROM tasks WHERE anima=? AND input_json IS NOT NULL",
                        (anima_dir.name,),
                    )
                ]
                atomic_write_text(target_dir / "state" / "task_inputs_export.json", _json(inputs) + "\n")
            return len(entries)

    def transfer_anima_tasks(self, source: str, target: str, mapping: dict[str, str], transform) -> dict[str, Any]:
        """Move task ownership and references atomically after workers are quiesced.

        Inputs, archived records, attempt tokens/history, aliases and durable
        wakeups move together. A live claim on any changed task rejects the
        entire transaction; legacy interchange files remain untouched.
        """
        if source == target or len(set(mapping.values())) != len(mapping):
            raise ValueError("Invalid task ownership transfer")
        moved: list[str] = []
        updated: set[str] = set()
        with self.transaction() as db:
            if db.execute(
                "SELECT 1 FROM task_attempts WHERE anima IN (?,?) AND ended_at IS NULL", (source, target)
            ).fetchone():
                raise ValueError("Cannot merge an owner with an active attempt")
            rows = db.execute("SELECT * FROM tasks").fetchall()
            changes = []
            for row in rows:
                owner, old_id = row["anima"], row["task_id"]
                entry = json.loads(row["entry_json"])
                payload = json.loads(row["input_json"]) if row["input_json"] is not None else None
                rewritten = transform(owner, entry)
                rewritten_input = transform(owner, payload) if payload is not None else None
                if owner == source:
                    if old_id not in mapping:
                        raise ValueError(f"Missing task ID mapping: {old_id}")
                    new_id = mapping[old_id]
                    if db.execute("SELECT 1 FROM tasks WHERE anima=? AND task_id=?", (target, new_id)).fetchone():
                        raise ValueError(f"Conflicting canonical target task: {new_id}")
                else:
                    new_id = old_id
                if owner != source and rewritten == entry and rewritten_input == payload:
                    continue
                if (
                    row["current_attempt"]
                    or db.execute(
                        "SELECT 1 FROM task_attempts WHERE anima=? AND task_id=? AND ended_at IS NULL", (owner, old_id)
                    ).fetchone()
                ):
                    raise ValueError(f"Cannot merge a task with an active attempt: {owner}/{old_id}")
                rewritten["task_id"] = new_id
                TaskEntry(**rewritten)
                changes.append((row, new_id, rewritten, rewritten_input))
            for row, new_id, entry, payload in changes:
                owner, old_id = row["anima"], row["task_id"]
                new_owner = target if owner == source else owner
                db.execute(
                    "UPDATE tasks SET anima=?,task_id=?,entry_json=?,input_json=? WHERE anima=? AND task_id=?",
                    (new_owner, new_id, _json(entry), _json(payload) if payload is not None else None, owner, old_id),
                )
                updated.add(new_owner)
                if owner == source:
                    moved.append(new_id)
                    for table in ("task_attempts", "task_wakeups", "task_aliases", "task_leases"):
                        db.execute(
                            f"UPDATE {table} SET anima=?,task_id=? WHERE anima=? AND task_id=?",
                            (target, new_id, source, old_id),
                        )
                    for attempt in db.execute(
                        "SELECT token,result_ref FROM task_attempts WHERE anima=? AND task_id=?", (target, new_id)
                    ).fetchall():
                        ref = attempt["result_ref"] or ""
                        old_prefix = f"state/task_results/{old_id}/"
                        if ref.startswith(old_prefix):
                            db.execute(
                                "UPDATE task_attempts SET result_ref=? WHERE token=?",
                                (f"state/task_results/{new_id}/" + ref[len(old_prefix) :], attempt["token"]),
                            )
            # Source-owned aliases are references, not independent execution rows.
            for row in db.execute("SELECT * FROM task_aliases WHERE viewer=?", (source,)).fetchall():
                alias = mapping.get(row["alias"], row["alias"])
                existing = db.execute(
                    "SELECT anima,task_id FROM task_aliases WHERE viewer=? AND alias=?", (target, alias)
                ).fetchone()
                if existing and tuple(existing) != (row["anima"], row["task_id"]):
                    raise ValueError(f"Conflicting target task alias: {alias}")
                if db.execute("SELECT 1 FROM tasks WHERE anima=? AND task_id=?", (target, alias)).fetchone():
                    raise ValueError(f"Task alias conflicts with target execution: {alias}")
                db.execute(
                    "INSERT OR IGNORE INTO task_aliases(viewer,alias,anima,task_id) VALUES(?,?,?,?)",
                    (target, alias, row["anima"], row["task_id"]),
                )
                db.execute("DELETE FROM task_aliases WHERE viewer=? AND alias=?", (source, row["alias"]))
        return {
            "source_tasks_recreated": sorted(moved),
            "task_store_owners_updated": sorted(updated),
            "task_queue_files_updated": [],
        }

    def backup(self, destination: Path) -> None:
        """SQLite backup includes committed WAL data and refuses overwrites."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        with self._connect() as source:
            target = sqlite3.connect(destination)
            try:
                source.backup(target)
            finally:
                target.close()

    def import_legacy(self, anima_dir: Path) -> dict[str, Any]:
        """One-time transactional import; preserve originals for verification.

        Active/ambiguous legacy leases must be drained by the migration caller.
        Ledger-only pending work stays unscheduled, rather than being resurrected.
        """
        anima = anima_dir.name
        with self.reader() as reader:
            prior = reader.execute("SELECT report_json FROM task_imports WHERE anima=?", (anima,)).fetchone()
            if prior:
                return json.loads(prior[0])
        with self.transaction() as db:
            prior = db.execute("SELECT report_json FROM task_imports WHERE anima=?", (anima,)).fetchone()
            if prior:
                return json.loads(prior[0])
            entries: dict[str, dict[str, Any]] = {}
            archived_ids: set[str] = set()
            errors = 0
            non_task_rows = 0
            for filename in ("task_queue_archive.jsonl", "task_queue.jsonl"):
                path = anima_dir / "state" / filename
                if not path.exists():
                    continue
                for line in path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        raw = json.loads(line)
                        if (
                            isinstance(raw, dict)
                            and "task_id" not in raw
                            and raw.get("type") == "heartbeat"
                            and raw.get("status") == "done"
                            and raw.get("id")
                            and raw.get("created_at")
                        ):
                            non_task_rows += 1
                            continue
                        task_id = str(raw["task_id"])
                        if raw.pop("_event", None) == "update":
                            if task_id in entries:
                                entries[task_id].update(raw)
                        else:
                            entries[task_id] = raw
                        if filename == "task_queue_archive.jsonl":
                            archived_ids.add(task_id)
                        else:
                            archived_ids.discard(task_id)
                    except (ValueError, TypeError, KeyError):
                        errors += 1
            descriptors: dict[str, dict[str, Any]] = {}
            ignored_artifacts = 0
            terminal_descriptors = 0
            terminal_ids = {
                task_id
                for task_id, raw in entries.items()
                if raw.get("status") in {"done", "completed", "cancelled"}
                or (task_id in archived_ids and raw.get("status") == "failed")
            }
            pending = anima_dir / "state" / "pending"
            if pending.exists():
                from core.platform.processing_lease import is_processing_lease_live, read_processing_lease

                for path in sorted(pending.rglob("*.json")):
                    # Historical API evidence and arbitrary backup trees are not
                    # scheduler inputs. Preserve them in place without parsing.
                    if path.parent not in {
                        pending,
                        *(pending / name for name in ("processing", "failed", "suppressed")),
                    }:
                        ignored_artifacts += 1
                        continue
                    if path.parent.name == "processing":
                        if read_processing_lease(path) is None:
                            raise RuntimeError(
                                f"Resolve missing or malformed legacy lease before migration: {path.name}"
                            )
                        if is_processing_lease_live(path, expected_anima=anima):
                            raise RuntimeError(f"Drain active legacy task before migration: {path.name}")
                    try:
                        payload = json.loads(path.read_text(encoding="utf-8"))
                        if (
                            isinstance(payload, dict)
                            and payload.get("task_type") in {"llm", "command"}
                            and payload.get("task_id")
                        ):
                            payload = dict(payload)
                            payload["_legacy_ready"] = path.parent == pending
                            task_id = str(payload["task_id"])
                            if task_id in terminal_ids:
                                # A terminal ledger wins over stale descriptors.
                                # Do not select one of conflicting historical inputs.
                                terminal_descriptors += 1
                                continue
                            previous = descriptors.get(task_id)
                            if previous is not None:
                                previous_input = {
                                    key: value for key, value in previous.items() if key != "_legacy_ready"
                                }
                                current_input = {key: value for key, value in payload.items() if key != "_legacy_ready"}
                                if previous_input != current_input:
                                    raise RuntimeError(
                                        f"Resolve conflicting legacy task descriptors before migration: {task_id}"
                                    )
                                # Duplicate files do not establish that an old attempt is safe to replay.
                                payload["_legacy_ready"] = payload["_legacy_ready"] and previous["_legacy_ready"]
                            descriptors[task_id] = payload
                    except (ValueError, OSError):
                        errors += 1
            imported = 0
            review_count = 0
            instruction_reconciliations = 0
            for task_id in entries.keys() | descriptors.keys():
                payload = descriptors.get(task_id)
                raw = entries.get(task_id)
                if raw is None and payload is not None:
                    raw = dict(
                        task_id=task_id,
                        ts=now_iso(),
                        updated_at=now_iso(),
                        source="anima",
                        assignee=anima,
                        original_instruction=payload.get("description", ""),
                        summary=payload.get("title", ""),
                        status="pending",
                        meta={"executor": "command" if payload.get("task_type") == "command" else "taskexec"},
                    )
                try:
                    assert raw is not None
                    if raw.get("status") == "completed":
                        raw = {**raw, "status": "done", "meta": {**raw.get("meta", {}), "legacy_status": "completed"}}
                    if (
                        payload is not None
                        and payload.get("description")
                        and raw.get("original_instruction") != payload["description"]
                    ):
                        raw = {
                            **raw,
                            "original_instruction": payload["description"],
                            "meta": {
                                **raw.get("meta", {}),
                                "legacy_original_instruction": raw.get("original_instruction", ""),
                            },
                        }
                        instruction_reconciliations += 1
                    archived_terminal = task_id in archived_ids and task_id in terminal_ids
                    if raw.get("status") in {"blocked", "failed", "in_progress"} and not archived_terminal:
                        raw = {
                            **raw,
                            "status": "pending",
                            "meta": {
                                **raw.get("meta", {}),
                                "migration_review": True,
                                "migration_review_reason": f"legacy_status:{raw.get('status')}",
                            },
                        }
                    elif payload and not payload.get("_legacy_ready") and raw.get("status") == "pending":
                        raw = {
                            **raw,
                            "meta": {
                                **raw.get("meta", {}),
                                "migration_review": True,
                                "migration_review_reason": "legacy_nonready_descriptor",
                            },
                        }
                    entry = TaskEntry(**raw)
                except (ValueError, TypeError):
                    errors += 1
                    continue
                self.apply(anima, entry.model_dump())
                if archived_terminal:
                    db.execute("UPDATE tasks SET archived=1,ready=0 WHERE anima=? AND task_id=?", (anima, task_id))
                if payload is not None and entry.status not in {"done", "cancelled", "delegated"}:
                    ready = bool(payload.pop("_legacy_ready", False)) and not entry.meta.get("migration_review")
                    db.execute(
                        "UPDATE tasks SET input_json=?,ready=? WHERE anima=? AND task_id=?",
                        (_json(payload), int(ready), anima, task_id),
                    )
                if entry.meta.get("migration_review"):
                    review_count += 1
                    db.execute(
                        "INSERT OR IGNORE INTO task_wakeups VALUES(?,?,?,?,?,NULL)",
                        (anima, task_id, f"migration-{task_id}", "migration_review", now_iso()),
                    )
                imported += 1
            report = {
                "tasks": imported,
                "invalid_rows": errors,
                "descriptors": len(descriptors),
                "review_required": review_count,
                "instruction_reconciliations": instruction_reconciliations,
                "non_task_rows": non_task_rows,
                "ignored_artifacts": ignored_artifacts,
                "terminal_descriptors": terminal_descriptors,
            }
            db.execute("INSERT INTO task_imports VALUES(?,?,?,?)", (anima, now_iso(), str(anima_dir), _json(report)))
            return report


def open_task_store(db_path: Path, *, read_only: bool) -> TaskStore:
    """Core/tasks API for opening TaskStore without bypassing its ownership."""
    return TaskStore.open(db_path, read_only=read_only)
