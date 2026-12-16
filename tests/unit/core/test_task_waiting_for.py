from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from core.tasks.dispatch import publish_tasks, update_task
from core.tasks.queue import TaskQueueManager


@pytest.fixture
def anima_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ANIMAWORKS_DATA_DIR", str(tmp_path))
    directory = tmp_path / "animas" / "worker"
    (directory / "state").mkdir(parents=True)
    return directory


def payload(task_id: str, **fields) -> dict:
    return {
        "task_type": "llm",
        "task_id": task_id,
        "title": task_id,
        "description": f"Do {task_id}",
        **fields,
    }


def _snapshot(manager: TaskQueueManager, task_id: str) -> dict:
    with manager.store.reader() as db:
        row = db.execute(
            "SELECT entry_json,ready FROM tasks WHERE anima=? AND task_id=?",
            (manager.anima_dir.name, task_id),
        ).fetchone()
    entry = json.loads(row["entry_json"])
    return {"entry": entry, "ready": row["ready"]}


def _wait_count(manager: TaskQueueManager) -> int:
    with manager.store.reader() as db:
        return db.execute("SELECT COUNT(*) FROM task_waits WHERE anima=?", (manager.anima_dir.name,)).fetchone()[0]


def _handler(anima_dir: Path):
    from core.tooling.handler_skills import SkillsToolsMixin

    handler = object.__new__(SkillsToolsMixin)
    handler._anima_dir = anima_dir
    handler._anima_name = anima_dir.name
    handler._activity = MagicMock()
    return handler


def _declare_wait(manager: TaskQueueManager, task_id: str, waiting_for: dict) -> None:
    entry = update_task(manager, task_id, "pending", waiting_for=waiting_for)
    assert entry is not None


@pytest.mark.parametrize("terminal", ["done", "cancelled"])
def test_task_wait_resumes_on_terminal_update(anima_dir, terminal):
    manager = TaskQueueManager(anima_dir)
    publish_tasks(anima_dir, [payload("ref"), payload("waiter")])
    _declare_wait(manager, "waiter", {"kind": "task", "ref": "ref"})

    update_task(manager, "ref", terminal, summary="reference settled")

    resumed = _snapshot(manager, "waiter")
    assert resumed["ready"] == 1
    assert resumed["entry"]["meta"].get("waiting_for") is None
    assert _wait_count(manager) == 0
    assert "waiter" in {item["task_id"] for item in manager.store.pending("worker")}


def test_task_wait_resumes_when_reference_is_done(anima_dir):
    manager = TaskQueueManager(anima_dir)
    publish_tasks(anima_dir, [payload("ref"), payload("waiter")])
    _declare_wait(manager, "waiter", {"kind": "task", "ref": "ref"})

    waiting = _snapshot(manager, "waiter")
    assert waiting["ready"] == 0
    assert waiting["entry"]["meta"]["waiting_for"] == {"kind": "task", "ref": "ref"}
    assert _wait_count(manager) == 1

    attempt = manager.store.claim("worker", "ref", {"pid": 1})
    assert manager.store.finish(attempt["_attempt_token"], status="done", stop_kind="normal")

    resumed = _snapshot(manager, "waiter")
    assert resumed["ready"] == 1
    assert resumed["entry"]["meta"].get("waiting_for") is None
    assert _wait_count(manager) == 0
    assert "waiter" in {item["task_id"] for item in manager.store.pending("worker")}


def test_task_wait_resumes_when_reference_is_cancelled(anima_dir):
    manager = TaskQueueManager(anima_dir)
    publish_tasks(anima_dir, [payload("ref"), payload("waiter")])
    _declare_wait(manager, "waiter", {"kind": "task", "ref": "ref"})

    update_task(manager, "ref", "cancelled", summary="not needed")

    resumed = _snapshot(manager, "waiter")
    assert resumed["ready"] == 1
    assert _wait_count(manager) == 0


def test_task_wait_alias_reference_resolves_to_canonical(anima_dir):
    manager = TaskQueueManager(anima_dir)
    publish_tasks(anima_dir, [payload("ref"), payload("waiter")])
    manager.store.alias("worker", "alias-ref", "worker", "ref")
    _declare_wait(manager, "waiter", {"kind": "task", "ref": "alias-ref"})

    attempt = manager.store.claim("worker", "ref", {"pid": 1})
    assert manager.store.finish(attempt["_attempt_token"], status="done", stop_kind="normal")

    assert _snapshot(manager, "waiter")["ready"] == 1
    assert _wait_count(manager) == 0


def test_time_wait_resumes_only_after_until(anima_dir):
    manager = TaskQueueManager(anima_dir)
    publish_tasks(anima_dir, [payload("waiter")])
    past = (datetime.now(UTC) - timedelta(minutes=1)).isoformat()
    _declare_wait(manager, "waiter", {"kind": "time", "until": past})

    assert _snapshot(manager, "waiter")["entry"]["meta"]["waiting_for"] == {"kind": "time", "until": past}
    assert _snapshot(manager, "waiter")["ready"] == 0
    assert manager.store.satisfy_due_time_waits("worker", now=datetime.now(UTC)) == 1
    resumed = _snapshot(manager, "waiter")
    assert resumed["ready"] == 1
    assert resumed["entry"]["meta"].get("waiting_for") is None
    assert _wait_count(manager) == 0


def test_future_time_wait_is_left_alone(anima_dir):
    manager = TaskQueueManager(anima_dir)
    publish_tasks(anima_dir, [payload("waiter")])
    future = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    _declare_wait(manager, "waiter", {"kind": "time", "until": future})

    assert manager.store.satisfy_due_time_waits("worker", now=datetime.now(UTC)) == 0
    assert _snapshot(manager, "waiter")["ready"] == 0
    assert _wait_count(manager) == 1


def test_task_wait_can_name_a_reference_submitted_later(anima_dir):
    manager = TaskQueueManager(anima_dir)
    publish_tasks(anima_dir, [payload("waiter")])
    _declare_wait(manager, "waiter", {"kind": "task", "ref": "later"})

    publish_tasks(anima_dir, [payload("later")])
    attempt = manager.store.claim("worker", "later", {"pid": 1})
    assert manager.store.finish(attempt["_attempt_token"], status="done", stop_kind="normal")

    assert _snapshot(manager, "waiter")["ready"] == 1


def test_task_wait_without_saved_input_emits_wakeup(anima_dir):
    manager = TaskQueueManager(anima_dir)
    publish_tasks(anima_dir, [payload("ref")])
    manager.add_task(
        source="human",
        original_instruction="work without execution input",
        assignee="worker",
        summary="backlog work",
        task_id="waiter",
    )
    _declare_wait(manager, "waiter", {"kind": "task", "ref": "ref"})

    attempt = manager.store.claim("worker", "ref", {"pid": 1})
    assert manager.store.finish(attempt["_attempt_token"], status="done", stop_kind="normal")

    assert _snapshot(manager, "waiter")["ready"] == 0
    wakeups = manager.store.wakeups("worker")
    assert [row["reason"] for row in wakeups] == ["wait_satisfied"]
    assert wakeups[0]["task_id"] == "waiter"


@pytest.mark.parametrize("kind", ["message", "external"])
def test_message_and_external_waits_only_record_the_reason(anima_dir, kind):
    manager = TaskQueueManager(anima_dir)
    publish_tasks(anima_dir, [payload("waiter")])
    _declare_wait(manager, "waiter", {"kind": kind, "ref": "someone"})

    waiting = _snapshot(manager, "waiter")
    assert waiting["ready"] == 0
    assert waiting["entry"]["meta"]["waiting_for"]["kind"] == kind
    assert _wait_count(manager) == 0


def test_done_clears_wait_and_late_reference_has_no_effect(anima_dir):
    manager = TaskQueueManager(anima_dir)
    publish_tasks(anima_dir, [payload("ref"), payload("waiter")])
    _declare_wait(manager, "waiter", {"kind": "task", "ref": "ref"})

    update_task(manager, "waiter", "done", summary="finished manually")
    assert _wait_count(manager) == 0
    assert _snapshot(manager, "waiter")["entry"]["meta"].get("waiting_for") is None

    attempt = manager.store.claim("worker", "ref", {"pid": 1})
    assert manager.store.finish(attempt["_attempt_token"], status="done", stop_kind="normal")
    assert _snapshot(manager, "waiter")["entry"]["status"] == "done"
    assert _snapshot(manager, "waiter")["ready"] == 0


def test_wait_can_be_declared_after_returning_a_terminal_task_to_pending(anima_dir):
    manager = TaskQueueManager(anima_dir)
    publish_tasks(anima_dir, [payload("ref"), payload("waiter")])
    update_task(manager, "waiter", "done", summary="finished")
    update_task(manager, "waiter", "cancelled", summary="withdrawn")

    _declare_wait(manager, "waiter", {"kind": "task", "ref": "ref"})
    waiting = _snapshot(manager, "waiter")
    assert waiting["entry"]["status"] == "pending"
    assert waiting["entry"]["meta"]["waiting_for"] == {"kind": "task", "ref": "ref"}
    assert waiting["ready"] == 0
    assert _wait_count(manager) == 1

    attempt = manager.store.claim("worker", "ref", {"pid": 1})
    assert manager.store.finish(attempt["_attempt_token"], status="done", stop_kind="normal")
    assert _snapshot(manager, "waiter")["ready"] == 1


def test_done_with_waiting_for_is_invalid_and_does_not_mutate(anima_dir):
    manager = TaskQueueManager(anima_dir)
    publish_tasks(anima_dir, [payload("ref"), payload("waiter")])
    before = _snapshot(manager, "waiter")

    response = json.loads(
        _handler(anima_dir)._handle_update_task(
            {
                "task_id": "waiter",
                "status": "done",
                "waiting_for": {"kind": "task", "ref": "ref"},
            }
        )
    )

    assert response["error_type"] == "InvalidArguments"
    assert _snapshot(manager, "waiter") == before
    assert _wait_count(manager) == 0


def test_list_tasks_and_alias_projection_expose_waiting_for(tmp_path, monkeypatch):
    monkeypatch.setenv("ANIMAWORKS_DATA_DIR", str(tmp_path))
    animas = tmp_path / "animas"
    requester_dir = animas / "requester"
    owner_dir = animas / "owner"
    for directory in (requester_dir, owner_dir):
        (directory / "state").mkdir(parents=True)
    owner = TaskQueueManager(owner_dir)
    owner.submit(
        {
            "task_type": "llm",
            "task_id": "work",
            "title": "Work",
            "description": "Do work",
            "reply_to": "requester",
            "relay_chain": ["requester"],
        }
    )
    _declare_wait(owner, "work", {"kind": "task", "ref": "other"})
    owner.store.alias("requester", "work-alias", "owner", "work")

    requester = TaskQueueManager(requester_dir)
    alias = requester.store.read("requester")["work-alias"]
    assert alias.meta["waiting_for"] == {"kind": "task", "ref": "other"}
    batch = json.loads(_handler(requester_dir)._handle_list_tasks({"task_ids": ["work-alias", "missing"]}))
    assert len(batch) == 1 and batch[0]["status"] == "delegated"
    assert batch[0]["meta"]["delegated_to"] == "owner" and "executable" not in batch[0]

    listed = json.loads(_handler(requester_dir)._handle_list_tasks({"detail": False}))
    item = next(entry for entry in listed if entry["task_id"] == "work-alias")
    assert item["waiting_for"] == {"kind": "task", "ref": "other"}


def test_waiting_label_formats_time_readably():
    from core.tasks.waiting import waiting_label

    label = waiting_label({"kind": "time", "until": "2026-10-20T09:00:00+09:00"})
    assert "10/20 09:00" in label


def _declare_inside_attempt(manager: TaskQueueManager, task_id: str, waiting_for: dict) -> None:
    """The real flow: the running TaskExec declares the wait, then its attempt ends pending."""
    attempt = manager.store.claim("worker", task_id, {"pid": 1})
    _declare_wait(manager, task_id, waiting_for)
    assert manager.store.finish(attempt["_attempt_token"], status="pending", stop_kind="normal", wakeup=False)


def test_wait_declared_inside_attempt_survives_finish(anima_dir):
    manager = TaskQueueManager(anima_dir)
    publish_tasks(anima_dir, [payload("ref"), payload("waiter")])
    _declare_inside_attempt(manager, "waiter", {"kind": "task", "ref": "ref"})

    assert _wait_count(manager) == 1
    assert _snapshot(manager, "waiter")["entry"]["meta"]["waiting_for"]["kind"] == "task"

    update_task(manager, "ref", "done", summary="settled")
    assert _snapshot(manager, "waiter")["ready"] == 1
    assert _wait_count(manager) == 0


def test_reference_ending_during_waiter_attempt_resumes_at_finish(anima_dir):
    manager = TaskQueueManager(anima_dir)
    publish_tasks(anima_dir, [payload("ref"), payload("waiter")])
    attempt = manager.store.claim("worker", "waiter", {"pid": 1})
    _declare_wait(manager, "waiter", {"kind": "task", "ref": "ref"})
    update_task(manager, "ref", "done", summary="settled early")
    assert _wait_count(manager) == 1

    assert manager.store.finish(attempt["_attempt_token"], status="pending", stop_kind="normal", wakeup=False)
    assert _snapshot(manager, "waiter")["ready"] == 1
    assert _wait_count(manager) == 0


def test_wait_on_already_ended_reference_resumes_at_once(anima_dir):
    manager = TaskQueueManager(anima_dir)
    publish_tasks(anima_dir, [payload("ref"), payload("waiter")])
    update_task(manager, "ref", "done", summary="already settled")

    _declare_wait(manager, "waiter", {"kind": "task", "ref": "ref"})
    assert _snapshot(manager, "waiter")["ready"] == 1
    assert _wait_count(manager) == 0


def test_time_wait_is_not_woken_while_attempt_runs(anima_dir):
    manager = TaskQueueManager(anima_dir)
    publish_tasks(anima_dir, [payload("waiter")])
    past = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()
    attempt = manager.store.claim("worker", "waiter", {"pid": 1})
    _declare_wait(manager, "waiter", {"kind": "time", "ref": "later", "until": past})
    assert manager.store.satisfy_due_time_waits("worker") == 0
    assert _wait_count(manager) == 1
    assert manager.store.finish(attempt["_attempt_token"], status="pending", stop_kind="normal", wakeup=False)
    assert manager.store.satisfy_due_time_waits("worker") == 1
    assert _snapshot(manager, "waiter")["ready"] == 1


@pytest.mark.parametrize("trigger", ["cron", "cron:review"])
def test_cron_does_not_enqueue_current_work(anima_dir, trigger):
    handler = _handler(anima_dir)
    handler._trigger = trigger
    result = json.loads(handler._handle_submit_tasks({"batch_id": "now", "tasks": [payload("review")]}))
    assert result["error_type"] == "InvalidArguments"
    assert not TaskQueueManager(anima_dir).store.read(anima_dir.name)


def test_cron_waits_atomically_and_only_wakes_once(anima_dir, monkeypatch):
    handler = _handler(anima_dir)
    handler._trigger = "cron:daily"
    wake = MagicMock()
    monkeypatch.setattr("core.tasks.wake.request_wake", wake)
    later = datetime.now(UTC) + timedelta(hours=1)
    wait = {"kind": "time", "until": later.isoformat()}
    args = {"batch_id": "next", "tasks": [payload("later", waiting_for=wait)]}
    result = json.loads(handler._handle_submit_tasks(args))
    assert result["status"] == "submitted", result
    wake.assert_not_called()
    manager = TaskQueueManager(anima_dir)
    assert _snapshot(manager, "later")["ready"] == 0
    assert _snapshot(manager, "later")["entry"]["meta"]["waiting_for"] == wait
    assert "waiting_for" not in manager.store.get_input(anima_dir.name, "later")
    assert manager.store.satisfy_due_time_waits(anima_dir.name, now=later) == 1
    assert _snapshot(manager, "later")["ready"] == 1
    handler._handle_submit_tasks(args)
    assert _snapshot(manager, "later")["ready"] == 1
    assert _wait_count(manager) == 0


@pytest.mark.parametrize(
    "wait",
    [{"kind": "time", "until": "2000-01-01T00:00:00Z"}, {"kind": "message", "ref": ""}, {"kind": "task", "ref": "bad"}],
)
def test_invalid_wait_rejects_whole_cron_batch(anima_dir, wait):
    handler = _handler(anima_dir)
    handler._trigger = "cron:review"
    tasks = [payload("first", waiting_for={"kind": "external", "ref": "CI complete"}), payload("bad", waiting_for=wait)]
    assert json.loads(handler._handle_submit_tasks({"batch_id": "q", "tasks": tasks}))["status"] == "error"
    assert not TaskQueueManager(anima_dir).store.read(anima_dir.name)


@pytest.mark.parametrize("code", [0, 7])
def test_job_exit_wakes_once_after_finish(anima_dir, code):
    import time

    from scripts.aw_job import start

    manager = TaskQueueManager(anima_dir)
    publish_tasks(anima_dir, [payload("waiter")])
    store = manager.store
    attempt = store.claim("worker", "waiter", {"pid": 1})
    wait = start(anima_dir, ["sh", "-c", f"echo ready; exit {code}"])
    jobs = anima_dir / "state/jobs"
    job = jobs / wait["ref"][4:]
    _declare_wait(manager, "waiter", wait)
    for _ in range(200):
        if (job / "exit").exists():
            break
        time.sleep(0.01)
    assert (job / "exit").read_text().strip() == str(code)
    assert (job / "output").read_text().strip() == "ready"
    assert store.satisfy_due_time_waits("worker", jobs=jobs) == 0
    assert store.finish(attempt["_attempt_token"], status="pending", stop_kind="normal", wakeup=False)
    assert store.satisfy_due_time_waits("worker", jobs=jobs) == 1
    assert store.satisfy_due_time_waits("worker", jobs=jobs) == 0
    assert _snapshot(manager, "waiter")["ready"] == 1
    resumed = store.claim("worker", "waiter", {"pid": 1})
    assert job.name in resumed["context"]


def test_job_deadline_and_invalid_ref(anima_dir):
    manager = TaskQueueManager(anima_dir)
    publish_tasks(anima_dir, [payload("waiter")])
    now = datetime.now(UTC)
    wait = {"kind": "external", "ref": "job:" + "a" * 32, "until": now.isoformat()}
    with pytest.raises(ValueError):
        _declare_wait(manager, "waiter", {**wait, "ref": "job:../bad"})
    _declare_wait(manager, "waiter", wait)
    assert manager.store.satisfy_due_time_waits("worker", now=now - timedelta(seconds=1)) == 0
    assert manager.store.satisfy_due_time_waits("worker", now=now) == 1


def test_readiness_and_dependencies_are_projected_without_alias_double_count(anima_dir):
    from core.tasks.board.view import list_board, summarize_board

    manager = TaskQueueManager(anima_dir)
    publish_tasks(
        anima_dir,
        [
            payload("start"),
            payload("follow", depends_on=["start"]),
            payload("manual", waiting_for={"kind": "external", "ref": "owner/repo#456"}),
            payload("reply", waiting_for={"kind": "message", "ref": "rin"}),
            payload("later", waiting_for={"kind": "task", "ref": "start"}),
        ],
    )
    manager.store.alias("boss", "tracking", "worker", "manual")
    rows = {row.task_id: row for row in list_board(manager.store, all_viewers=True)}
    assert rows["tracking"].readiness == "delegated"
    assert rows["tracking"].delegated_by == "boss"
    assert rows["manual"].readiness == "external"
    assert rows["manual"].column == "waiting" and not rows["manual"].waiting
    assert rows["follow"].blocked_by == ["start"]
    assert rows["follow"].readiness == rows["later"].readiness == "automatic"
    assert rows["start"].readiness == "ready"
    assert rows["reply"].readiness == "message"
    assert [r.task_id for r in list_board(manager.store, q="owner/repo#456")] == ["manual"]
    counts = summarize_board(manager.store, ["worker", "boss"])
    assert counts["total_active"] == counts["pending"] == 5
    assert counts["delegated"] == counts["ready"] == counts["message"] == counts["external"] == 1
    assert counts["automatic"] == 2
    update_task(manager, "start", "done")
    assert summarize_board(manager.store, ["worker"])["ready"] == 2
    listed = json.loads(_handler(anima_dir)._handle_list_tasks({"waiting": False}))
    assert {row["task_id"] for row in listed} == {"later", "follow"}


def test_reply_waits_link_only_internal_counterpart_or_thread_without_resuming(anima_dir):
    from core.anima.inbox import _message_wait_hint
    from core.schemas import Message

    manager = TaskQueueManager(anima_dir)
    publish_tasks(
        anima_dir,
        [
            payload("a-reply", waiting_for={"kind": "message", "ref": "rin"}),
            payload("b-thread", waiting_for={"kind": "message", "ref": "thread:abc"}),
            payload("c-unrelated", waiting_for={"kind": "message", "ref": "rin or sakura"}),
        ],
    )
    msg = Message(from_person="rin", to_person="worker", content="c-unrelated", reply_to="abc")
    hint = _message_wait_hint(anima_dir, [msg, msg])
    assert "a-reply" not in hint and "b-thread" in hint and "thread:abc" in hint
    assert "c-unrelated" not in hint
    assert not _message_wait_hint(anima_dir, [msg.model_copy(update={"source": "slack"})])
    assert not _message_wait_hint(anima_dir, [msg.model_copy(update={"type": "ack"})])
    assert not manager.store.pending("worker")
    assert "a-reply" not in manager.format_for_priming()


def test_sender_only_waits_stay_collapsed_and_exact_replies_win(anima_dir):
    from core.anima.inbox import _message_wait_hint
    from core.schemas import Message

    publish_tasks(
        anima_dir,
        [
            *(payload(f"other-{i}", waiting_for={"kind": "message", "ref": "rin"}) for i in range(12)),
            payload("root-reply", waiting_for={"kind": "message", "ref": "thread:root"}),
            payload("direct-reply", waiting_for={"kind": "message", "ref": "thread:direct"}),
            payload("separate", waiting_for={"kind": "message", "ref": "sora"}),
        ],
    )
    msg = Message(from_person="rin", to_person="worker", content="other-1")
    for _ in range(2):
        hint = _message_wait_hint(anima_dir, [msg, msg])
        assert '"rin": 12' in hint and "other-" not in hint and "root-reply" not in hint
    exact = msg.model_copy(update={"reply_to": "direct", "thread_id": "root"})
    mixed = _message_wait_hint(anima_dir, [exact, msg.model_copy(update={"from_person": "sora"})])
    assert "root-reply" in mixed and "direct-reply" in mixed
    assert "other-" not in mixed and '"rin":' not in mixed and '"sora": 1' in mixed
    rows = json.loads(_handler(anima_dir)._handle_list_tasks({"waiting_ref": "rin"}))
    assert {item["task_id"] for item in rows} == {f"other-{i}" for i in range(12)}
    update_task(TaskQueueManager(anima_dir), "root-reply", "done")
    assert "root-reply" not in _message_wait_hint(anima_dir, [exact])


def test_list_batch_reuses_fresh_entries_without_hiding_other_writers(anima_dir, monkeypatch):
    from core.tasks.board.tasks import TaskStore

    publish_tasks(anima_dir, [payload("a"), payload("b"), payload("c")])
    handler = _handler(anima_dir)
    handler._session_id = "run-1"
    calls = []
    original = TaskStore.read_selection

    def read(store, owner, ids):
        calls.append(ids)
        return original(store, owner, ids)

    monkeypatch.setattr(TaskStore, "read_selection", read)

    def query(**args):
        return json.loads(handler._handle_list_tasks(args))

    rows = query(task_ids=["b", "a", "b"])
    assert [row["task_id"] for row in rows] == ["b", "a"]
    assert all(row["executable"] and "original_instruction" not in row for row in rows)
    assert query(task_id="a")[0]["original_instruction"] == "Do a"
    assert [row["task_id"] for row in query(task_ids=["a", "c"], detail=True)] == ["a", "c"]
    assert calls == [["b", "a"], ["c"]]
    assert len(query()) == 3
    assert len(query(status="pending", waiting=False)) == 3
    assert query(task_id="b")[0]["status"] == "pending"
    assert calls[-1] is None and len(calls) == 3
    update_task(TaskQueueManager(anima_dir), "b", "done")
    assert query(task_id="b")[0]["status"] == "done"
    assert calls[-1] == ["b"]
    handler._session_id = "new"
    assert query(task_ids=["b"], status="pending") == []
    assert len(calls) == 5
    assert [row["task_id"] for row in query(task_ids=["b", "not-found", "c"], status="done")] == ["b"]
    for ids in ([], "abc", [None], ["a"] * 51):
        assert query(task_ids=ids)["error_type"] == "InvalidArguments"
    assert query(task_id="a", task_ids=["a"])["error_type"] == "InvalidArguments"


def test_batch_reads_owned_rows_together_and_rechecks_on_concurrent_commit(anima_dir, monkeypatch):
    from core.tasks.board.tasks import TaskStore

    publish_tasks(anima_dir, [payload(f"id-{i}") for i in range(10)])
    manager = TaskQueueManager(anima_dir)
    reader = TaskQueueManager(anima_dir, read_only=True)
    seen = reader.list_for_tool(["id-0"], "run", None)
    update = TaskStore.read_selection
    recorded = []

    def racing_read(store, owner, ids):
        if not recorded:
            update_task(manager, "id-0", "done")
        recorded.append(ids)
        return update(store, owner, ids)

    monkeypatch.setattr(TaskStore, "read_selection", racing_read)
    ids = [f"id-{i}" for i in range(10)]
    with monkeypatch.context() as patch:

        def no_single_lookup(*args):
            pytest.fail("Owned rows must use one batch")

        patch.setattr(reader.store, "get", no_single_lookup)
        after = reader.list_for_tool(ids, "run", seen)
    assert recorded == [ids[1:], ids]
    assert after.entries["id-0"].status == "done"
    with manager.store.transaction() as db:
        db.execute("UPDATE tasks SET archived=1 WHERE task_id='id-0'")
    assert "id-0" not in reader.list_for_tool(None, "run", after).entries
    assert reader.list_for_tool(["id-0"], "run", None).entries["id-0"].status == "done"


def test_wait_reference_persists_separately_from_condition(anima_dir):
    from core.tasks.waiting import normalize_waiting_for, waiting_target

    wait = {"kind": "external", "ref": "release checks", "pr": "https://github.com/Team/Repo/pull/123"}
    publish_tasks(anima_dir, [payload("release", waiting_for=wait), payload("another")])
    manager = TaskQueueManager(anima_dir)
    saved = manager.get_task_by_id("release").meta["waiting_for"]
    assert saved == {**wait, "pr": "team/repo#123"}
    assert "team/repo#123" in waiting_target(saved) and "release checks" in waiting_target(saved)
    assert normalize_waiting_for(saved, "pending") == saved
    assert normalize_waiting_for({"kind": "external", "ref": "PR #123"}, "pending") == {
        "kind": "external",
        "ref": "PR #123",
    }
    handler = _handler(anima_dir)
    updated = json.loads(
        handler._handle_update_task(
            {"task_id": "another", "status": "pending", "waiting_for": {"kind": "external", "pr": "team/repo#123"}}
        )
    )
    assert updated["meta"]["waiting_for"]["ref"] == "team/repo#123"
    assert {r["task_id"] for r in json.loads(handler._handle_list_tasks({"waiting_ref": "team/repo#123"}))} == {
        "release",
        "another",
    }
    assert not manager.store.pending("worker")
    for invalid in (
        {**wait, "ref": "team/repo#12"},
        {**wait, "pr": "#12"},
        {**wait, "pr": "https://other.test/Team/Repo/pull/123"},
        {**wait, "kind": "message"},
        {**wait, "ref": "job:" + "b" * 32},
        {"kind": "message", "ref": "thread:"},
    ):
        with pytest.raises(ValueError):
            normalize_waiting_for(invalid, "pending")


async def test_wait_changes_and_terminal_status_in_digest(anima_dir):
    from core.activity.logger import ActivityLogger
    from core.anima.heartbeat import _build_stale_task_scoreboard
    from core.anima.heartbeat_inputs import build_digest, task_snapshot
    from core.time_utils import now_local

    manager = TaskQueueManager(anima_dir)
    publish_tasks(
        anima_dir,
        [
            payload("waiter", waiting_for={"kind": "message", "ref": "alice"}),
            payload("clock", waiting_for={"kind": "time", "until": (now_local() + timedelta(days=1)).isoformat()}),
        ],
    )
    first = task_snapshot(manager.list_tasks())
    assert not _build_stale_task_scoreboard(anima_dir, "worker")
    _declare_wait(manager, "waiter", {"kind": "message", "ref": "bob"})
    second = task_snapshot(manager.list_tasks(), first)

    def digest(prev, curr):
        return build_digest(anima_dir, ActivityLogger(anima_dir), since=None, previous_tasks=prev, current_tasks=curr)

    change = digest(first, second)
    assert "alice" in change and "bob" in change and "clock" not in change
    assert "waiter" not in digest(second, second)
    update_task(manager, "waiter", "cancelled")
    manager.compact()
    closed = digest(second, task_snapshot(manager.list_tasks(), second))
    assert "cancelled" in closed and "waiter" in closed
    assert "cancelled" not in digest(second, None)


def test_manual_follow_up_is_bounded_and_rotates_without_auto_waits(anima_dir):
    from core.anima.heartbeat_inputs import task_snapshot
    from core.time_utils import now_local

    manager = TaskQueueManager(anima_dir)
    publish_tasks(
        anima_dir,
        [
            payload("a", waiting_for={"kind": "message", "ref": "alice"}),
            payload("b", waiting_for={"kind": "external", "ref": "some condition"}),
            payload("timer", waiting_for={"kind": "time", "until": (now_local() + timedelta(days=1)).isoformat()}),
        ],
    )
    tasks = manager.list_tasks()
    for task in tasks:
        task.updated_at = (now_local() - timedelta(days=2)).isoformat()
    first = task_snapshot(tasks, task_snapshot(tasks))
    assert [key for key in first if "reminded" in first[key]] == ["a"]
    second = task_snapshot(tasks, first)
    assert "reminded" in second["b"] and "reminded" not in second["timer"]
    assert second == task_snapshot(tasks, second)


async def test_batch_publish_and_priming_avoid_full_history_reads(anima_dir, monkeypatch):
    from core.memory.priming.channel_e import channel_e_pending_tasks
    from core.tasks.board.tasks import TaskStore

    reads = []
    original = TaskStore.read

    def track(self, anima, *, archived=False):
        reads.append(archived)
        return original(self, anima, archived=archived)

    monkeypatch.setattr(TaskStore, "read", track)
    publish_tasks(anima_dir, [payload(f"t{i}") for i in range(5)])
    manager = TaskQueueManager(anima_dir)
    _declare_wait(manager, "t2", {"kind": "message", "ref": "alice"})
    update_task(manager, "t3", "done", result="finished")
    assert not reads
    (anima_dir / "state" / "task_results").mkdir(exist_ok=True)
    assert "t1" not in await channel_e_pending_tasks(anima_dir)
    assert not reads
    assert "t1" in manager.format_for_priming()
    assert reads == [False]
