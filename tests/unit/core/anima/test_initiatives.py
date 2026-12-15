"""Initiative ledger (state/initiatives.jsonl) and the weekly evaluator."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest

from core.anima.initiatives import (
    MAX_OPEN,
    InitiativeError,
    InitiativeLedger,
    evaluate_initiatives,
    github_links,
    verdict_from_github_states,
)
from core.time_utils import now_local


def test_open_step_and_close_are_appended(tmp_path: Path) -> None:
    ledger = InitiativeLedger(tmp_path)
    record = ledger.open(objective="FAQ draft", evidence="https://example.com/q", trigger="weekly questions")
    assert record.state == "open"
    ledger.record_step(record.id, step="drafted FAQ", artifacts=["knowledge/faq.md"], next_step="ask sakura")
    ledger.record_step(record.id, step="sent to sakura", artifacts=["knowledge/faq.md"], state="done")

    lines = (tmp_path / "state" / "initiatives.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["op"] for line in lines] == ["open", "step", "step", "state"]

    folded = ledger.get(record.id)
    assert folded is not None
    assert folded.state == "done"
    assert folded.closed_at
    assert folded.artifacts == ["knowledge/faq.md"]
    assert folded.last_step == "sent to sakura"
    assert folded.next_step == "ask sakura"
    assert ledger.active() == []


def test_at_most_ten_open(tmp_path: Path) -> None:
    ledger = InitiativeLedger(tmp_path)
    ids = [ledger.open(objective=f"o{i}").id for i in range(MAX_OPEN)]
    with pytest.raises(InitiativeError):
        ledger.open(objective="one too many")
    ledger.record_step(ids[0], step="dropped", state="dropped")
    assert ledger.open(objective="fits again").state == "open"
    assert len(ledger.active()) == MAX_OPEN


def test_active_orders_open_before_waiting(tmp_path: Path) -> None:
    ledger = InitiativeLedger(tmp_path)
    first = ledger.open(objective="first")
    second = ledger.open(objective="second")
    ledger.record_step(first.id, step="asked", state="waiting")
    assert [r.id for r in ledger.active()] == [second.id, first.id]


def test_corrupt_lines_are_skipped(tmp_path: Path) -> None:
    ledger = InitiativeLedger(tmp_path)
    record = ledger.open(objective="kept")
    with ledger.path.open("a", encoding="utf-8") as fh:
        fh.write("{not json\n\n[1, 2]\n")
    ledger.record_step(record.id, step="still works")
    assert ledger.get(record.id).last_step == "still works"


def test_unknown_id_and_bad_values_raise(tmp_path: Path) -> None:
    ledger = InitiativeLedger(tmp_path)
    with pytest.raises(InitiativeError):
        ledger.record_step("ini-missing", step="x")
    record = ledger.open(objective="x")
    with pytest.raises(InitiativeError):
        ledger.record_step(record.id, step="x", state="finished")
    with pytest.raises(InitiativeError):
        ledger.evaluate(record.id, verdict="great", source="review")
    with pytest.raises(InitiativeError):
        ledger.open(objective="  ")


def test_acceptance_counts_recent_evaluations(tmp_path: Path) -> None:
    ledger = InitiativeLedger(tmp_path)
    a = ledger.open(objective="a")
    b = ledger.open(objective="b")
    ledger.open(objective="c")
    ledger.evaluate(a.id, verdict="accepted", source="review", by="sakura")
    ledger.evaluate(b.id, verdict="rejected", source="github")
    assert ledger.acceptance() == (1, 2)
    assert ledger.acceptance(now=now_local() + timedelta(days=40)) == (0, 0)


def test_github_links_and_state_mapping() -> None:
    links = github_links(
        [
            "https://github.com/Org/repo/pull/12",
            "see https://github.com/Org/repo/issues/7#issuecomment-1",
            "https://github.com/Org/repo/pull/12",
            "knowledge/x.md",
        ]
    )
    assert links == [("Org", "repo", "pull", 12), ("Org", "repo", "issues", 7)]
    assert verdict_from_github_states([("pull", "merged")]) == "accepted"
    assert verdict_from_github_states([("issues", "closed_completed")]) == "accepted"
    assert verdict_from_github_states([("issues", "closed_not_planned")]) == "rejected"
    assert verdict_from_github_states([("pull", "closed")]) == "rejected"
    assert verdict_from_github_states([("issues", "closed")]) is None
    assert verdict_from_github_states([("pull", "open"), ("issues", None)]) is None
    assert verdict_from_github_states([("pull", "closed"), ("pull", "merged")]) == "accepted"


def test_evaluator_maps_mocked_github_states(tmp_path: Path) -> None:
    ledger = InitiativeLedger(tmp_path)
    merged = ledger.open(objective="merged pr")
    ledger.record_step(merged.id, step="pr", artifacts=["https://github.com/o/r/pull/1"])
    not_planned = ledger.open(objective="not planned")
    ledger.record_step(not_planned.id, step="issue", artifacts=["https://github.com/o/r/issues/2"])
    still_open = ledger.open(objective="open pr")
    ledger.record_step(still_open.id, step="pr", artifacts=["https://github.com/o/r/pull/3"])
    reviewed = ledger.open(objective="reviewed")
    ledger.record_step(reviewed.id, step="pr", artifacts=["https://github.com/o/r/pull/4"])
    ledger.evaluate(reviewed.id, verdict="accepted", source="review", by="sakura")

    states = {1: "merged", 2: "closed_not_planned", 3: "open", 4: "closed"}
    calls: list[int] = []

    def lookup(owner: str, repo: str, kind: str, number: int) -> str | None:
        calls.append(number)
        return states[number]

    counts = evaluate_initiatives(tmp_path, github_state=lookup)
    assert counts["accepted"] == 1
    assert counts["rejected"] == 1
    assert 4 not in calls  # a reviewer's verdict is never re-graded
    records = ledger.load()
    assert records[merged.id].evaluation["verdict"] == "accepted"
    assert records[not_planned.id].evaluation["verdict"] == "rejected"
    assert records[still_open.id].evaluation is None
    assert records[reviewed.id].evaluation["source"] == "review"


def test_silence_is_not_a_verdict(tmp_path: Path, monkeypatch) -> None:
    ledger = InitiativeLedger(tmp_path)
    old = (now_local() - timedelta(days=30)).isoformat()
    monkeypatch.setattr("core.anima.initiatives.now_iso", lambda: old)
    quiet = ledger.open(objective="nobody reacted")
    ledger.record_step(quiet.id, step="published", artifacts=["faq.md"], state="done")
    counts = evaluate_initiatives(tmp_path, github_state=None)
    assert counts["unchanged"] == 1
    assert ledger.get(quiet.id).evaluation is None


def test_legacy_silence_is_excluded_but_review_and_github_stand(tmp_path: Path) -> None:
    ledger = InitiativeLedger(tmp_path)
    quiet = ledger.open(objective="old automatic vote")
    ledger.evaluate(quiet.id, verdict="ignored", source="no_signal")
    assert ledger.get(quiet.id).evaluation is None
    assert ledger.acceptance() == (0, 0)
    assert "no_signal" in ledger.path.read_text()
    explicit = ledger.open(objective="reviewed")
    ledger.evaluate(explicit.id, verdict="ignored", source="review")
    assert ledger.acceptance() == (0, 1)
    ledger.record_step(quiet.id, step="pr", artifacts=["https://github.com/o/r/pull/9"])
    counts = evaluate_initiatives(tmp_path, github_state=lambda *_: "merged")
    assert counts["accepted"] == 1
    assert ledger.get(quiet.id).evaluation["verdict"] == "accepted"


def test_evaluator_survives_lookup_errors(tmp_path: Path) -> None:
    ledger = InitiativeLedger(tmp_path)
    record = ledger.open(objective="x")
    ledger.record_step(record.id, step="pr", artifacts=["https://github.com/o/r/pull/5"])

    def boom(*_args) -> str | None:
        raise RuntimeError("network")

    counts = evaluate_initiatives(tmp_path, github_state=boom)
    assert counts["unchanged"] == 1


async def test_system_job_evaluates_every_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from server.supervisor._mgr_scheduler import SchedulerMixin

    seen: list[Path] = []

    def fake_evaluate(anima_dir: Path) -> dict[str, int]:
        seen.append(anima_dir)
        if anima_dir.name == "bad":
            raise RuntimeError("broken ledger")
        return {"accepted": 0, "rejected": 0, "ignored": 0, "unchanged": 0}

    monkeypatch.setattr("core.anima.initiatives.evaluate_initiatives", fake_evaluate)

    class _Harness(SchedulerMixin):
        def _iter_consolidation_targets(self):  # type: ignore[override]
            return [("bad", tmp_path / "bad"), ("good", tmp_path / "good")]

    await _Harness()._run_initiative_evaluation()
    assert [p.name for p in seen] == ["bad", "good"]
