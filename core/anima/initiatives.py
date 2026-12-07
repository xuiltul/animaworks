from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Self-initiated work ledger (``state/initiatives.jsonl``).

The ledger is kept apart from the TaskStore so the stale-task scoreboard never
pushes an initiative to be cancelled. It is an append-only event log; the
current record of each initiative is the fold of its events:

- ``open``: a new initiative (objective, evidence link, trigger)
- ``step``: one step taken in a heartbeat (text, artifacts, next step/state)
- ``state``: open / waiting / done / dropped
- ``evaluate``: accepted / ignored / rejected, set by a reviewer or by the
  weekly evaluator. The anima never grades its own work.

Writers lock ``state/initiatives.lock`` and append one JSON line. Readers skip
corrupt lines, so a torn write never hides the rest of the ledger.
"""

import json
import logging
import re
import secrets
import shutil
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from core.platform.locks import locked_path
from core.time_utils import ensure_aware, now_iso, now_local

logger = logging.getLogger("animaworks.initiatives")

LEDGER_RELATIVE_PATH = Path("state") / "initiatives.jsonl"
MAX_OPEN = 10
STATES: tuple[str, ...] = ("open", "waiting", "done", "dropped")
ACTIVE_STATES = frozenset({"open", "waiting"})
VERDICTS: tuple[str, ...] = ("accepted", "ignored", "rejected")
REVIEW_SOURCE = "review"
IGNORE_AFTER_DAYS = 7
ACCEPTANCE_WINDOW_DAYS = 30
_MAX_TEXT = 500
_MAX_ARTIFACTS = 20
_MAX_STEPS_KEPT = 20
_GITHUB_URL_RE = re.compile(r"https?://github\.com/([\w.-]+)/([\w.-]+)/(pull|issues)/(\d+)")


class InitiativeError(ValueError):
    """An initiative operation was rejected (unknown id, full ledger, bad value)."""


@dataclass
class Initiative:
    """Current state of one initiative, folded from its events."""

    id: str
    objective: str = ""
    evidence: str = ""
    trigger: str = ""
    state: str = "open"
    next_step: str = ""
    steps: list[dict[str, Any]] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)
    evaluation: dict[str, Any] | None = None
    created_at: str = ""
    updated_at: str = ""
    closed_at: str = ""

    @property
    def last_step(self) -> str:
        return str(self.steps[-1].get("step", "")) if self.steps else ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "objective": self.objective,
            "evidence": self.evidence,
            "trigger": self.trigger,
            "state": self.state,
            "next_step": self.next_step,
            "steps": list(self.steps),
            "artifacts": list(self.artifacts),
            "evaluation": dict(self.evaluation) if self.evaluation else None,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "closed_at": self.closed_at,
        }


def _clip(value: Any, limit: int = _MAX_TEXT) -> str:
    return str(value or "").strip()[:limit]


def _clean_artifacts(values: Iterable[Any] | None) -> list[str]:
    cleaned: list[str] = []
    for value in values or []:
        text = _clip(value, 300)
        if text and text not in cleaned:
            cleaned.append(text)
    return cleaned[:_MAX_ARTIFACTS]


def _parse_ts(value: str) -> datetime | None:
    try:
        return ensure_aware(datetime.fromisoformat(value))
    except (TypeError, ValueError):
        return None


class InitiativeLedger:
    """Append-only ledger of one anima's self-initiated work."""

    def __init__(self, anima_dir: Path) -> None:
        self.anima_dir = Path(anima_dir)
        self.path = self.anima_dir / LEDGER_RELATIVE_PATH
        self._lock_path = self.path.with_suffix(".lock")

    # ── Reading ─────────────────────────────────────────────

    def _read_events(self) -> list[dict[str, Any]]:
        try:
            lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
        except FileNotFoundError:
            return []
        except OSError:
            logger.warning("Failed to read initiative ledger %s", self.path, exc_info=True)
            return []
        events: list[dict[str, Any]] = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and isinstance(event.get("id"), str) and event.get("op"):
                events.append(event)
        return events

    @staticmethod
    def _fold(events: list[dict[str, Any]]) -> dict[str, Initiative]:
        records: dict[str, Initiative] = {}
        for event in events:
            op = event.get("op")
            iid = event["id"]
            ts = str(event.get("ts") or "")
            if op == "open":
                records[iid] = Initiative(
                    id=iid,
                    objective=_clip(event.get("objective")),
                    evidence=_clip(event.get("evidence")),
                    trigger=_clip(event.get("trigger")),
                    next_step=_clip(event.get("next_step")),
                    created_at=ts,
                    updated_at=ts,
                )
                continue
            record = records.get(iid)
            if record is None:
                continue
            record.updated_at = ts or record.updated_at
            if op == "step":
                step = {
                    "ts": ts,
                    "step": _clip(event.get("step")),
                    "artifacts": _clean_artifacts(event.get("artifacts")),
                }
                record.steps.append(step)
                record.steps = record.steps[-_MAX_STEPS_KEPT:]
                for artifact in step["artifacts"]:
                    if artifact not in record.artifacts:
                        record.artifacts.append(artifact)
                if event.get("next_step") is not None:
                    record.next_step = _clip(event.get("next_step"))
                if event.get("trigger"):
                    record.trigger = _clip(event.get("trigger"))
            elif op == "state":
                state = event.get("state")
                if state in STATES:
                    record.state = state
                    record.closed_at = ts if state in {"done", "dropped"} else ""
            elif op == "evaluate":
                verdict = event.get("verdict")
                if verdict in VERDICTS:
                    record.evaluation = {
                        "verdict": verdict,
                        "note": _clip(event.get("note"), 300),
                        "source": _clip(event.get("source"), 40),
                        "by": _clip(event.get("by"), 80),
                        "ts": ts,
                    }
        return records

    def load(self) -> dict[str, Initiative]:
        """Return every initiative by id (never raises)."""
        try:
            return self._fold(self._read_events())
        except Exception:
            logger.warning("Failed to fold initiative ledger %s", self.path, exc_info=True)
            return {}

    def get(self, initiative_id: str) -> Initiative | None:
        return self.load().get(initiative_id)

    def active(self, limit: int | None = None) -> list[Initiative]:
        """Open initiatives first, then waiting ones; oldest first within each."""
        records = [r for r in self.load().values() if r.state in ACTIVE_STATES]
        records.sort(key=lambda r: (0 if r.state == "open" else 1, r.created_at))
        return records if limit is None else records[:limit]

    def acceptance(self, *, days: int = ACCEPTANCE_WINDOW_DAYS, now: datetime | None = None) -> tuple[int, int]:
        """Return (accepted, evaluated) over evaluations made in the last *days*."""
        cutoff = (now or now_local()) - timedelta(days=days)
        accepted = evaluated = 0
        for record in self.load().values():
            evaluation = record.evaluation
            if not evaluation:
                continue
            ts = _parse_ts(str(evaluation.get("ts") or ""))
            if ts is not None and ts < cutoff:
                continue
            evaluated += 1
            if evaluation.get("verdict") == "accepted":
                accepted += 1
        return accepted, evaluated

    # ── Writing ─────────────────────────────────────────────

    def _append(self, event: dict[str, Any]) -> None:
        event = {"ts": now_iso(), **event}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event, ensure_ascii=False)
        with locked_path(self._lock_path), self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()

    def _new_id(self, existing: dict[str, Initiative]) -> str:
        stamp = now_local().strftime("%m%d")
        while True:
            candidate = f"ini-{stamp}-{secrets.token_hex(2)}"
            if candidate not in existing:
                return candidate

    def open(
        self,
        *,
        objective: str,
        evidence: str = "",
        trigger: str = "",
        next_step: str = "",
    ) -> Initiative:
        """Register a new initiative; at most ``MAX_OPEN`` may be open or waiting."""
        objective = _clip(objective)
        if not objective:
            raise InitiativeError("objective is required to open an initiative")
        existing = self.load()
        active = [r for r in existing.values() if r.state in ACTIVE_STATES]
        if len(active) >= MAX_OPEN:
            ids = ", ".join(r.id for r in active)
            raise InitiativeError(f"{MAX_OPEN} initiatives are already open ({ids}); close one first")
        initiative_id = self._new_id(existing)
        self._append(
            {
                "op": "open",
                "id": initiative_id,
                "objective": objective,
                "evidence": _clip(evidence),
                "trigger": _clip(trigger),
                "next_step": _clip(next_step),
            }
        )
        return self.load()[initiative_id]

    def record_step(
        self,
        initiative_id: str,
        *,
        step: str,
        artifacts: Iterable[Any] | None = None,
        next_step: str | None = None,
        trigger: str | None = None,
        state: str | None = None,
    ) -> Initiative:
        """Append one step and optionally move the initiative to a new state."""
        record = self.get(initiative_id)
        if record is None:
            raise InitiativeError(f"unknown initiative: {initiative_id}")
        if state is not None and state not in STATES:
            raise InitiativeError(f"state must be one of {', '.join(STATES)}")
        event: dict[str, Any] = {
            "op": "step",
            "id": initiative_id,
            "step": _clip(step),
            "artifacts": _clean_artifacts(artifacts),
        }
        if next_step is not None:
            event["next_step"] = _clip(next_step)
        if trigger:
            event["trigger"] = _clip(trigger)
        self._append(event)
        if state is not None and state != record.state:
            self._append({"op": "state", "id": initiative_id, "state": state})
        return self.load()[initiative_id]

    def evaluate(
        self,
        initiative_id: str,
        *,
        verdict: str,
        note: str = "",
        source: str,
        by: str = "",
    ) -> Initiative:
        """Record an evaluation from a reviewer or the weekly evaluator."""
        if verdict not in VERDICTS:
            raise InitiativeError(f"verdict must be one of {', '.join(VERDICTS)}")
        if self.get(initiative_id) is None:
            raise InitiativeError(f"unknown initiative: {initiative_id}")
        self._append(
            {
                "op": "evaluate",
                "id": initiative_id,
                "verdict": verdict,
                "note": _clip(note, 300),
                "source": _clip(source, 40),
                "by": _clip(by, 80),
            }
        )
        return self.load()[initiative_id]


# ── Weekly evaluation ───────────────────────────────────────

GithubStateLookup = Callable[[str, str, str, int], str | None]


def github_links(values: Iterable[str]) -> list[tuple[str, str, str, int]]:
    """Return (owner, repo, kind, number) for each GitHub Issue/PR URL in *values*."""
    links: list[tuple[str, str, str, int]] = []
    for value in values:
        for owner, repo, kind, number in _GITHUB_URL_RE.findall(str(value)):
            link = (owner, repo, kind, int(number))
            if link not in links:
                links.append(link)
    return links


def gh_issue_state(owner: str, repo: str, kind: str, number: int) -> str | None:
    """Return merged / closed_completed / closed_not_planned / closed / open via ``gh``.

    Returns ``None`` when ``gh`` is missing or the lookup fails.
    """
    del kind  # the issues endpoint answers for both Issues and PRs
    gh = shutil.which("gh")
    if gh is None:
        return None
    try:
        proc = subprocess.run(
            [
                gh,
                "api",
                f"repos/{owner}/{repo}/issues/{number}",
                "--jq",
                "{state: .state, state_reason: .state_reason, merged_at: .pull_request.merged_at}",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        logger.debug("gh lookup failed for %s/%s#%d", owner, repo, number, exc_info=True)
        return None
    if proc.returncode != 0:
        return None
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return None
    if data.get("merged_at"):
        return "merged"
    if data.get("state") != "closed":
        return "open"
    reason = data.get("state_reason")
    if reason == "completed":
        return "closed_completed"
    if reason == "not_planned":
        return "closed_not_planned"
    return "closed"


def verdict_from_github_states(states: Iterable[tuple[str, str | None]]) -> str | None:
    """Map (kind, state) pairs to a verdict; any acceptance wins over a rejection."""
    accepted = rejected = False
    for kind, state in states:
        if state in {"merged", "closed_completed"}:
            accepted = True
        elif state == "closed_not_planned" or (state == "closed" and kind == "pull"):
            rejected = True
    if accepted:
        return "accepted"
    if rejected:
        return "rejected"
    return None


def evaluate_initiatives(
    anima_dir: Path,
    *,
    now: datetime | None = None,
    github_state: GithubStateLookup | None = gh_issue_state,
    ignore_after_days: int = IGNORE_AFTER_DAYS,
    max_github_lookups: int = 50,
) -> dict[str, int]:
    """Set evaluations from outside signals; a reviewer's verdict always stands.

    - GitHub links in artifacts: merged or closed-completed -> accepted,
      closed-not-planned (or a PR closed unmerged) -> rejected.
    - No evaluation and no activity for *ignore_after_days* -> ignored.
    """
    ledger = InitiativeLedger(anima_dir)
    now = now or now_local()
    counts = {"accepted": 0, "rejected": 0, "ignored": 0, "unchanged": 0}
    lookups = 0
    for record in ledger.load().values():
        evaluation = record.evaluation or {}
        if evaluation.get("source") == REVIEW_SOURCE:
            counts["unchanged"] += 1
            continue
        verdict: str | None = None
        links = github_links(record.artifacts)
        if links and github_state is not None:
            states: list[tuple[str, str | None]] = []
            for owner, repo, kind, number in links:
                if lookups >= max_github_lookups:
                    break
                lookups += 1
                try:
                    states.append((kind, github_state(owner, repo, kind, number)))
                except Exception:
                    logger.debug("GitHub state lookup failed", exc_info=True)
            verdict = verdict_from_github_states(states)
            if verdict is not None and verdict != evaluation.get("verdict"):
                ledger.evaluate(record.id, verdict=verdict, note="GitHub", source="github")
                counts[verdict] += 1
                continue
        if verdict is None and not evaluation:
            last = _parse_ts(record.updated_at or record.created_at)
            if last is not None and now - last >= timedelta(days=ignore_after_days):
                ledger.evaluate(record.id, verdict="ignored", note="no signal", source="no_signal")
                counts["ignored"] += 1
                continue
        counts["unchanged"] += 1
    return counts


__all__ = [
    "ACTIVE_STATES",
    "MAX_OPEN",
    "STATES",
    "VERDICTS",
    "Initiative",
    "InitiativeError",
    "InitiativeLedger",
    "evaluate_initiatives",
    "gh_issue_state",
    "github_links",
    "verdict_from_github_states",
]
