from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic skill lifecycle curator."""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.skills.models import (
    SkillCuratorEvent,
    SkillCuratorEventType,
    SkillLifecycleState,
    SkillMetadata,
    SkillScanVerdict,
    SkillTrustLevel,
)
from core.time_utils import now_iso

logger = logging.getLogger(__name__)

CURATOR_STATE_FILE = "skill_curator.jsonl"
UNLOADABLE_LIFECYCLE_STATES = frozenset(
    {
        SkillLifecycleState.archived,
        SkillLifecycleState.blocked,
        SkillLifecycleState.deleted,
    }
)


@dataclass(slots=True)
class CuratorReplay:
    """Replay result from append-only curator state."""

    states: dict[str, SkillLifecycleState] = field(default_factory=dict)
    absorbed_into: dict[str, str | None] = field(default_factory=dict)
    events: list[SkillCuratorEvent] = field(default_factory=list)

    def state_for(self, skill_name: str) -> SkillLifecycleState:
        return self.states.get(skill_name, SkillLifecycleState.active)


def is_unloadable_lifecycle_state(state: SkillLifecycleState | str | None) -> bool:
    if state is None:
        return False
    try:
        resolved = state if isinstance(state, SkillLifecycleState) else SkillLifecycleState(str(state))
    except ValueError:
        return False
    return resolved in UNLOADABLE_LIFECYCLE_STATES


def replay_curator_state(anima_dir: Path) -> CuratorReplay:
    """Replay ``state/skill_curator.jsonl`` without constructing a curator."""
    return SkillCurator(anima_dir).replay_state()


def apply_curator_state(meta: SkillMetadata, replay: CuratorReplay) -> SkillMetadata:
    state = replay.state_for(meta.name)
    return meta.model_copy(
        update={
            "lifecycle_state": state,
            "absorbed_into": replay.absorbed_into.get(meta.name),
        }
    )


def curator_allows_access(
    meta: SkillMetadata,
    *,
    anima_dir: Path | None = None,
    replay: CuratorReplay | None = None,
) -> tuple[bool, str]:
    """Return whether a skill can be loaded, plus a machine-readable reason."""
    if meta.trust_level == SkillTrustLevel.blocked:
        return False, "trust_level_blocked"
    if meta.trust_level == SkillTrustLevel.quarantine:
        return False, "trust_level_quarantine"
    if meta.security.verdict == SkillScanVerdict.dangerous:
        return False, "security_dangerous"
    state = meta.lifecycle_state
    if replay is not None:
        state = replay.state_for(meta.name)
    elif anima_dir is not None:
        try:
            state = replay_curator_state(anima_dir).state_for(meta.name)
        except Exception:
            logger.debug("Failed to replay curator state for %s", meta.name, exc_info=True)
    if is_unloadable_lifecycle_state(state):
        state_value = state.value if isinstance(state, SkillLifecycleState) else str(state)
        return False, f"curator_{state_value}"
    return True, "allowed"


class SkillCurator:
    """Manage skill lifecycle state through append-only events."""

    def __init__(
        self,
        anima_dir: Path,
        *,
        common_skills_dir: Path | None = None,
    ) -> None:
        self.anima_dir = anima_dir
        self.skills_dir = anima_dir / "skills"
        self.common_skills_dir = common_skills_dir
        self.state_path = anima_dir / "state" / CURATOR_STATE_FILE

    def replay_state(self) -> CuratorReplay:
        replay = CuratorReplay()
        if not self.state_path.exists():
            return replay
        for raw in self.state_path.read_text(encoding="utf-8").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                event = SkillCuratorEvent.model_validate(json.loads(raw))
            except Exception:
                logger.warning("Skipping malformed skill curator event: %s", raw[:120])
                continue
            replay.events.append(event)
            if event.event_type == SkillCuratorEventType.state_changed and event.to_state is not None:
                replay.states[event.skill_name] = event.to_state
                replay.absorbed_into[event.skill_name] = event.absorbed_into
        return replay

    def append_event(self, event: SkillCuratorEvent) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with self.state_path.open("a", encoding="utf-8") as f:
            f.write(event.model_dump_json() + "\n")

    def change_state(
        self,
        skill_name: str,
        to_state: SkillLifecycleState | str,
        *,
        reason: str,
        actor: str = "curator",
        absorbed_into: str | None = None,
        create_reference_proposal: bool = True,
    ) -> SkillCuratorEvent:
        to_state = to_state if isinstance(to_state, SkillLifecycleState) else SkillLifecycleState(to_state)
        replay = self.replay_state()
        from_state = replay.state_for(skill_name)
        if to_state == SkillLifecycleState.active:
            self._assert_can_restore(skill_name)

        proposal_path = None
        if create_reference_proposal and to_state in UNLOADABLE_LIFECYCLE_STATES:
            proposal_path = self._create_reference_rewrite_proposal(
                skill_name,
                absorbed_into=absorbed_into,
                actor=actor,
            )

        event = SkillCuratorEvent(
            ts=now_iso(),
            event_type=SkillCuratorEventType.state_changed,
            skill_name=skill_name,
            from_state=from_state,
            to_state=to_state,
            reason=reason,
            actor=actor,
            absorbed_into=absorbed_into,
            proposal_path=proposal_path,
        )
        self.append_event(event)
        return event

    def propose_state_change(
        self,
        skill_name: str,
        to_state: SkillLifecycleState | str,
        *,
        reason: str,
        actor: str = "curator",
        absorbed_into: str | None = None,
    ) -> SkillCuratorEvent:
        """Record a reviewable proposal without changing access."""
        state = SkillLifecycleState(to_state)
        event = SkillCuratorEvent(
            ts=now_iso(),
            event_type="state_change_proposed",
            skill_name=skill_name,
            from_state=self.replay_state().state_for(skill_name),
            to_state=state,
            reason=reason,
            actor=actor,
            absorbed_into=absorbed_into,
        )
        self.append_event(event)
        return event

    def archive_skill(
        self,
        skill_name: str,
        *,
        reason: str,
        actor: str = "curator",
        absorbed_into: str | None = None,
    ) -> SkillCuratorEvent:
        return self.change_state(
            skill_name,
            SkillLifecycleState.archived,
            reason=reason,
            actor=actor,
            absorbed_into=absorbed_into,
        )

    def restore_skill(self, skill_name: str, *, reason: str, actor: str = "curator") -> SkillCuratorEvent:
        return self.change_state(skill_name, SkillLifecycleState.active, reason=reason, actor=actor)

    def metadata_gaps(self, skills: list[SkillMetadata]) -> dict[str, list[str]]:
        """Report missing hints without ranking or reading skill bodies."""
        gaps = {}
        for meta in skills:
            fields = {
                "trigger_phrases": [*meta.trigger_phrases, *meta.routing.trigger_phrases],
                "use_when": [*meta.use_when, *meta.routing.use_when],
                "domains/tags": [*meta.domains, *meta.routing.domains, *meta.tags],
            }
            missing = [key for key, values in fields.items() if not any(value.strip() for value in values)]
            if missing:
                gaps[meta.name] = missing
        return gaps

    def generate_report(self, skills: list[SkillMetadata]) -> dict[str, Any]:
        replay = self.replay_state()
        latest: dict[str, SkillCuratorEvent] = {}
        for event in replay.events:
            if event.event_type in ("state_change_proposed", "state_changed"):
                latest[event.skill_name] = event
        return {
            "pending_proposals": [
                event.model_dump(mode="json")
                for event in latest.values()
                if event.event_type == "state_change_proposed"
            ],
            "states": {name: state.value for name, state in replay.states.items()},
            "metadata_gaps": self.metadata_gaps(skills),
        }

    def _assert_can_restore(self, skill_name: str) -> None:
        meta = self._load_metadata_by_name(skill_name)
        if meta is None:
            return
        if meta.trust_level == SkillTrustLevel.blocked or meta.security.verdict == SkillScanVerdict.dangerous:
            raise ValueError("Blocked or dangerous skills cannot be restored to active")

    def _load_metadata_by_name(self, skill_name: str) -> SkillMetadata | None:
        from core.skills.loader import load_skill_metadata

        paths = list(self.skills_dir.glob("*/SKILL.md"))
        if self.common_skills_dir is not None:
            paths.extend(self.common_skills_dir.glob("*/SKILL.md"))
            paths.extend(self.common_skills_dir.glob("*/*/SKILL.md"))
        for path in paths:
            try:
                meta = load_skill_metadata(path)
            except Exception:
                continue
            if meta.name == skill_name:
                return meta
        return None

    def _create_reference_rewrite_proposal(
        self, skill_name: str, *, absorbed_into: str | None, actor: str
    ) -> str | None:
        from core.skills.reference_rewriter import generate_reference_rewrite_proposal

        proposal = generate_reference_rewrite_proposal(
            self.anima_dir,
            skill_name,
            absorbed_into=absorbed_into,
            actor=actor,
        )
        if proposal is None:
            return None
        return str(proposal.relative_to(self.anima_dir))
