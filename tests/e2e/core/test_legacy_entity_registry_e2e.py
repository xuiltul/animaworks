from __future__ import annotations

from pathlib import Path

import pytest

from core.memory.facts.entity_index import load_entity_registry, match_query_entities, rebuild_entity_registry
from core.memory.facts.store import FactRecord, append_fact_records


@pytest.mark.e2e
def test_rebuild_entity_registry_from_stored_facts(tmp_path: Path) -> None:
    anima_dir = tmp_path / "alice"
    record = FactRecord(
        text="Caroline recommended the book Becoming Nicole.",
        source_entity="Caroline",
        target_entity="Becoming Nicole",
        recorded_at="2026-06-03T10:00:00+09:00",
    )
    append_fact_records(anima_dir, [record])
    rebuild_entity_registry(anima_dir)

    registry = load_entity_registry(anima_dir)
    assert registry["entities"]["caroline"]["mention_count"] == 1
    assert registry["entities"]["becoming nicole"]["source_fact_ids"] == [record.fact_id]
    assert match_query_entities(anima_dir, "What did Caroline recommend?") == {"caroline"}
